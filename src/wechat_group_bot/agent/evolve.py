"""风格进化：定期复盘群聊样本与问答记录，改写风格档案。

只改风格档案，不触碰配置里的固定人设；每次进化都保存为新版本并记录改动原因，
旧版本按 keep_versions 保留，可随时回退。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import StyleProfile
from wechat_group_bot.config import Config
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.text import strip_code_fence

log = logging.getLogger("wechat_group_bot.evolve")

EVOLVE_SYSTEM_PROMPT = (
    "你是对话风格分析师。根据给定的群聊样本和智能体问答记录，总结这个群的说话风格，"
    "并为智能体输出一份新的说话风格档案。只输出一个 JSON 对象，不要输出其他文字。"
    '格式：{"rationale": "一句话说明改动原因", "profile": {"tone": "...", '
    '"expressions": ["..."], "emoji_habit": "...", "answer_length": "...", '
    '"avoid": ["..."], "example_dialogs": [{"q": "...", "a": "..."}]}}。'
    "各文本字段不超过 500 字，example_dialogs 不超过 5 条。"
)


class Evolver:
    """所有时间都由调用方显式传入（便于用假时钟测试），本类不自行读取系统时间。"""

    def __init__(self, db: Database, llm: LLMClient, cfg: Config):
        self._db = db
        self._llm = llm
        self._cfg = cfg

    def should_run(self, now: float) -> tuple[bool, str]:
        """三种触发：手动、累计新增问答达到阈值、到达每日时间（错过的在下次启动补跑）。"""
        last = float(self._db.get_setting("last_evolve_at", "0") or 0)
        if float(self._db.get_setting("evolve_force_at", "0") or 0) > last:
            return True, "manual"
        if self._db.count_answered_qa_since(last) >= self._cfg.evolve_min_new_qa:
            return True, "qa_count"
        if self._due_time_reached(now, last):
            return True, "daily"
        return False, ""

    def request_run(self, now: float) -> None:
        self._db.set_setting("evolve_force_at", now)

    def _mark_attempted(self, now: float) -> None:
        """失败也记为已尝试：否则主循环每一轮都会重新触发，造成对模型的连续无效调用。"""
        self._db.set_setting("last_evolve_at", now)

    def run(self, now: float) -> int | None:
        """执行一次进化，返回新版本号；跳过或失败时返回 None。

        无论以哪种方式结束（跳过、模型失败、输出非法、成功），都会清理过期的群聊样本、
        关键词命中与问答记录：否则模型持续失败或长期没有新样本时，过期数据会一直留在库里。
        """
        try:
            return self._evolve(now)
        finally:
            self._db.prune(chat_days=self._cfg.chat_sample_retention_days,
                           hit_days=self._cfg.keyword_hit_retention_days,
                           qa_days=self._cfg.qa_retention_days, now=now)

    def _evolve(self, now: float) -> int | None:
        last = float(self._db.get_setting("last_evolve_at", "0") or 0)
        if self._db.count_chat_samples_since(last) == 0 and self._db.count_answered_qa_since(last) == 0:
            log.info("[evolve] skipped_no_new_samples since=%s", last)
            self._mark_attempted(now)
            return None
        prompt = build_evolve_prompt(
            self._db.recent_chat_samples(self._cfg.evolve_chat_samples),
            self._db.recent_qa(self._cfg.evolve_qa_samples),
        )
        try:
            raw = self._llm.chat(EVOLVE_SYSTEM_PROMPT, [{"role": "user", "content": prompt}])
        except Exception as exc:
            log.error("[evolve] llm_failed error=%s", exc)
            self._mark_attempted(now)
            return None
        try:
            rationale, profile = parse_evolve_output(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            log.error("[evolve] invalid_output error=%s", exc)
            self._mark_attempted(now)
            return None
        version = self._db.save_style(profile.to_json(), rationale, now)
        self._db.set_style_version(version)
        self._db.prune_styles(self._cfg.evolve_keep_versions)
        self._mark_attempted(now)
        log.info("[evolve] style_version=%s rationale=%s", version, rationale)
        return version

    def _due_time_reached(self, now: float, last: float) -> bool:
        hour, minute = (int(part) for part in self._cfg.evolve_time.split(":"))
        target = datetime.fromtimestamp(now).replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target.timestamp() > now:
            return False  # 今天的时间点还没到
        return last < target.timestamp()


def build_evolve_prompt(chats: list[dict], qas: list[dict]) -> str:
    lines = ["【群聊样本】"]
    lines += [f"{chat['sender_alias']}: {chat['text']}" for chat in chats]
    lines += ["", "【智能体问答记录】"]
    lines += [f"问：{qa['question']}\n答：{qa['answer']}" for qa in qas]
    lines += ["", "请总结这个群的说话风格（语气、常用表达、表情符号习惯、合适的回答长度、应避免的说法），"
              "并给出不超过 5 组示例对话。"]
    return "\n".join(lines)


def parse_evolve_output(text: str) -> tuple[str, StyleProfile]:
    data = json.loads(strip_code_fence(text))
    if (not isinstance(data, dict) or not isinstance(data.get("rationale"), str)
            or not isinstance(data.get("profile"), dict)):
        raise ValueError("进化输出必须是包含 rationale 与 profile 的 JSON 对象")
    rationale = data["rationale"][:200]
    profile = StyleProfile.from_json(json.dumps(data["profile"], ensure_ascii=False))
    return rationale, profile
