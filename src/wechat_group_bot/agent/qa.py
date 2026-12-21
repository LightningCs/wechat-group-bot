"""问答流程、关键词回复生成，以及统一的发送流程。"""
from __future__ import annotations

import logging
import time
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import StyleProfile, build_context_messages, render_system_prompt
from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.core.trigger import is_stale
from wechat_group_bot.models import NewMessage
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.text import split_text

log = logging.getLogger("wechat_group_bot.qa")

ANSWERED = "answered"
SKIPPED_RATE_LIMIT = "skipped_rate_limit"
SKIPPED_QUIET = "skipped_quiet"
SKIPPED_STALE = "skipped_stale"
LLM_FAILED = "llm_failed"
SEND_FAILED = "send_failed"

SEGMENT_CHARS = 500


class AnswerService:
    """把一条需要回复的消息变成发出去的文本，并记录结果。"""

    def __init__(self, db: Database, adapter: WeChatAdapter, llm: LLMClient, cfg: Config,
                 limiter: RateLimiter, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        self._db = db
        self._adapter = adapter
        self._llm = llm
        self._cfg = cfg
        self._limiter = limiter
        self._clock = clock
        self._sleep = sleep

    # ---- 问答 ----
    def answer(self, msg: NewMessage, question: str, context: list[NewMessage], now: float) -> str:
        """处理一条提问，返回写入 qa_log 的状态。"""
        if is_stale(msg, now, self._cfg.max_question_age_minutes):
            return self._record(msg, question, "", 0, SKIPPED_STALE)
        allowed, reason = self._limiter.check(msg.group_id, now)
        if not allowed:
            status = SKIPPED_QUIET if reason == "quiet" else SKIPPED_RATE_LIMIT
            return self._record(msg, question, "", 0, status)

        version = self._db.active_style_version()
        system_prompt = render_system_prompt(self._cfg.system_prompt_base, self._active_profile(version))
        messages = build_context_messages(context, self._cfg.anonymize_context)
        # 明确标出本次要回答的提问，避免模型把上下文里其他人的发言也当作问题逐条回应
        messages.append({"role": "user", "content": f"【本次提问】{question}"})
        try:
            reply = self._llm.chat(system_prompt, messages)
        except Exception as exc:
            log.error("[qa] llm_failed group_id=%s sort_seq=%s error=%s", msg.group_id, msg.sort_seq, exc)
            return self._record(msg, question, "", version, LLM_FAILED)
        if not reply:
            log.error("[qa] llm_empty_reply group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return self._record(msg, question, "", version, LLM_FAILED)

        reply = reply[: self._cfg.max_reply_chars]
        text = f"@{msg.sender_name} {reply}" if self._cfg.mention_asker and msg.sender_name else reply
        send_status = self._send(msg.group_id, text)
        if send_status != "sent":
            status = SKIPPED_QUIET if send_status == "quiet" else SEND_FAILED
            return self._record(msg, question, reply, version, status)
        return self._record(msg, question, reply, version, ANSWERED)

    # ---- 关键词（llm 类型规则）----
    def generate_keyword_reply(self, msg: NewMessage, rule: KeywordRule, now: float) -> str | None:
        """按规则要求生成一条回复；失败时返回 None，调用方不标记为已回复。"""
        version = self._db.active_style_version()
        prompt = (f"群里出现了一条消息：{msg.text}\n"
                  f"要求：{rule.reply_instruction}\n"
                  "只输出要发送到群里的回复内容。")
        try:
            reply = self._llm.chat(
                render_system_prompt(self._cfg.system_prompt_base, self._active_profile(version)),
                [{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            log.error("[qa] keyword_llm_failed group_id=%s rule_id=%s error=%s", msg.group_id, rule.id, exc)
            return None
        return reply[: self._cfg.max_reply_chars] or None

    def send_reply(self, group_id: str, text: str) -> bool:
        return self._send(group_id, text) == "sent"

    def check_rate_limit(self, group_id: str, now: float) -> tuple[bool, str]:
        """供关键词流程复用的限流检查（免打扰 + 每分钟/每小时上限）。"""
        return self._limiter.check(group_id, now)

    # ---- 内部 ----
    def _send(self, group_id: str, text: str) -> str:
        """发送一条逻辑回复：等待随机间隔、复查免打扰、分段连续发送、计入限流。

        返回 sent / quiet / send_failed。第一段发送成功就计入一次限流，后续分段不再重复记录。
        """
        self._sleep(self._limiter.wait_seconds())
        now = self._clock()
        if self._limiter.in_quiet_hours(now):
            log.info("[qa] skipped_quiet_before_send group_id=%s", group_id)
            return "quiet"
        for index, segment in enumerate(split_text(text, SEGMENT_CHARS)):
            try:
                result = self._adapter.send_text(group_id, segment)
            except Exception as exc:
                # 发送本身抛出异常（如接入层操作微信窗口失败）也要留下 qa_log 记录：
                # 主循环据此按 send_failed 推进游标，同一条消息不会被反复重发
                log.exception("[qa] send_failed group_id=%s error=%s: %s",
                              group_id, type(exc).__name__, exc)
                return "send_failed"
            if not result.ok:
                log.error("[qa] send_failed group_id=%s error=%s", group_id, result.error)
                return "send_failed"
            if index == 0:
                # 第一段已经发到群里，这条回复就占了一次发送额度：后面的分段即使发送失败，
                # 也不能当作「没发过」而不计数，否则紧接着的下一条回复会突破每分钟上限
                self._limiter.record(group_id, now)
        return "sent"

    def _record(self, msg: NewMessage, question: str, answer: str, version: int, status: str) -> str:
        self._db.add_qa(msg.group_id, msg.sender_name, question, answer, version, status, self._clock())
        log.info("[qa] group_id=%s sort_seq=%s status=%s style_version=%s",
                 msg.group_id, msg.sort_seq, status, version)
        return status

    def _active_profile(self, version: int) -> StyleProfile:
        saved = self._db.get_style(version)
        if saved is None:
            return StyleProfile()
        try:
            return StyleProfile.from_json(saved[0])
        except ValueError as exc:
            # 档案内容被破坏时退回默认风格并记录，不让整条问答流程因此失败
            log.error("[qa] style_profile_invalid style_version=%s error=%s", version, exc)
            return StyleProfile()
