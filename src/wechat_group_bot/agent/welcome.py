"""新成员欢迎：白名单群里出现入群通知时，按当前人设与风格档案生成欢迎语并发到群里。

欢迎语与问答共用限流、免打扰和发送过程；结果写入 qa_log，但状态都不是 answered，
所以不会被风格进化当作问答样本。
"""
from __future__ import annotations

import logging
import time
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import RULES_WITHOUT_QUESTION_MARK, render_system_prompt
from wechat_group_bot.agent.qa import AnswerService
from wechat_group_bot.config import Config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.models import NewMessage
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.text import strip_leading_mentions

log = logging.getLogger("wechat_group_bot.welcome")

SENT = "welcome_sent"
SKIPPED_COOLDOWN = "welcome_skipped_cooldown"
SKIPPED_RATE_LIMIT = "welcome_skipped_rate_limit"
SKIPPED_QUIET = "welcome_skipped_quiet"
SKIPPED_DESKTOP = "welcome_skipped_desktop"
FAILED = "welcome_failed"

# 写入 qa_log.question 的固定说明文字：欢迎不是提问，没有问题可记
LOGGED_QUESTION = "新成员加入"


class WelcomeService:
    """所有时间都由调用方显式传入（便于用假时钟测试），本类不自行读取系统时间。"""

    def __init__(self, db: Database, adapter: WeChatAdapter, llm: LLMClient, cfg: Config,
                 limiter: RateLimiter, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep,
                 desktop_ready: Callable[[], bool] | None = None):
        self._db = db
        self._llm = llm
        self._cfg = cfg
        self._limiter = limiter
        self._clock = clock
        # 发送与风格档案的读取沿用问答服务的实现：欢迎语与问答走同一个发送过程（随机等待、发送前复查
        # 免打扰、分段发送、计入限流），而不在这里另写一份。限流器是同一个实例，两边的发送额度才会合并计算
        self._sender = AnswerService(db, adapter, llm, cfg, limiter, clock, sleep, desktop_ready=desktop_ready)

    def welcome(self, msg: NewMessage, now: float) -> str | None:
        """处理一条入群通知，返回写入 qa_log 的状态；配置里关闭了欢迎时什么都不做，返回 None。

        依次检查开关、按群的冷却、限流与免打扰，全部通过后才调用模型生成欢迎语并发送。
        只有发出去了的欢迎（welcome_sent）才会开启这个群的冷却。
        """
        if not self._cfg.welcome_enabled:
            return None
        last = self._db.last_welcome_time(msg.group_id)
        if last is not None and now - last < self._cfg.welcome_cooldown_minutes * 60:
            return self._record(msg, "", 0, SKIPPED_COOLDOWN)
        allowed, reason = self._limiter.check(msg.group_id, now)
        if not allowed:
            status = SKIPPED_QUIET if reason == "quiet" else SKIPPED_RATE_LIMIT
            return self._record(msg, "", 0, status)

        version = self._db.active_style_version()
        # 人设、风格档案以及「不要使用 @、不要点名」的规则与问答共用。但欢迎语的请求里没有带「本次提问」标记的消息，
        # 所以不带上「只回答带标记的那一条」这条规则
        system_prompt = render_system_prompt(self._cfg.system_prompt_base, self._sender.active_profile(version),
                                             rules=RULES_WITHOUT_QUESTION_MARK)
        # 入群通知的原文不交给模型：其中的昵称由群成员随意修改，既会诱导模型点名，也可能被用来夹带指令
        # 欢迎语不是提问：作为一条单独的用户消息提出要求，不带「本次提问」标记，也没有上下文消息
        prompt = (f"群里刚有新成员加入。请写一段欢迎语，欢迎刚加入的新成员。\n"
                  f"要求：{self._cfg.welcome_instruction}\n"
                  "只输出要发送到群里的欢迎语。")
        try:
            reply = self._llm.chat(system_prompt, [{"role": "user", "content": prompt}])
        except Exception as exc:
            log.error("[welcome] llm_failed group_id=%s sort_seq=%s error=%s", msg.group_id, msg.sort_seq, exc)
            return self._record(msg, "", version, FAILED)
        # 欢迎语不点名、不使用 @：模型仍可能顺着人设在开头 @ 新成员，发出去之前去掉；
        # 去掉之后没有内容的回复，按模型没有给出回复处理
        text = strip_leading_mentions(reply)
        if not text:
            log.error("[welcome] llm_empty_reply group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return self._record(msg, "", version, FAILED)

        send_status = self._sender.send_reply(msg.group_id, text[: self._cfg.max_reply_chars])
        if send_status != "sent":
            # 发送前复查到免打扰时段：这条没有发出去，属于跳过而不是故障
            status = (SKIPPED_QUIET if send_status == "quiet"
                      else SKIPPED_DESKTOP if send_status == "desktop_unavailable" else FAILED)
            return self._record(msg, reply, version, status)
        return self._record(msg, reply, version, SENT)

    def _record(self, msg: NewMessage, answer: str, version: int, status: str) -> str:
        # 欢迎语不是谁提出来的，提问者一栏留空
        self._db.add_qa(msg.group_id, "", LOGGED_QUESTION, answer, version, status, self._clock())
        log.info("[welcome] group_id=%s sort_seq=%s status=%s style_version=%s",
                 msg.group_id, msg.sort_seq, status, version)
        return status
