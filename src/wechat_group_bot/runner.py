"""主循环：轮询白名单群的新消息，按路由分发，推进游标，并按计划触发风格进化。

每条消息最多处理一次：游标在处理之前就推进，处理途中进程崩溃时这条消息不会被重复处理。
"""
from __future__ import annotations

import logging
import time
import zlib
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.qa import AnswerService
from wechat_group_bot.agent.welcome import WelcomeService
from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.dispatcher import route
from wechat_group_bot.core.keyword import in_cooldown
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.core.trigger import is_stale
from wechat_group_bot.models import NewMessage
from wechat_group_bot.storage.db import Database

log = logging.getLogger("wechat_group_bot.runner")


class Runner:
    def __init__(self, cfg: Config, db: Database, adapter: WeChatAdapter, qa: AnswerService,
                 evolver: Evolver, limiter: RateLimiter, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep,
                 welcome: WelcomeService | None = None):
        self._cfg = cfg
        self._db = db
        self._adapter = adapter
        self._qa = qa
        self._evolver = evolver
        self._limiter = limiter
        self._clock = clock
        self._sleep = sleep
        self._welcome = welcome

    def startup(self) -> None:
        """启动时恢复重启前的限流计数，并以每个群当前最新的消息为起点，不处理历史消息。"""
        now = self._clock()
        self._limiter.restore(self._db, now)
        for group_id in self._cfg.groups:
            if self._db.get_cursor(group_id) is None:
                latest = self._adapter.recent_messages(group_id, 1)
                start = latest[-1].sort_seq if latest else 0
                self._db.set_cursor(group_id, start, now)
                log.info("[runner] first_run group_id=%s start_sort_seq=%s", group_id, start)

    def tick(self) -> int:
        """处理一轮新消息并检查是否该进化，返回本轮处理的消息条数。

        每条消息在处理之前就推进游标：进程中途崩溃时，正在处理的那条不会被重复处理，
        代价是它可能得不到回复——宁可漏答一条，也不重复回复。
        """
        handled = 0
        for group_id in self._cfg.groups:
            try:
                handled += self._poll_group(group_id)
            except Exception:
                # 单个群的轮询出错（如数据库故障）不能拖住其他群：记录完整堆栈后继续处理下一个群
                log.exception("[runner] poll_failed group_id=%s", group_id)
        self._maybe_evolve(self._clock())
        return handled

    def _poll_group(self, group_id: str) -> int:
        """处理一个群自上次游标以来的新消息，返回处理条数。"""
        cursor = self._db.get_cursor(group_id) or 0
        handled = 0
        for message in self._adapter.messages_after(group_id, cursor, self._cfg.poll_batch_size):
            # 先推进游标再处理：崩溃后重启时这条消息不会再次进入处理流程（宁可漏答一条，也不重复回复）
            now = self._clock()
            self._db.set_cursor(group_id, message.sort_seq, now)
            try:
                self._handle(message, now)
            except Exception:
                # 单条消息处理出错不能卡住整个群：记录后继续处理下一条（游标已推进）
                log.exception("[runner] handle_failed group_id=%s sort_seq=%s",
                              group_id, message.sort_seq)
            handled += 1
        return handled

    def run_forever(self) -> None:
        self.startup()
        log.info("[runner] started groups=%s", list(self._cfg.groups))
        while True:
            try:
                self.tick()
            except Exception:
                # 单轮失败不能让常驻进程退出；记录完整堆栈后等待下一轮
                log.exception("[runner] tick_failed")
            self._sleep(self._cfg.poll_interval_seconds)

    def _handle(self, message: NewMessage, now: float) -> None:
        decision = route(message, self._cfg)
        if decision.kind == "qa":
            self._qa.answer(message, decision.question, self._context_for(message), now)
        elif decision.kind == "keyword":
            self._handle_keyword(message, decision.rule, now)
        elif decision.kind == "welcome":
            # 没有接入欢迎服务（welcome 为 None）时，入群通知和其他系统消息一样只推进游标
            if self._welcome is not None:
                if is_stale(message, now, self._cfg.max_question_age_minutes):
                    # 停机期间积压的入群通知不再补发欢迎：迟到的欢迎没有意义，还会打扰群成员
                    log.info("[runner] welcome_stale group_id=%s sort_seq=%s",
                             message.group_id, message.sort_seq)
                else:
                    self._welcome.welcome(message, now)
        elif decision.kind == "sample":
            self._db.add_chat_sample(message.group_id, self._alias(message.sender_id),
                                     message.text, message.msg_time, now)
        # media（图片、文件）没有对应分支：这类消息只用于问答上下文，既不回复也不写群聊样本

    def _context_for(self, message: NewMessage) -> list[NewMessage]:
        """提问之前的最近若干条消息；多取一条是为了把提问本身排除掉。"""
        recent = self._adapter.recent_messages(message.group_id, self._cfg.context_messages + 1)
        earlier = [m for m in recent if m.sort_seq < message.sort_seq]
        return earlier[-self._cfg.context_messages:]

    def _handle_keyword(self, message: NewMessage, rule: KeywordRule, now: float) -> None:
        if is_stale(message, now, self._cfg.max_question_age_minutes):
            # 停机期间积压的旧消息即使命中规则也不回复：迟到的回复已经没有意义，
            # 还会占用冷却和限流额度，挤掉紧随其后的新消息。命中记录也不写，避免堆积无用的数据
            log.info("[runner] keyword_stale group_id=%s rule_id=%s", message.group_id, rule.id)
            return
        if in_cooldown(self._db, message.group_id, rule, now):
            log.info("[runner] keyword_in_cooldown group_id=%s rule_id=%s", message.group_id, rule.id)
            return
        allowed, reason = self._qa.check_rate_limit(message.group_id, now)
        if not allowed:
            # 关键词回复与问答共用每分钟/每小时上限；未回复的命中不计入冷却
            log.info("[runner] keyword_rate_limited group_id=%s rule_id=%s reason=%s",
                     message.group_id, rule.id, reason)
            return
        hit_id = self._db.add_keyword_hit(message.group_id, rule.id, message.sort_seq, now)
        if rule.reply_type == "text":
            text = rule.reply_text
        else:
            text = self._qa.generate_keyword_reply(message, rule, now)
            if text is None:
                return  # 生成失败：不标记为已回复，也不计入冷却
        if self._qa.send_reply(message.group_id, text) == "sent":
            self._db.mark_keyword_replied(hit_id, self._clock())
            log.info("[runner] keyword_replied group_id=%s rule_id=%s", message.group_id, rule.id)

    def _maybe_evolve(self, now: float) -> None:
        should_run, reason = self._evolver.should_run(now)
        if should_run:
            log.info("[runner] evolve_triggered reason=%s", reason)
            self._evolver.run(now)

    @staticmethod
    def _alias(sender_id: str) -> str:
        """群聊样本里的发言人用稳定编号代替昵称。"""
        return f"成员{zlib.crc32(sender_id.encode('utf-8')) % 10000}"
