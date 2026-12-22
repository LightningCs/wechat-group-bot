"""主循环：轮询白名单群的新消息，按路由分发，推进游标，检查主动发言的时机，并按计划触发风格进化。

每条消息最多处理一次：游标在处理之前就推进，处理途中进程崩溃时这条消息不会被重复处理。
每一轮还会检查表情包目录（按扫描间隔为新文件建立索引，见 agent/stickers.py）。
"""
from __future__ import annotations

import logging
import time
import zlib
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.chatter import ChatterService
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.qa import ANSWERED, AnswerService
from wechat_group_bot.agent.stickers import StickerLibrary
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
                 welcome: WelcomeService | None = None, chatter: ChatterService | None = None,
                 stickers: StickerLibrary | None = None):
        self._cfg = cfg
        self._db = db
        self._adapter = adapter
        self._qa = qa
        self._evolver = evolver
        self._limiter = limiter
        self._clock = clock
        self._sleep = sleep
        self._welcome = welcome
        self._chatter = chatter
        self._stickers = stickers

    def startup(self) -> None:
        """启动时恢复重启前的限流计数，并以每个群当前最新的消息为起点，不处理历史消息。"""
        now = self._clock()
        self._limiter.restore(self._db, now)
        # 活跃限流器是独立的实例，问答的恢复不会带到它：主动发言的额度要单独恢复
        if self._chatter is not None:
            self._chatter.restore(now)
        for group_id in self._cfg.groups:
            if self._db.get_cursor(group_id) is None:
                latest = self._adapter.recent_messages(group_id, 1)
                start = latest[-1].sort_seq if latest else 0
                self._db.set_cursor(group_id, start, now)
                log.info("[runner] first_run group_id=%s start_sort_seq=%s", group_id, start)

    def tick(self) -> int:
        """处理一轮新消息，检查是否该主动发言、是否该进化，返回本轮处理的消息条数。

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
        self._maybe_chatter()
        self._maybe_scan_stickers(self._clock())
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
            # 回复发出去之后打开对话窗口：提问者紧接着的追问不需要 @ 也会得到回复
            if self._qa.answer(message, decision.question, self._context_for(message), now) == ANSWERED:
                self._open_window(message.group_id)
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
            # 对话窗口内的普通消息：照常写入群聊样本（它也是群成员的新消息），然后直接回复，不需要 @。
            # 是否在窗口内、窗口的回复条数是否用完由活跃服务按群记录，回复占用的也是活跃额度而不是问答额度。
            # 停机期间积压的旧消息只写样本、不回复：对话窗口可能是重启前留下的，回复一条一小时前的消息只会让人莫名其妙
            if (self._chatter is not None and self._chatter.in_window(message.group_id, now)
                    and not is_stale(message, now, self._cfg.max_question_age_minutes)
                    and self._chatter.window_replies_used(message.group_id)
                    < self._cfg.chatter_max_replies_per_window):
                self._chatter.converse(message, self._context_for(message), now)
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
            # 关键词回复与问答回复一样，发出之后打开对话窗口
            self._open_window(message.group_id)

    def _open_window(self, group_id: str) -> None:
        """回复发出之后打开这个群的对话窗口；没有接入活跃服务（chatter 为 None）时什么都不做。"""
        if self._chatter is not None:
            self._chatter.open_window(group_id, self._clock())

    def _maybe_chatter(self) -> None:
        """这一轮的消息处理完之后，逐个检查是否到了主动发言的时机。

        没有接入活跃服务（chatter 为 None）时什么都不做。发言条件由活跃服务判断（见 ChatterService.maybe_start）：
        这里只负责取场景——这个群最近 interval_minutes 内的群聊样本，并且只在到了发言时间后才去查，
        否则每几秒一轮的轮询都要扫一遍样本表。
        """
        if self._chatter is None:
            return
        for group_id in self._cfg.groups:
            try:
                now = self._clock()
                if self._chatter.due(group_id, now):
                    # 场景最多取最近 context_messages 条，与问答的上下文一样：只看最近若干条发言，提示词的长度才有上限。
                    # 只取这段时间内发出的消息：停机期间积压的旧消息不是正在聊的话题，不能作为主动发言的场景
                    samples = self._db.chat_samples_since(
                        group_id, now - self._cfg.chatter_interval_minutes * 60, self._cfg.context_messages)
                    self._chatter.maybe_start(group_id, now, samples)
            except Exception:
                # 单个群的主动发言出错（如数据库故障）不能拖住其他群，也不能影响后面的进化检查：记录完整堆栈后继续
                log.exception("[runner] chatter_failed group_id=%s", group_id)

    def _maybe_evolve(self, now: float) -> None:
        should_run, reason = self._evolver.should_run(now)
        if should_run:
            log.info("[runner] evolve_triggered reason=%s", reason)
            self._evolver.run(now)

    def _maybe_scan_stickers(self, now: float) -> None:
        """这一轮的消息处理完之后，按扫描间隔检查表情包目录；启动后的第一轮就会扫描一次。

        没有接入表情包库（stickers 为 None）时什么都不做。是否到了扫描间隔由表情包库自己判断，
        所以每一轮都调用它：未到间隔时直接返回，不会列目录。
        扫描出错（如数据库故障）不能影响后面的进化检查和下一轮轮询：记录完整堆栈后继续。
        """
        if self._stickers is None:
            return
        try:
            self._stickers.scan(now)
        except Exception:
            log.exception("[runner] sticker_scan_failed")

    @staticmethod
    def _alias(sender_id: str) -> str:
        """群聊样本里的发言人用稳定编号代替昵称。"""
        return f"成员{zlib.crc32(sender_id.encode('utf-8')) % 10000}"
