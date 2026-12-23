"""主循环：发现白名单群的新消息，按路由分发，推进游标，检查主动发言的时机，并按计划触发风格进化。

每条消息最多处理一次：游标在处理之前就推进，处理途中进程崩溃时这条消息不会被重复处理。
每一轮还会检查表情包目录（按扫描间隔为新文件建立索引，见 agent/stickers.py）。

发现新消息有两种方式，处理流程相同（都经过 Runner._process）：
- 常驻运行（run_forever）：MessageListener 线程只负责读取新消息并排队，主线程只负责处理队列里的消息。
  主线程生成回复、等待发送间隔、发送消息期间，新消息照常被发现，不会被这段时间挡住。
- tick()：在调用它的线程里直接读取并处理当前可读的消息，用于测试与不需要常驻线程的场合。
  两种方式不能同时使用，否则同一条消息会被处理两次。
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.chatter import ChatterService
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.qa import ANSWERED, AnswerService
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.agent.welcome import WelcomeService
from wechat_group_bot.config import GROUP_REPLY_MODE_ALL, Config, KeywordRule
from wechat_group_bot.core.dispatcher import route
from wechat_group_bot.core.keyword import in_cooldown
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.core.trigger import is_stale
from wechat_group_bot.models import IMAGE_MSG, STICKER_MSG, NewMessage
from wechat_group_bot.storage.db import Database

log = logging.getLogger("wechat_group_bot.runner")

# 监听线程交给主线程的队列最多积压多少条消息：主线程处理一条回复可能要几十秒，
# 队列给这段时间里突发的新消息留出余量；超过时丢弃最旧的消息（见 MessageListener._enqueue）
LISTENER_QUEUE_SIZE = 200
# 停止时最多等监听线程多久：它只在做一次读取，通常立刻退出；超时也不必继续等（它是守护线程，不会卡住进程退出）
LISTENER_STOP_TIMEOUT_SECONDS = 2


class MessageListener:
    """监听线程：不断读取白名单群的新消息，按先后顺序放进有界队列，由主线程取走处理。

    为什么要单独一个线程：主线程处理一条消息要调用模型、等待发送间隔、发送，这段时间可能长达几十秒；
    读取新消息若也放在主线程，期间群里来的消息要等当前这条处理完才会被发现。

    线程里只做两件事：调用 adapter.messages_after 读取、把消息放进队列。它不访问本项目的 Database：
    Database 只有一个在主线程创建的 sqlite 连接，sqlite 默认不允许跨线程使用。所以「已见位置」只保存在内存里，
    持久化的游标仍由主线程在处理每条消息之前推进；进程重启后监听线程从游标重新开始，
    队列里没来得及处理的消息会被重新读取。

    停止由 threading.Event 控制：stop() 置位后，线程做完当前这一轮读取就退出。
    线程是守护线程，主线程退出时不会被它卡住。
    """

    def __init__(self, groups: tuple[str, ...], adapter: WeChatAdapter, inbox: queue.Queue[NewMessage], *,
                 batch_size: int, interval_seconds: float, seen: dict[str, int]):
        self._groups = tuple(groups)
        self._adapter = adapter
        self._inbox = inbox
        self._batch_size = batch_size
        self._interval_seconds = interval_seconds
        # 每个群已经放进队列的最大 sort_seq，只保存在内存里；groups 里的每个群都应在 seen 中有起点
        self._seen = dict(seen)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="message-listener", daemon=True)

    def start(self) -> None:
        """启动监听线程（只能启动一次）。"""
        self._thread.start()

    def stop(self) -> bool:
        """请求监听线程退出并等待它结束，返回它是否在 LISTENER_STOP_TIMEOUT_SECONDS 内退出。

        可以重复调用，也可以在 start() 之前调用（没有线程在运行时直接返回 True）。
        """
        self._stop.set()
        if not self._thread.is_alive():
            return True
        self._thread.join(LISTENER_STOP_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            log.warning("[listener] stop_timeout waited_seconds=%s", LISTENER_STOP_TIMEOUT_SECONDS)
            return False
        return True

    def poll_once(self) -> None:
        """对每个白名单群读取一轮新消息并入队。"""
        for group_id in self._groups:
            try:
                self._poll_group(group_id)
            except Exception:
                # 单个群读取出错（如微信数据库暂时不可读）不能让监听线程退出，也不能拖住其他群：记录完整堆栈后继续
                log.exception("[listener] poll_failed group_id=%s", group_id)

    def _poll_group(self, group_id: str) -> None:
        for message in self._adapter.messages_after(group_id, self._seen[group_id], self._batch_size):
            self._enqueue(message)
            # 入队之后才推进已见位置：入队途中出错时，这条消息还会在下一轮被读到
            self._seen[group_id] = message.sort_seq

    def _enqueue(self, message: NewMessage) -> None:
        """把一条消息放进队列；队列已满时丢弃最旧的一条，给新消息腾出位置。

        队列满说明主线程处理不过来。被丢弃的消息不会再被处理：已见位置已经越过它，不会重新入队
        （与「宁可漏答一条，也不重复回复」的取舍一致）。
        """
        while True:
            try:
                self._inbox.put_nowait(message)
                return
            except queue.Full:
                try:
                    dropped = self._inbox.get_nowait()
                except queue.Empty:
                    # 主线程刚好取走了一条消息，队列有了空位：直接重试入队
                    continue
                log.warning("[listener] queue_overflow dropped_group_id=%s dropped_sort_seq=%s "
                            "group_id=%s sort_seq=%s",
                            dropped.group_id, dropped.sort_seq, message.group_id, message.sort_seq)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            # 用停止事件代替 sleep：stop() 一置位就立即醒来退出，不必等完整个间隔
            self._stop.wait(self._interval_seconds)


@dataclass(frozen=True)
class _PendingMention:
    """一条只 @ 了智能体、还没说话的待定消息：等同一发送者随后补充一句话，或到期后按固定提示语回答。

    只保存在内存里，程序重启后丢失：重启后这条只 @ 的消息不再补答，可以接受（与重启后的游标一致）。
    """
    message: NewMessage
    deadline: float


class Runner:
    def __init__(self, cfg: Config, db: Database, adapter: WeChatAdapter, qa: AnswerService,
                 evolver: Evolver, limiter: RateLimiter, clock: Callable[[], float] = time.time,
                 welcome: WelcomeService | None = None, chatter: ChatterService | None = None,
                 stickers: StickerLibrary | None = None):
        self._cfg = cfg
        self._db = db
        self._adapter = adapter
        self._qa = qa
        self._evolver = evolver
        self._limiter = limiter
        self._clock = clock
        self._welcome = welcome
        self._chatter = chatter
        self._stickers = stickers
        # 只 @ 了智能体、还没说话的消息，按 (群 ID, 发送者 ID) 记录，等同一发送者随后补充一句话。
        # 只在内存中（重启后丢失可以接受）；监听线程不碰它，只在主线程处理消息与周期性检查时读写
        self._pending_mentions: dict[tuple[str, str], _PendingMention] = {}

    def startup(self) -> dict[str, int]:
        """启动时恢复重启前的限流计数，并以每个群当前最新的消息为起点，不处理历史消息。

        返回每个群当前的游标（已经处理到哪条消息）：常驻模式以它作为监听线程的起点，游标之前的消息不再处理。
        """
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
        return {group_id: self._db.get_cursor(group_id) for group_id in self._cfg.groups}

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
        self._periodic_checks()
        return handled

    def _poll_group(self, group_id: str) -> int:
        """tick() 用：直接读取并处理一个群自上次游标以来的新消息（不经过监听线程），返回处理条数。"""
        cursor = self._db.get_cursor(group_id) or 0
        handled = 0
        for message in self._adapter.messages_after(group_id, cursor, self._cfg.poll_batch_size):
            self._process(message)
            handled += 1
        return handled

    def run_forever(self) -> None:
        """常驻运行：监听线程读取新消息并排队，主线程处理队列里的消息，直到被 Ctrl+C 打断。

        主循环因任何异常退出（包括 KeyboardInterrupt）时都先停止监听线程，再把异常交给调用方；
        数据库由调用方关闭。
        """
        # 先照旧初始化游标，再以游标为「已见位置」的起点启动监听线程：游标之前的消息已经处理过（或启动时就跳过了），不再入队
        cursors = self.startup()
        inbox: queue.Queue[NewMessage] = queue.Queue(maxsize=LISTENER_QUEUE_SIZE)
        listener = MessageListener(self._cfg.groups, self._adapter, inbox,
                                   batch_size=self._cfg.poll_batch_size,
                                   interval_seconds=self._cfg.poll_interval_seconds, seen=cursors)
        listener.start()
        log.info("[runner] started groups=%s", list(self._cfg.groups))
        try:
            self._serve(inbox)
        finally:
            listener.stop()

    def _serve(self, inbox: queue.Queue[NewMessage]) -> None:
        """常驻模式的主循环：处理监听线程放进队列的消息，并周期性地做主动发言、表情包扫描、风格进化的检查。

        检查的时机：启动时一次；之后群里没有待处理的消息时（等满一个轮询间隔队列仍是空的），
        或者处理上一条消息就花了超过一个轮询间隔时——处理一条回复可能要几十秒，检查不能一直被推迟。
        """
        self._periodic_checks()
        last_checks = self._clock()
        while True:
            try:
                message = self._next_message(inbox)
                if message is not None:
                    self._process(message)
                now = self._clock()
                if message is None or now - last_checks >= self._cfg.poll_interval_seconds:
                    self._periodic_checks()
                    last_checks = now
            except Exception:
                # 处理一条消息或做周期性检查时出错（如本项目的数据库故障）不能让常驻进程退出：记录完整堆栈后继续。
                # 写不进游标的那条消息不会被重新处理（它已经出队），也不会被回答
                log.exception("[runner] tick_failed")

    def _next_message(self, inbox: queue.Queue[NewMessage]) -> NewMessage | None:
        """取出下一条待处理的消息；等满一个轮询间隔仍没有新消息时返回 None。"""
        try:
            return inbox.get(timeout=self._cfg.poll_interval_seconds)
        except queue.Empty:
            return None

    def _process(self, message: NewMessage) -> None:
        """处理一条消息：先推进游标再分发（tick() 与常驻模式共用）。"""
        group_id = message.group_id
        # 先推进游标再处理：崩溃后重启时这条消息不会再次进入处理流程（宁可漏答一条，也不重复回复）
        now = self._clock()
        self._db.set_cursor(group_id, message.sort_seq, now)
        try:
            self._handle(message, now)
        except Exception:
            # 单条消息处理出错不能卡住后面的消息：记录后继续处理下一条（游标已推进）
            log.exception("[runner] handle_failed group_id=%s sort_seq=%s", group_id, message.sort_seq)

    def _periodic_checks(self) -> None:
        """一轮消息处理完之后的周期性检查：先回答已到期的待定 @（只 @ 没说话、也没等到补充的消息），
        再逐个群检查是否到了主动发言的时机、按扫描间隔检查表情包目录、按计划触发风格进化。
        各项检查自己处理出错的情况，互不影响。"""
        self._answer_expired_mentions(self._clock())
        self._maybe_chatter()
        self._maybe_scan_stickers(self._clock())
        self._maybe_evolve(self._clock())

    def _handle(self, message: NewMessage, now: float) -> None:
        # 先把已经过期的待定 @ 按「只 @ 没说话」回答掉：超过截止时间才补来的文本不能合并进那条 @
        self._answer_expired_mentions(now)
        decision = route(message, self._cfg)
        # @ 之后同一发送者补的一句话：把这句话当作提问（问题就是它的正文，上下文取到这条为止），走普通问答流程
        # （限流、时效、游标照常）。它优先于关键词匹配与对话窗口内的 converse，也不写入群聊样本。
        # 只有空白的消息不算补充的话，待定 @ 继续等到期
        key = (message.group_id, message.sender_id)
        pending = self._pending_mentions.get(key) if decision.kind in ("keyword", "sample") else None
        if pending is not None and message.text.strip():
            del self._pending_mentions[key]
            log.info("[runner] mention_followup_merged group_id=%s sender_id=%s sort_seq=%s mention_sort_seq=%s",
                     message.group_id, message.sender_id, message.sort_seq, pending.message.sort_seq)
            self._answer_question(message, message.text, now)
            return
        if decision.kind == "qa":
            if decision.question:
                self._answer_question(message, decision.question, now)
            elif self._cfg.mention_followup_seconds > 0:
                # 只 @ 没说话：先记为待定，等同一发送者补一句话；到期仍没补充再按固定提示语回答一次。
                # 同一人再次只 @ 时覆盖原来的记录，截止时间从新的这条重新算
                deadline = now + self._cfg.mention_followup_seconds
                self._pending_mentions[key] = _PendingMention(message, deadline)
                log.info("[runner] mention_pending group_id=%s sender_id=%s sort_seq=%s deadline=%s",
                         message.group_id, message.sender_id, message.sort_seq, deadline)
            else:
                # 配置为 0 秒：不等待补充，立即按「只 @ 没说话」回答
                self._answer_question(message, "", now)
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
            if self._cfg.group_reply_mode == GROUP_REPLY_MODE_ALL:
                # all 模式：白名单群里每条群成员的文本消息都直接回复，不需要 @，也不检查对话窗口与
                # 每窗口回复条数；限流、免打扰、时效照常生效（见 _reply_as_conversation / converse）
                self._reply_as_conversation(message, now)
            elif (self._chatter is not None and self._chatter.in_window(message.group_id, now)
                    and not is_stale(message, now, self._cfg.max_question_age_minutes)
                    and self._chatter.window_replies_used(message.group_id)
                    < self._cfg.chatter_max_replies_per_window):
                # 对话窗口内的普通消息：照常写入群聊样本（它也是群成员的新消息），然后直接回复，不需要 @。
                # 是否在窗口内、窗口的回复条数是否用完由活跃服务按群记录；回复计入问答的每小时额度
                # （见 ChatterService.converse）。停机期间积压的旧消息只写样本、不回复：
                # 对话窗口可能是重启前留下的，回复一条一小时前的消息只会让人莫名其妙
                self._chatter.converse(message, self._context_for(message), now)
        elif decision.kind == "media":
            # all 模式：群成员直接发来的图片、表情包也像一条发言那样得到回应（直接发的文件仍只作上下文）；
            # 表情包看不到时（未开启识别）不回复，否则只会答非所问
            if (self._cfg.group_reply_mode == GROUP_REPLY_MODE_ALL
                    and (message.msg_type == IMAGE_MSG
                         or (message.msg_type == STICKER_MSG and self._cfg.stickers_recognize_received))):
                self._reply_as_conversation(message, now)
        # window 模式下 media（图片、文件）只用于问答上下文：既不回复也不写群聊样本

    def _reply_as_conversation(self, message: NewMessage, now: float) -> None:
        """all 模式下把一条群消息当作普通发言直接回复：不需要 @，不看对话窗口。

        回复走与对话窗口相同的 converse（计入问答每小时额度、免打扰、发送前随机等待等）。
        停机期间积压的旧消息不回复：迟到的回应已经没有意义，还会占用限流额度
        """
        if self._chatter is None:
            return
        if is_stale(message, now, self._cfg.max_question_age_minutes):
            log.info("[runner] reply_all_stale group_id=%s sort_seq=%s",
                     message.group_id, message.sort_seq)
            return
        self._chatter.converse(message, self._context_for(message), now)

    def _answer_question(self, message: NewMessage, question: str, now: float) -> None:
        """走问答流程回答一个问题（问题文本为空时由问答服务换成固定提示语）。

        回复发出去之后打开这个群的对话窗口：提问者紧接着的追问不需要 @ 也会得到回复。
        """
        if self._qa.answer(message, question, self._context_for(message), now) == ANSWERED:
            self._open_window(message.group_id)

    def _answer_expired_mentions(self, now: float) -> None:
        """截止时间已过、还没等到同一发送者补充的待定 @：按「只 @ 没说话」回答一次并清除。

        在主线程处理每条消息之前与每轮周期性检查时调用；每条待定记录各自兜住异常，
        回答某一条出错不影响当前消息与后面的消息，也不会反复重试（记录已经清除）。
        """
        expired = [(key, pending) for key, pending in self._pending_mentions.items() if pending.deadline <= now]
        for key, pending in expired:
            del self._pending_mentions[key]
            try:
                self._answer_question(pending.message, "", now)
            except Exception:
                log.exception("[runner] handle_failed group_id=%s sort_seq=%s",
                              pending.message.group_id, pending.message.sort_seq)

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
        if self._chatter is None or self._cfg.group_reply_mode == GROUP_REPLY_MODE_ALL:
            # all 模式每条消息都会回复，不再按间隔主动找话题，避免重复发言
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
