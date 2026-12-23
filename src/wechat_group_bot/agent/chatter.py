"""主动活跃模式：群里有新聊天时按固定节奏主动发几句话，并在随后的对话窗口里直接回复群成员的消息。

对话窗口在主动发言、问答回复或关键词回复发出之后打开（见 ChatterService.open_window）。
主动发言使用独立的活跃限流器（每小时上限取 chatter.max_per_hour），不占用问答的额度；
窗口内的回复计入问答的每小时额度（与问答共用同一个限流器，不受问答的每分钟上限约束），重启后仍占问答额度；
结果写入 qa_log，但状态都不是 answered，所以不会被风格进化当作问答样本。
接入表情包库后，主动发言与窗口内回复都可以带表情包：模型在回复里单独一行写「[表情: 编号]」，
程序在文字发出后发送对应的表情图片（见 agent/stickers.py 与 utils/text.parse_sticker_requests）。
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import replace
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import RULES_WITHOUT_QUESTION_MARK, build_context_messages
from wechat_group_bot.agent.qa import STICKER_ONLY_ANSWER, AnswerService
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.config import Config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.models import IMAGE_MSG, STICKER_MSG, NewMessage
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.text import parse_sticker_requests, strip_leading_mentions

log = logging.getLogger("wechat_group_bot.chatter")

SENT = "chatter_sent"
SKIPPED_QUIET = "chatter_skipped_quiet"
SKIPPED_RATE_LIMIT = "chatter_skipped_rate_limit"
FAILED = "chatter_failed"
CONVERSATION_ANSWERED = "conversation_answered"
CONVERSATION_SKIPPED_QUIET = "conversation_skipped_quiet"
CONVERSATION_SKIPPED_RATE_LIMIT = "conversation_skipped_rate_limit"
CONVERSATION_LLM_FAILED = "conversation_llm_failed"
CONVERSATION_SEND_FAILED = "conversation_send_failed"
# group_reply_mode=all 时，群成员直接发来的图片、表情包没有文字：用固定提示语标出「本次提问」，
# 让模型知道要结合这条图片/表情自然回应；问答记录里也保留一句可读的问题
IMAGE_ONLY_QUESTION = "（对方发来一张图片，没有附文字，请结合图片自然地回应）"
STICKER_ONLY_QUESTION = "（对方发来一个表情包，没有附文字，请结合表情自然地回应）"

# 写入 qa_log.question 的固定说明文字：主动发言不是谁的提问
LOGGED_QUESTION = "主动活跃"

# 活跃限流器的每分钟上限。每分钟上限本来用于挡住突发连发，而活跃消息的节奏已经由
# chatter.burst_gap_seconds 控制，所以放宽到每秒一条，实际不起约束作用
CHATTER_PER_MINUTE = 60


# 列表序号与项目符号。数字或括号编号后面不能再紧跟数字（「1.5 亿」是小数）；
# 短横线、星号等符号后面必须是空白或行尾（「-5 度」是负数、「*号」是按键名）：这些都不是序号
_LIST_MARKER = re.compile(r"^(?:\d{1,3}[.、)）](?!\d)|[（(]\d{1,3}[)）]|[-*•·](?=\s|$))\s*")
# 包裹整句的成对引号
_QUOTE_PAIRS = (("「", "」"), ("『", "』"), ("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'"))
# 开场白：「好的，以下是…」「以下是…」只起引出作用，以冒号、逗号等停顿标点结尾（或除此之外没有别的内容），
# 真正要发的消息在后面的行里
_PREAMBLE = re.compile(
    r"^(?:好的|当然|没问题|嗯|来|那)?[，,：:、\s]*(?:以下|下面)(?:是|为)(?:[^。！？!?]*[：:，,、]\s*|\s*)$")


def _clean_line(line: str) -> str:
    """去掉一行开头的 @、列表序号和包裹整句的引号。

    三者可以叠加出现（如「1. @甲 「第一句」」），所以反复清理到内容不再变化为止。
    """
    cleaned = strip_leading_mentions(line)
    while True:
        stripped = _LIST_MARKER.sub("", cleaned).strip()
        for opening, closing in _QUOTE_PAIRS:
            if len(stripped) >= 2 and stripped.startswith(opening) and stripped.endswith(closing):
                stripped = stripped[1:-1].strip()
                break
        stripped = strip_leading_mentions(stripped)
        if stripped == cleaned:
            return cleaned
        cleaned = stripped


def parse_burst(reply: str, limit: int) -> list[str]:
    """把模型「一行一条」的输出解析成可以直接发送的消息，最多 limit 条（超过时只取前面的）。

    每一行先清理（见 _clean_line）并丢弃空行，不会产生空消息。
    只起引出作用的开场白（「好的，以下是…」）也丢弃；但整段回复只有开场白时照常保留，
    宁可发一句开场白，也不发空消息。
    模型可能多输出几行或夹带空行：条数以配置的 messages_per_burst 为准，不采用模型自己数出来的条数。
    """
    return _message_lines(reply)[:limit]


def parse_burst_with_stickers(reply: str, limit: int) -> list[tuple[str, list[int]]]:
    """把带表情包请求的「一行一条」输出解析成最多 limit 条消息，每条是 (文字, 要跟着发出的表情编号)。

    清理与条数的规则与 parse_burst 相同。单独成行的表情请求（[表情: 编号]，见 utils/text.parse_sticker_requests）
    不算一条消息、不占条数，归在它上面那条消息：程序按行发送，表情跟着那条消息一起发出。
    开头就是表情请求（上面没有消息可归）时，它自己成为一条只发表情的消息（文字为空）。
    """
    items: list[tuple[str, list[int]]] = []
    for line in _message_lines(reply):
        text, sticker_ids = parse_sticker_requests(line)
        if sticker_ids and not text and items:
            items[-1][1].extend(sticker_ids)
        else:
            items.append((text, sticker_ids))
    return items[:limit]


def _message_lines(reply: str) -> list[str]:
    """清理后的非空行；只起引出作用的开场白丢弃，但整段回复只有开场白时照常保留（见 parse_burst）。"""
    lines = [line for line in map(_clean_line, reply.splitlines()) if line]
    messages = [line for line in lines if not _PREAMBLE.match(line)]
    return messages or lines


def _setting_key(name: str, group_id: str) -> str:
    """settings 表里按群保存的活跃状态键：键名带群 ID，各个群的发言节奏与对话窗口互不影响。"""
    return f"chatter_{name}_{group_id}"


class ChatterService:
    """发言时机由调用方传入的 now 判断；逐条发送与写记录之间的等待会让时间流逝，这些地方读取时钟。"""

    def __init__(self, db: Database, adapter: WeChatAdapter, llm: LLMClient, cfg: Config,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 stickers: StickerLibrary | None = None, reply_limiter: RateLimiter | None = None):
        self._db = db
        self._llm = llm
        self._cfg = cfg
        self._clock = clock
        gap = cfg.chatter_burst_gap_seconds
        # 主动发言走和问答相同的发送过程（发送前等待、复查免打扰、分段发送、计入限流），但用的是独立的活跃限流器：
        # 每小时上限取 chatter.max_per_hour，不占用问答的额度。
        # RateLimiter 只从 Config 里读上限，所以这里复制一份配置、把 limit 段换成活跃设置的取值；
        # 发送间隔取 burst_gap_seconds，上下界相同，发送前的等待因此是一个固定的时长
        limit_cfg = replace(cfg, per_group_hourly=cfg.chatter_max_per_hour, per_group_per_minute=CHATTER_PER_MINUTE,
                            min_interval_seconds=(gap, gap))
        self._limiter = RateLimiter(limit_cfg)
        # 表情包库与问答共用：主动发言、窗口内回复与问答看到的是同一份表情清单
        self._sender = AnswerService(db, adapter, llm, limit_cfg, self._limiter, clock, sleep, stickers)
        # 对话窗口内的回复计入问答的每小时额度：使用与问答共用的限流器（命令行入口传入问答在用的那个），
        # 重启恢复问答限流时 conversation_answered 记录也会占问答额度。
        # 没有传入时（单独使用本服务）自建一个按问答配置的限流器，计数只在本服务内生效。
        # 注意它不按每分钟上限检查（见 converse），条数由 chatter.max_replies_per_window 限制
        self._reply_limiter = reply_limiter if reply_limiter is not None else RateLimiter(cfg)
        self._reply_sender = AnswerService(db, adapter, llm, cfg, self._reply_limiter, clock, sleep, stickers)

    # ---- 主动发言 ----
    def due(self, group_id: str, now: float) -> bool:
        """现在是否该为这个群检查要不要主动发言。

        条件是开关开启、不在免打扰时段，且距上一次到期检查已满 interval_minutes（或还从没检查过）。
        主循环每一轮轮询都会调用它：不满足时就不必再去查群聊样本。
        """
        if not self._cfg.chatter_enabled:
            return False
        if self._limiter.in_quiet_hours(now):
            return False
        return self._interval_elapsed(group_id, now)

    def _interval_elapsed(self, group_id: str, now: float) -> bool:
        """这个群自上一次到期检查起是否已满 interval_minutes；还从没检查过时为 True。"""
        last = self._db.get_setting(_setting_key("last", group_id))
        return last is None or now - float(last) >= self._cfg.chatter_interval_minutes * 60

    def maybe_start(self, group_id: str, now: float, scene_samples: list[dict]) -> bool:
        """到点时为这个群主动发一轮消息，返回这一轮是否至少发出了一条。

        只有「开关开启、距上一次到期检查已满 interval_minutes、不在免打扰时段、场景里有群成员的新消息」
        时才会尝试，其余情况直接返回 False，既不发送也不往 qa_log 写记录：这些条件每一轮轮询都会被检查，
        逐次记录只会在 qa_log 里堆下大量无用的跳过记录。
        发言时机按调用方传入的 now 判断；对话窗口的截止时间按最后一条消息实际发出的时刻计算。
        """
        if not self.due(group_id, now):
            return False

        # 走到这里就是一次到期的检查：先把「上次检查时间」记为现在，下一个周期从这一刻起算。
        # 检查的节奏因此是固定的：没有可发言的场景、额度用尽、模型故障、中途出错，下一次检查都要再等一个间隔。
        # 不记录的话这个群会一直停在「到期」状态：模型故障或额度用尽时之后的每一轮轮询都会重新调用模型；
        # 冷清的群刚来第一条消息时，智能体也会在下一轮轮询里立刻插话，像是一直盯着群看
        self._db.set_setting(_setting_key("last", group_id), str(now))
        if not scene_samples:
            log.debug("[chatter] skipped group_id=%s reason=no_samples", group_id)
            return False
        if not self._limiter.check(group_id, now)[0]:
            self._record(group_id, "", 0, SKIPPED_RATE_LIMIT)
            return False

        version = self._db.active_style_version()
        # 人设、风格档案以及「不要使用 @、不要点名」的规则与问答共用。但主动发言的请求里只有群聊场景，
        # 没有带「本次提问」标记的消息，所以不带上「只回答带标记的那一条」这条规则（表情包清单照常附带）
        # 表情清单在这一轮发言里只取一次：系统提示词、请求里的用法说明、回复的解析都要用它
        catalog = self._sender.sticker_catalog()
        system_prompt = self._sender.system_prompt(version, rules=RULES_WITHOUT_QUESTION_MARK, catalog=catalog)
        try:
            reply = self._llm.chat(
                system_prompt,
                [{"role": "user", "content": self._burst_prompt(scene_samples, bool(catalog))}])
        except Exception as exc:
            log.error("[chatter] llm_failed group_id=%s error=%s", group_id, exc)
            self._record(group_id, "", version, FAILED)
            return False
        messages = self._burst_messages(reply, catalog)
        if not messages:
            log.error("[chatter] llm_empty_reply group_id=%s", group_id)
            self._record(group_id, "", version, FAILED)
            return False

        sent = 0
        for line, sticker_ids in messages:
            text = line[: self._cfg.max_reply_chars]
            # 只发表情的那条消息在问答记录里用占位符代替空回答（与问答一致，见 STICKER_ONLY_ANSWER）
            recorded = STICKER_ONLY_ANSWER if sticker_ids and not text else text
            # 生成与逐条发送都要花时间：每条消息发出前都按当前时刻重新检查免打扰与剩余额度
            allowed, reason = self._limiter.check(group_id, self._clock())
            if not allowed:
                status = SKIPPED_QUIET if reason == "quiet" else SKIPPED_RATE_LIMIT
                self._record(group_id, recorded, version, status)
                break
            # 文字发出后再发这条消息带的表情；文字与表情合起来是一条逻辑回复，只计一次活跃额度
            send_status = self._sender.send_reply(group_id, text, sticker_ids)
            if send_status != "sent":
                # 发送前复查到免打扰时段：这一条没有发出去，属于跳过而不是故障
                status = SKIPPED_QUIET if send_status == "quiet" else FAILED
                self._record(group_id, recorded, version, status)
                break
            self._record(group_id, recorded, version, SENT)
            sent += 1
        finished = self._clock()
        window_end = None
        if sent:
            # 对话窗口从最后一条消息发出后开始计时，回复条数从 0 重新计算
            window_end = self.open_window(group_id, finished)
        log.info("[chatter] burst group_id=%s sent=%s window_end=%s", group_id, sent, window_end)
        return sent > 0

    # ---- 对话窗口 ----
    def open_window(self, group_id: str, now: float) -> float | None:
        """为这个群打开一个对话窗口，返回窗口的截止时间；免打扰时段内不打开，返回 None。

        主动发言、问答回复和关键词回复发出去之后都会调用：紧接着的消息往往是对这条回复的追问，
        窗口内的普通消息不需要 @ 也会得到回复。窗口从 now 起持续 listen_seconds 秒，回复条数从 0 计；
        这个群已有的窗口截止得更晚时保留原来的截止时间（只延长、不缩短）。
        发言途中进入免打扰时段的不打开窗口：免打扰时段内本来就不会回复，留下窗口只会多出一串「因免打扰跳过」的记录。
        """
        if self._limiter.in_quiet_hours(now):
            return None
        self._db.set_setting(_setting_key("window_replies", group_id), "0")
        return self._extend_window(group_id, now)

    def _extend_window(self, group_id: str, now: float) -> float | None:
        """把已有对话窗口的截止时间至少延到 now + listen_seconds（只延长、不缩短），返回截止时间。

        窗口内每发出一条回复都会调用：对话还在继续时，从这条回复发出后重新计 listen_seconds 秒。
        若只按窗口打开的时刻计时，来回聊了几句之后窗口就到期了，紧接着的下一句话反而得不到回复。
        """
        if self._limiter.in_quiet_hours(now):
            return None
        end = now + self._cfg.chatter_listen_seconds
        current = self._db.get_setting(_setting_key("window_end", group_id))
        if current is not None:
            end = max(end, float(current))
        self._db.set_setting(_setting_key("window_end", group_id), str(end))
        return end

    def in_window(self, group_id: str, now: float) -> bool:
        """这个群此刻是否处于对话窗口内（主动发言、问答回复或关键词回复之后的 listen_seconds 秒之内）。

        关闭主动活跃后恒为 False：重启前留下的、还没结束的对话窗口不再让智能体回复。
        """
        if not self._cfg.chatter_enabled:
            return False
        end = self._db.get_setting(_setting_key("window_end", group_id))
        return end is not None and now < float(end)

    def window_replies_used(self, group_id: str) -> int:
        """当前对话窗口内已经回复的条数；没有发出去的回复不计入。"""
        return int(self._db.get_setting(_setting_key("window_replies", group_id), "0") or 0)

    def converse(self, msg: NewMessage, context: list[NewMessage], now: float) -> str:
        """回复对话窗口内的一条消息，返回写入 qa_log 的状态。

        提示词的组装与发送流程和问答相同（人设、风格档案、群聊上下文，以及标出来的要回复的那条消息），
        区别只在于它不需要 @。限流计入问答的每小时额度（与问答共用 reply_limiter，重启后仍占问答额度），
        但不受问答的每分钟上限约束：一个窗口内可以连续回复几条，条数由 chatter.max_replies_per_window 限制；
        发送前的等待仍取 chatter.burst_gap_seconds。
        """
        question = msg.text or (
            IMAGE_ONLY_QUESTION if msg.msg_type == IMAGE_MSG else
            STICKER_ONLY_QUESTION if msg.msg_type == STICKER_MSG else "")
        allowed, reason = self._reply_limiter.check(msg.group_id, now, per_minute=False)
        if not allowed:
            status = CONVERSATION_SKIPPED_QUIET if reason == "quiet" else CONVERSATION_SKIPPED_RATE_LIMIT
            return self._record_conversation(msg, "", 0, status, question=question)
        version = self._db.active_style_version()
        # 表情清单在这条回复里只取一次：系统提示词和回复的解析都要用它
        catalog = self._sender.sticker_catalog()
        system_prompt = self._sender.system_prompt(version, catalog=catalog)
        # 与问答一致：先给出群聊上下文，再单独标出本次要回复的那条消息，避免模型把上下文里其他人的发言也逐条回应
        messages = build_context_messages(context, self._cfg.anonymize_context)
        # 窗口内的消息同样可能附带图片、文件，或紧挨着一条表情包、引用了一条表情包：
        # 与问答共用同一套附件准备（下载/解析/截图），否则用户刚发完表情包再说话，智能体看不到它
        messages.append({"role": "user", "content": self._reply_sender.question_content(msg, question, context)})
        reply = self._reply_sender.generate_reply(system_prompt, messages, msg)
        if reply is None:
            log.error("[chatter] conversation_llm_failed group_id=%s sort_seq=%s error=%s",
                      msg.group_id, msg.sort_seq, "模型未返回回答（详见 [qa] 日志）")
            return self._record_conversation(msg, "", version, CONVERSATION_LLM_FAILED, question=question)
        # 对话窗口内的回复不 @ 任何人：即使打开了 qa.mention_asker（它只用于问答），或模型顺着上下文在开头 @ 了人，
        # 发出去之前也去掉。回复里单独成行的表情请求（[表情: 编号]）在文字发出后再发；
        # 去掉之后既没有文字、也没有表情请求的回复，按模型没有给出回复处理
        reply = strip_leading_mentions(reply)
        text, sticker_ids = self._sender.split_stickers(reply, catalog)
        if not text and not sticker_ids:
            log.error("[chatter] conversation_llm_empty_reply group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return self._record_conversation(msg, "", version, CONVERSATION_LLM_FAILED, question=question)

        text = text[: self._cfg.max_reply_chars]
        # 只发表情的回复在问答记录里用占位符代替空回答（与问答一致，见 STICKER_ONLY_ANSWER）
        recorded = STICKER_ONLY_ANSWER if sticker_ids and not text else text
        send_status = self._reply_sender.send_reply(msg.group_id, text, sticker_ids,
                                                    wait_seconds=self._cfg.chatter_burst_gap_seconds)
        if send_status != "sent":
            # 发送前复查到免打扰时段：这一条没有发出去，属于跳过而不是故障
            status = CONVERSATION_SKIPPED_QUIET if send_status == "quiet" else CONVERSATION_SEND_FAILED
            return self._record_conversation(msg, recorded, version, status, question=question)
        self._db.set_setting(_setting_key("window_replies", msg.group_id),
                             str(self.window_replies_used(msg.group_id) + 1))
        # 窗口随最后一条回复续期：聊得下去就一直保持开启，静默满 listen_seconds 秒才结束
        self._extend_window(msg.group_id, self._clock())
        return self._record_conversation(msg, recorded, version, CONVERSATION_ANSWERED, question=question)

    # ---- 限流状态恢复 ----
    def restore(self, now: float) -> None:
        """把最近一小时内发出去的主动消息重新计入活跃限流（主循环启动时调用一次）。

        与问答限流一样，活跃限流的计数只保存在内存里：不恢复的话每次重启都会清零，
        等于重启一次就多出一轮活跃额度。
        只恢复主动发言（chatter_sent）：窗口内回复计入的是问答额度，由问答限流器在启动时从
        recent_send_times（含 conversation_answered）恢复。
        """
        records = self._db.recent_qa_send_times((SENT,), now - 3600)
        for group_id, sent_at in records:
            self._limiter.record(group_id, sent_at)
        # 每次启动都重新开始第一个周期：还从没检查过的群，以及上次检查早已超过一个间隔的群（如停机后重启），
        # 都从启动时刻开始计。照搬一个过期的旧值，启动后群里出现的第一条消息就会立刻触发一轮主动发言。
        # 周期还没走完的群保留原值：已经等过的时间不必重新等一遍
        for group_id in self._cfg.groups:
            if self._interval_elapsed(group_id, now):
                self._db.set_setting(_setting_key("last", group_id), str(now))
        log.info("[chatter] restored records=%s", len(records))

    # ---- 内部 ----
    def _burst_messages(self, reply: str, catalog: list[dict]) -> list[tuple[str, list[int]]]:
        """把模型的回复拆成每条消息的文字与要跟着发出的表情编号。

        模型拿到了表情包清单时才识别表情请求；没有清单时这样的行按普通文字发送，行为与之前一致。
        catalog 是这一轮发言开始时取好的表情清单（见 maybe_start）。
        """
        limit = self._cfg.chatter_messages_per_burst
        if catalog:
            return parse_burst_with_stickers(reply, limit)
        return [(line, []) for line in parse_burst(reply, limit)]

    def _burst_prompt(self, scene_samples: list[dict], with_stickers: bool) -> str:
        """生成主动消息的请求：把这段时间的群聊样本列为场景，并要求模型一行一条地输出。

        样本里的发言人只有编号：群成员的昵称可以随意修改，交给模型既会诱导它点名，也可能被用来夹带指令。
        with_stickers 表示系统提示词里附带了表情包清单：这时再说明表情请求写在所跟随的那条消息的下一行。
        """
        transcript = "\n".join(f"{sample['sender_alias']}: {sample['text']}" for sample in scene_samples)
        requirements = [f"要求：{self._cfg.chatter_instruction}"]
        if with_stickers:
            requirements.append("想配合适的表情包时，在那条消息的下一行单独写「[表情: 编号]」。")
        requirements.append("每条消息单独占一行，按发送顺序排列；不要写序号，也不要输出任何别的内容。")
        return (f"下面是群里最近的聊天记录：\n{transcript}\n\n"
                f"请你像群里的普通成员一样，接着大家正在聊的话题发 {self._cfg.chatter_messages_per_burst} 条消息。\n"
                + "\n".join(requirements))

    def _record(self, group_id: str, answer: str, version: int, status: str) -> None:
        # 主动发言不是谁提出来的，提问者一栏留空；每条消息各记一行，限流恢复时才能按条数还原
        self._db.add_qa(group_id, "", LOGGED_QUESTION, answer, version, status, self._clock())
        log.info("[chatter] group_id=%s status=%s style_version=%s", group_id, status, version)

    def _record_conversation(self, msg: NewMessage, answer: str, version: int, status: str,
                             question: str | None = None) -> str:
        self._db.add_qa(msg.group_id, msg.sender_name, msg.text if question is None else question,
                        answer, version, status, self._clock())
        log.info("[chatter] group_id=%s sort_seq=%s status=%s style_version=%s",
                 msg.group_id, msg.sort_seq, status, version)
        return status
