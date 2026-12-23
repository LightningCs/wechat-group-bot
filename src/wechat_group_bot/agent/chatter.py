"""对话窗口：被 @ 提问得到回答、或关键词回复发出之后，该群进入一段时间的对话窗口。

窗口内群成员的消息（不需要 @）由 converse 直接回复，每条成功发出的回复会把窗口续期；
窗口内回复计入问答的每小时额度（与问答共用同一个限流器，不受问答的每分钟上限约束），重启后仍占问答额度；
结果写入 qa_log，状态以 conversation_ 开头（不是 answered），所以不会被风格进化当作问答样本。
窗口内回复不带 @，也可以带表情包：模型在回复里单独一行写「[表情: 编号]」，程序在文字发出后发送对应的表情图片。
all 模式（group_reply_mode=all）下每条群消息、直接发来的图片也走这里的 converse。
"""
from __future__ import annotations

import logging
import time
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import build_context_messages
from wechat_group_bot.agent.qa import STICKER_ONLY_ANSWER, AnswerService
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.config import Config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.models import IMAGE_MSG, STICKER_MSG, NewMessage
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.text import strip_leading_mentions

log = logging.getLogger("wechat_group_bot.chatter")

CONVERSATION_ANSWERED = "conversation_answered"
CONVERSATION_SKIPPED_QUIET = "conversation_skipped_quiet"
CONVERSATION_SKIPPED_RATE_LIMIT = "conversation_skipped_rate_limit"
CONVERSATION_SKIPPED_DESKTOP = "conversation_skipped_desktop"
CONVERSATION_LLM_FAILED = "conversation_llm_failed"
CONVERSATION_SEND_FAILED = "conversation_send_failed"
# group_reply_mode=all 时，群成员直接发来的图片、表情包没有文字：用固定提示语标出「本次提问」，
# 让模型知道要结合这条图片/表情自然回应；问答记录里也保留一句可读的问题
IMAGE_ONLY_QUESTION = "（对方发来一张图片，没有附文字，请结合图片自然地回应）"
STICKER_ONLY_QUESTION = "（对方发来一个表情包，没有附文字，请结合表情自然地回应）"


def _setting_key(name: str, group_id: str) -> str:
    """settings 表里按群保存的对话窗口状态键：键名带群 ID，各个群的窗口互不影响。"""
    return f"chatter_{name}_{group_id}"


class ChatterService:
    """对话窗口与窗口内回复；发言时机由调用方传入的 now 判断，发送与写记录之间的等待读取时钟。"""

    def __init__(self, db: Database, adapter: WeChatAdapter, llm: LLMClient, cfg: Config,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 stickers: StickerLibrary | None = None, reply_limiter: RateLimiter | None = None,
                 desktop_ready: Callable[[], bool] | None = None):
        self._db = db
        self._cfg = cfg
        self._clock = clock
        # 对话窗口内的回复计入问答的每小时额度：使用与问答共用的限流器（命令行入口传入问答在用的那个），
        # 重启恢复问答限流时 conversation_answered 记录也会占问答额度。
        # 没有传入时（单独使用本服务）自建一个按问答配置的限流器，计数只在本服务内生效。
        # 它不按每分钟上限检查（见 converse）：窗口内的连续回复不受每群每分钟 X 条的限制。
        self._reply_limiter = reply_limiter if reply_limiter is not None else RateLimiter(cfg)
        # 回复走与问答相同的发送过程（发送前等待、复查免打扰、分段发送、计入限流）；
        # 表情包库与问答共用：窗口内回复与问答看到的是同一份表情清单
        self._reply_sender = AnswerService(db, adapter, llm, cfg, self._reply_limiter, clock, sleep, stickers,
                                           desktop_ready=desktop_ready)

    # ---- 对话窗口 ----
    def open_window(self, group_id: str, now: float) -> float | None:
        """为这个群打开对话窗口，返回窗口的截止时间；免打扰时段内不打开，返回 None。

        问答回复和关键词回复发出去之后调用：紧接着的消息往往是对这条回复的追问，
        窗口内的普通消息不需要 @ 也会得到回复。窗口从 now 起持续 listen_seconds 秒；
        这个群已有的窗口截止得更晚时保留原来的截止时间（只延长、不缩短）。
        免打扰时段内不打开：这段时间本来就不会回复，留下窗口只会多出一串「因免打扰跳过」的记录。
        """
        return self._extend_window(group_id, now)

    def _extend_window(self, group_id: str, now: float) -> float | None:
        """把已有对话窗口的截止时间至少延到 now + listen_seconds（只延长、不缩短），返回截止时间。

        窗口内每成功发出一条回复都会调用：对话还在继续时，从这条回复发出后重新计 listen_seconds 秒。
        若只按窗口打开的时刻计时，来回聊了几句之后窗口就到期了，紧接着的下一句话反而得不到回复。
        """
        if self._reply_limiter.in_quiet_hours(now):
            return None
        end = now + self._cfg.chatter_listen_seconds
        current = self._db.get_setting(_setting_key("window_end", group_id))
        if current is not None:
            end = max(end, float(current))
        self._db.set_setting(_setting_key("window_end", group_id), str(end))
        return end

    def in_window(self, group_id: str, now: float) -> bool:
        """这个群此刻是否处于对话窗口内（问答回复或关键词回复之后的 listen_seconds 秒之内）。

        关闭对话窗口（chatter.enabled=false）后恒为 False：重启前留下的、还没结束的窗口不再让智能体回复。
        """
        if not self._cfg.chatter_enabled:
            return False
        end = self._db.get_setting(_setting_key("window_end", group_id))
        return end is not None and now < float(end)

    def converse(self, msg: NewMessage, context: list[NewMessage], now: float) -> str:
        """回复对话窗口内（或 all 模式下）的一条消息，返回写入 qa_log 的状态。

        提示词的组装与发送流程和问答相同（人设、风格档案、群聊上下文，以及标出来的要回复的那条消息），
        区别只在于它不需要 @。限流计入问答的每小时额度（与问答共用 reply_limiter，重启后仍占问答额度），
        但不受问答的每分钟上限约束：窗口内可以连续回复，没有条数上限，静默满 listen_seconds 秒窗口才结束；
        发送前的等待取 chatter.reply_gap_seconds。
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
        catalog = self._reply_sender.sticker_catalog()
        system_prompt = self._reply_sender.system_prompt(version, catalog=catalog)
        # 与问答一致：先给出群聊上下文，再单独标出本次要回复的那条消息，避免模型把上下文里其他人的发言也逐条回应
        messages = build_context_messages(context, self._cfg.anonymize_context)
        # 消息同样可能附带图片、文件，或紧挨着一条表情包、引用了一条表情包：
        # 与问答共用同一套附件准备（下载/解析/截图），否则用户刚发完表情包再说话，智能体看不到它
        messages.append({"role": "user", "content": self._reply_sender.question_content(msg, question, context)})
        reply = self._reply_sender.generate_reply(system_prompt, messages, msg)
        if reply is None:
            log.error("[chatter] conversation_llm_failed group_id=%s sort_seq=%s error=%s",
                      msg.group_id, msg.sort_seq, "模型未返回回答（详见 [qa] 日志）")
            return self._record_conversation(msg, "", version, CONVERSATION_LLM_FAILED, question=question)
        # 窗口内的回复不 @ 任何人：即使打开了 qa.mention_asker（它只用于问答），或模型顺着上下文在开头 @ 了人，
        # 发出去之前也去掉。回复里单独成行的表情请求（[表情: 编号]）在文字发出后再发；
        # 去掉之后既没有文字、也没有表情请求的回复，按模型没有给出回复处理
        reply = strip_leading_mentions(reply)
        text, sticker_ids = self._reply_sender.split_stickers(reply, catalog)
        if not text and not sticker_ids:
            log.error("[chatter] conversation_llm_empty_reply group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return self._record_conversation(msg, "", version, CONVERSATION_LLM_FAILED, question=question)

        text = text[: self._cfg.max_reply_chars]
        # 只发表情的回复在问答记录里用占位符代替空回答（与问答一致，见 STICKER_ONLY_ANSWER）
        recorded = STICKER_ONLY_ANSWER if sticker_ids and not text else text
        send_status = self._reply_sender.send_reply(msg.group_id, text, sticker_ids,
                                                    wait_seconds=self._cfg.chatter_reply_gap_seconds)
        if send_status != "sent":
            # 发送前复查到免打扰时段：这一条没有发出去，属于跳过而不是故障
            status = (CONVERSATION_SKIPPED_QUIET if send_status == "quiet"
                      else CONVERSATION_SKIPPED_DESKTOP if send_status == "desktop_unavailable"
                      else CONVERSATION_SEND_FAILED)
            return self._record_conversation(msg, recorded, version, status, question=question)
        # 窗口随最后一条回复续期：聊得下去就一直保持开启，静默满 listen_seconds 秒才结束
        self._extend_window(msg.group_id, self._clock())
        return self._record_conversation(msg, recorded, version, CONVERSATION_ANSWERED, question=question)

    def _record_conversation(self, msg: NewMessage, answer: str, version: int, status: str,
                             question: str | None = None) -> str:
        self._db.add_qa(msg.group_id, msg.sender_name, msg.text if question is None else question,
                        answer, version, status, self._clock())
        log.info("[chatter] group_id=%s sort_seq=%s status=%s style_version=%s",
                 msg.group_id, msg.sort_seq, status, version)
        return status
