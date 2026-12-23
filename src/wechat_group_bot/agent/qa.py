"""问答流程、关键词回复生成，以及统一的发送流程。"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import REPLY_RULES, StyleProfile, build_context_messages, render_system_prompt
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.core.trigger import is_stale
from wechat_group_bot.models import FILE_MSG, IMAGE_MSG, STICKER_MSG, TEXT_MSG, NewMessage
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.documents import SUPPORTED_SUFFIXES, extract_text
from wechat_group_bot.utils.images import IMAGE_SUFFIXES, encode_image, jpeg_data_url
from wechat_group_bot.utils.text import parse_sticker_requests, split_text, strip_leading_mentions

log = logging.getLogger("wechat_group_bot.qa")

ANSWERED = "answered"
SKIPPED_RATE_LIMIT = "skipped_rate_limit"
SKIPPED_QUIET = "skipped_quiet"
SKIPPED_STALE = "skipped_stale"
LLM_FAILED = "llm_failed"
SEND_FAILED = "send_failed"
# 发送前发现桌面不可用（熄屏/锁屏），等满 qa.max_question_age_minutes 仍未恢复：这条回复没有发出去，跳过而非发送故障
SEND_SKIPPED_DESKTOP = "send_skipped_desktop"

SEGMENT_CHARS = 500
# 提示词里标出「本次要回答的那一条」的标记：系统提示词的回答规则要求模型只回应带这个标记的消息。
# 对话窗口内的回复（见 agent/chatter.py）沿用同一个标记，才能适用同一套回答规则
QUESTION_MARK = "【本次提问】"
# 问题文本为空（群友只 @ 了智能体、没说话）时交给模型的「本次提问」，也写进 qa_log.question 便于排查：
# 让模型知道对方只是 @ 了它，结合上下文自然回应
EMPTY_QUESTION_TEXT = "（对方只是 @ 了你，没有说具体内容）"
# 只发表情、没有文字的回复写进 qa_log.answer 的占位符。answer 留空的话，风格进化会把这条「已回答」的记录
# 当成一个回答为空的样本
STICKER_ONLY_ANSWER = "[表情包]"


# 附件处理（下载、解析）的最长等待时间。主循环是单线程的：附件处理得再久，也不能让轮询一直停在这里
ATTACHMENT_TIMEOUT_SECONDS = 60
# 发送回复之前，还在运行的附件线程最多再等这么久。附件线程里只有表情包截图（见 capture_sticker）会操作微信窗口：
# 它还在运行时发送回复，两边争用同一个窗口，回复可能被发进截图线程刚打开的会话
ATTACHMENT_JOIN_SECONDS = 2
# 发送前发现桌面不可用（熄屏/锁屏）时，每隔这么久再检查一次桌面是否恢复
DESKTOP_CHECK_INTERVAL_SECONDS = 2
# 表情包截图的截止时间（从开始截图起算的秒数）：截图线程自己按它放弃，所以必须小于 ATTACHMENT_TIMEOUT_SECONDS——
# 问答流程不再等它之后，它不能还在操作微信窗口
STICKER_CAPTURE_TIMEOUT_SECONDS = 45
ATTACHMENT_LABEL = "附件内容（节选）："
# 随问题附带的表情包截图前面的说明。截图只是聊天窗口里的一块画面，不说明的话模型不知道这张图是什么
STICKER_SCREENSHOT_LABEL = "提问之前群里那条表情包的截图："
# 被引用消息的原始类型码里，表示表情包的那几个（旧版 47，4.x 新版 11000）
QUOTED_STICKER_TYPES = ("47", "11000")


def _is_sticker_reference(m: NewMessage) -> bool:
    """表情包消息本身，或引用回复了一条表情包的消息。

    引用回复没有可下载的文件，但被引用的那条表情包往往还在聊天窗口里：把它当作表情包引用去截图。
    """
    return m.msg_type == STICKER_MSG or (m.msg_type == TEXT_MSG and m.quoted_type in QUOTED_STICKER_TYPES)


def _nearest_attachments(question: NewMessage, context: list[NewMessage], lookback: int, max_age_minutes: int
                         ) -> tuple[NewMessage | None, NewMessage | None, NewMessage | None]:
    """提问之前的最近 lookback 条消息里，距提问不超过 max_age 分钟的图片、文件与表情包（含引用表情包的回复），
    各取离提问最近的一个。

    新旧按消息的发送时间计算，而不是按当前时间：停机后补答时，附件算不算「刚发的」只取决于它与提问的先后。
    """
    # lookback 为 0 表示不附带附件。不能直接写 context[-lookback:]：切片 [-0:] 会取到全部
    window = context[-lookback:] if lookback > 0 else []
    fresh = [m for m in window if question.msg_time - m.msg_time <= max_age_minutes * 60]
    return (next((m for m in reversed(fresh) if m.msg_type == IMAGE_MSG), None),
            next((m for m in reversed(fresh) if m.msg_type == FILE_MSG), None),
            next((m for m in reversed(fresh) if _is_sticker_reference(m)), None))


class AnswerService:
    """把一条需要回复的消息变成发出去的文本，并记录结果。"""

    def __init__(self, db: Database, adapter: WeChatAdapter, llm: LLMClient, cfg: Config,
                 limiter: RateLimiter, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, stickers: StickerLibrary | None = None,
                 desktop_ready: Callable[[], bool] | None = None):
        self._db = db
        self._adapter = adapter
        self._llm = llm
        self._cfg = cfg
        self._limiter = limiter
        self._clock = clock
        self._sleep = sleep
        # 表情包库：接入后系统提示词附带表情清单，回复里的表情请求（[表情: 编号]）会作为图片发出。不接入时行为与之前一致
        self._stickers = stickers
        # 桌面可用性检查（见 utils/desktop.py）：熄屏/锁屏时发送必然失败，等桌面恢复再发。
        # 不传（None）时不检查：单测与不依赖 Windows 桌面的调用方保持原行为
        self._desktop_ready = desktop_ready
        # 最近一次附件处理线程。主循环是单线程的，只在处理提问时读写，用来保证同一时间只有一个附件线程在运行
        self._attachment_worker: threading.Thread | None = None

    # ---- 问答 ----
    def answer(self, msg: NewMessage, question: str, context: list[NewMessage], now: float) -> str:
        """处理一条提问，返回写入 qa_log 的状态。

        提问之前紧挨着的图片与文件会随问题一并交给模型；附件拿不到时照常只回答文字，
        带图片的请求失败时也退回只带文字的请求重试一次。
        回复里单独成行的「[表情: 编号]」是表情包请求：文字发出后再发对应的表情图片，整条回复只计一次限流。
        question 为空表示群友只 @ 了智能体、没说话：改用固定提示语 EMPTY_QUESTION_TEXT 交给模型，并记入 qa_log。
        """
        if not question:
            question = EMPTY_QUESTION_TEXT
        if is_stale(msg, now, self._cfg.max_question_age_minutes):
            return self._record(msg, question, "", 0, SKIPPED_STALE)
        allowed, reason = self._limiter.check(msg.group_id, now)
        if not allowed:
            status = SKIPPED_QUIET if reason == "quiet" else SKIPPED_RATE_LIMIT
            return self._record(msg, question, "", 0, status)

        version = self._db.active_style_version()
        # 表情清单在一次回复里只取一次：组装系统提示词和解析回复都要用它
        catalog = self.sticker_catalog()
        system_prompt = self.system_prompt(version, catalog=catalog)
        messages = build_context_messages(context, self._cfg.anonymize_context)
        # 明确标出本次要回答的提问，避免模型把上下文里其他人的发言也当作问题逐条回应
        messages.append({"role": "user", "content": self.question_content(msg, question, context)})
        reply = self.generate_reply(system_prompt, messages, msg)
        if reply is None:
            return self._record(msg, question, "", version, LLM_FAILED)

        # 模型偶尔会模仿上下文的格式在回复开头写「@某人」：问答回复同样不带 @，只保留内容。
        # 回复里的表情请求单独拿出来，在文字发出后再发；只发表情、没有文字时同样算一条有效的回复
        text, sticker_ids = self.split_stickers(strip_leading_mentions(reply), catalog)
        if not text and not sticker_ids:
            log.error("[qa] llm_empty_reply group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return self._record(msg, question, "", version, LLM_FAILED)
        text = text[: self._cfg.max_reply_chars]
        # 只发表情的回复在问答记录里用占位符代替空回答（见 STICKER_ONLY_ANSWER）
        recorded = STICKER_ONLY_ANSWER if sticker_ids and not text else text
        if sticker_ids:
            # 表情编号不写进问答记录（answer 只存文字），记在日志里便于排查「为什么发了这张图」
            log.info("[qa] stickers_requested group_id=%s sort_seq=%s sticker_ids=%s",
                     msg.group_id, msg.sort_seq, sticker_ids)
        # 只发表情时没有文字可以带 @：不单独发一句「@某人」
        outgoing = f"@{msg.sender_name} {text}" if text and self._cfg.mention_asker and msg.sender_name else text
        send_status = self.send_reply(msg.group_id, outgoing, sticker_ids)
        if send_status != "sent":
            status = (SKIPPED_QUIET if send_status == "quiet"
                      else SEND_SKIPPED_DESKTOP if send_status == "desktop_unavailable" else SEND_FAILED)
            return self._record(msg, question, recorded, version, status)
        return self._record(msg, question, recorded, version, ANSWERED)

    def system_prompt(self, version: int, rules: str = REPLY_RULES, catalog: list[dict] | None = None) -> str:
        """组装系统提示词：人设、风格档案、回答规则，以及表情包清单（表情包库里有可用的表情时）。

        没有可用的表情时不附带清单：模型不知道表情包这回事，回复里也就不会有表情请求。
        catalog 是调用方已经取好的表情清单（见 sticker_catalog）；没传时这里自己取。
        """
        prompt = render_system_prompt(self._cfg.system_prompt_base, self.active_profile(version), rules)
        if catalog is None:
            catalog = self.sticker_catalog()
        return f"{prompt}\n\n{self._stickers.render_catalog(catalog)}" if catalog else prompt

    def sticker_catalog(self) -> list[dict]:
        """可以交给模型挑选的表情清单；没有接入表情包库、库已关闭或还没有已建立索引的表情时为空。"""
        return self._stickers.catalog() if self._stickers is not None else []

    def split_stickers(self, reply: str, catalog: list[dict] | None = None) -> tuple[str, list[int]]:
        """把模型回复拆成 (要发送的文字, 请求的表情编号)。

        只有模型拿到了表情包清单时才解析表情请求：没有清单时模型不会知道「[表情: 编号]」这个写法，
        这样的行按普通文字原样发送，行为与之前一致。
        catalog 是调用方已经取好的表情清单（见 sticker_catalog）；没传时这里自己取。
        """
        if catalog is None:
            catalog = self.sticker_catalog()
        if catalog:
            return parse_sticker_requests(reply)
        return reply, []

    def generate_reply(self, system_prompt: str, messages: list[dict], msg: NewMessage) -> str | None:
        """调用模型生成回答，失败时返回 None（原因已经记录，调用方只需记为 llm_failed）。

        带图片的请求失败时（主模型不支持图片输入、视觉模型不可用等），去掉图片再试一次：
        附件只是提问的补充，不能因为图片让整个问题得不到回答。
        """
        try:
            return self._llm.chat(system_prompt, messages)
        except Exception as exc:
            content = messages[-1]["content"]
            if not isinstance(content, list):
                log.error("[qa] llm_failed group_id=%s sort_seq=%s error=%s", msg.group_id, msg.sort_seq, exc)
                return None
            log.warning("[qa] vision_failed_fallback group_id=%s sort_seq=%s error=%s",
                        msg.group_id, msg.sort_seq, exc)
            # 多段内容的第一段是文字（问题与文件内容），其余各段是图片的说明与图片：重试时只保留文字那一段
            retry = messages[:-1] + [{"role": "user", "content": content[0]["text"]}]
        try:
            return self._llm.chat(system_prompt, retry)
        except Exception as exc:
            log.error("[qa] llm_failed group_id=%s sort_seq=%s error=%s", msg.group_id, msg.sort_seq, exc)
            return None

    # ---- 提问附带的附件 ----
    def question_content(self, msg: NewMessage, question: str, context: list[NewMessage]) -> str | list[dict]:
        """组装本次提问的内容：纯文本；带图片时是「文字 [+ 图片说明] + 图片」的多段内容，与问题放进同一条 user 消息。"""
        image_url, image_label, file_text = self._prepare_attachments(msg, context)
        text = f"{QUESTION_MARK}{question}"
        if file_text:
            text = f"{text}\n{ATTACHMENT_LABEL}\n{file_text}"
        if image_url is None:
            return text
        parts = [{"type": "text", "text": text}]
        if image_label:
            parts.append({"type": "text", "text": image_label})
        parts.append({"type": "image_url", "image_url": {"url": image_url}})
        return parts

    def _prepare_attachments(self, msg: NewMessage, context: list[NewMessage]) -> tuple[str | None, str, str]:
        """下载并解析提问附带的图片与文件，返回 (图片的 data URL, 图片的说明, 文件文本)。

        图片的说明只在图片是表情包截图时非空（见 STICKER_SCREENSHOT_LABEL）；没有可用附件时为 (None, 空串, 空串)。
        附件处理在后台线程里进行，最多等待 ATTACHMENT_TIMEOUT_SECONDS 秒。超时就不再等：
        这段时间里已经准备好的附件照常带上，其余的放弃，照常只回答文字问题。
        同一时间只处理一条提问的附件：上一条提问的附件线程还没结束时（下载卡住，或已经超时放弃），
        这一条不再启动新的线程，直接只回答文字——否则卡住的下载会越积越多，每个都占着一个线程。
        """
        image_msg, file_msg, sticker_msg = _nearest_attachments(
            msg, context, self._cfg.attachment_lookback_messages, self._cfg.attachment_max_age_minutes)
        # all 模式下直接发来的图片、表情包：它们本身就是这条消息（上下文里找的是之前发的附件），
        # 直接把消息自己当作附件；否则「对方只发了一张图」时会把这张图漏掉
        if msg.msg_type == IMAGE_MSG:
            image_msg = msg
        elif msg.msg_type == STICKER_MSG:
            sticker_msg = msg
        # 提问本身就是「引用某条表情包问一句」时，被引用的表情包就在当前聊天窗口里，即使它已经不在上下文范围里也去截图
        if sticker_msg is None and _is_sticker_reference(msg):
            sticker_msg = msg
        # 识别收到的表情包要操作微信窗口截图（实验性功能），开关关闭时不做；
        # 同时有图片消息时只附带图片：图片能取到原图，比对着屏幕截图清楚
        if not self._cfg.stickers_recognize_received or image_msg is not None:
            sticker_msg = None
        outcome: dict[str, str] = {}

        def handle(kind: str, media: NewMessage, prepare: Callable[[NewMessage], str | None]) -> None:
            """准备一个附件：出错或拿不到内容只放弃这一个附件，不影响另一个附件和文字回答。"""
            try:
                result = prepare(media)
            except Exception as exc:
                # 接入层已经兜住下载本身的异常；这里兜住其余环节（读文件、解析文件）的异常，并留下带业务键的日志
                log.error("[qa] attachment_failed kind=%s group_id=%s sort_seq=%s error=%s: %s",
                          kind, media.group_id, media.sort_seq, type(exc).__name__, exc)
                return
            if result:
                outcome[kind] = result

        def work() -> None:
            if image_msg is not None:
                handle("image", image_msg, self._image_data_url)
            elif sticker_msg is not None:
                handle("sticker", sticker_msg, lambda media: self._sticker_data_url(media, capture_deadline))
            if file_msg is not None:
                handle("file", file_msg, self._file_text)

        if image_msg is None and file_msg is None and sticker_msg is None:
            return None, "", ""
        if self._attachment_worker is not None and self._attachment_worker.is_alive():
            log.info("[qa] attachment_busy group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return None, "", ""
        # 截图线程按这个截止时间自行放弃（见接入层的 capture_sticker）
        capture_deadline = self._clock() + STICKER_CAPTURE_TIMEOUT_SECONDS
        # 守护线程：下载卡住时线程无法强行终止，只能让它在后台自然结束（结果不再采用），也不能拖住进程退出
        worker = threading.Thread(target=work, name="attachment", daemon=True)
        self._attachment_worker = worker
        worker.start()
        worker.join(ATTACHMENT_TIMEOUT_SECONDS)
        if worker.is_alive():
            log.warning("[qa] attachment_timeout group_id=%s sort_seq=%s seconds=%s",
                        msg.group_id, msg.sort_seq, ATTACHMENT_TIMEOUT_SECONDS)
        # 表情包截图与图片消息二选一（有图片时不截图），都是随问题附带的图片
        return (outcome.get("image") or outcome.get("sticker"),
                STICKER_SCREENSHOT_LABEL if outcome.get("sticker") else "", outcome.get("file", ""))

    def _download(self, kind: str, media: NewMessage, download: Callable[[NewMessage], str | None]) -> str | None:
        """下载一个附件并返回本地路径；接入层没有给出路径（如微信还没把它下载到本机）时记录并返回 None。"""
        path = download(media)
        if path is None:
            log.info("[qa] attachment_unavailable kind=%s group_id=%s sort_seq=%s",
                     kind, media.group_id, media.sort_seq)
        return path

    def _image_data_url(self, media: NewMessage) -> str | None:
        """把图片消息下载下来、压缩后转成可随请求发送的 data URL。

        下载不到、格式模型无法识别、文件超过大小上限时返回 None。图片先按 utils/images.py 压缩：
        微信里的截图、照片动辄几千像素，原样发送既慢又占上下文，还可能超过网关的图片上限。
        """
        path = self._download("image", media, self._adapter.download_image)
        if path is None:
            return None
        return self._image_file_data_url("image", media, path)

    def _sticker_data_url(self, media: NewMessage, deadline: float) -> str | None:
        """把提问之前那条表情包消息的截图压缩后转成 data URL；截不到时返回 None。

        表情包的内容加密存放、取不出文件，只能对屏幕上显示的那条消息截图（见接入层的 capture_sticker），
        截到的是聊天窗口里当前可见的最靠下一条表情消息（不一定是群里最新的那一条）。
        deadline 是截图的截止时间，超过后接入层放弃截图。
        """
        path = self._adapter.capture_sticker(media.group_id, deadline)
        if path is None:
            # 截不到的原因（表情不在可视区、窗口打不开等）接入层已经记录；这里记一条，
            # 日志里能看出这次提问因此没有带上表情包
            log.info("[qa] attachment_unavailable kind=sticker group_id=%s sort_seq=%s",
                     media.group_id, media.sort_seq)
            return None
        return self._image_file_data_url("sticker", media, path)

    def _image_file_data_url(self, kind: str, media: NewMessage, path: str) -> str | None:
        """把一个本地图片文件压缩后转成 data URL；格式模型无法识别、文件超过大小上限时返回 None。"""
        # 库解密不出图片时会把原始数据存成 .wxgf 等文件，模型看不了，这样的图片不发送（认可的格式见 utils/images.py）。
        # 认可的图片在发送前统一压缩并转成 JPEG，所以 data URL 的 MIME 类型固定是 image/jpeg
        if Path(path).suffix.lower() not in IMAGE_SUFFIXES:
            log.info("[qa] attachment_unsupported_format kind=%s group_id=%s sort_seq=%s path=%s",
                     kind, media.group_id, media.sort_seq, path)
            return None
        data = encode_image(path)
        if data is None:
            log.info("[qa] attachment_image_too_large group_id=%s sort_seq=%s path=%s",
                    media.group_id, media.sort_seq, path)
            return None
        return jpeg_data_url(data)

    def _file_text(self, media: NewMessage) -> str | None:
        """把文件消息下载下来并提取开头的文本；下载不到、类型不支持或提取不出内容时返回 None。"""
        path = self._download("file", media, self._adapter.download_file)
        if path is None:
            return None
        text = extract_text(path, self._cfg.attachment_max_chars).strip()
        if not text:
            # 模型拿不到文件内容时，日志里要能分清是哪一种原因：文件类型不支持（如程序、压缩包），
            # 还是支持的类型但没有提取出文字（如扫描版 PDF、空文件）
            reason = ("attachment_empty" if Path(path).suffix.lower() in SUPPORTED_SUFFIXES
                      else "attachment_unsupported_format")
            log.info("[qa] %s kind=file group_id=%s sort_seq=%s path=%s",
                     reason, media.group_id, media.sort_seq, path)
            return None
        return text

    # ---- 关键词（llm 类型规则）----
    def generate_keyword_reply(self, msg: NewMessage, rule: KeywordRule, now: float) -> str | None:
        """按规则要求生成一条回复；失败时返回 None，调用方不标记为已回复。"""
        version = self._db.active_style_version()
        prompt = (f"群里出现了一条消息：{msg.text}\n"
                  f"要求：{rule.reply_instruction}\n"
                  "只输出要发送到群里的回复内容。")
        try:
            reply = self._llm.chat(
                render_system_prompt(self._cfg.system_prompt_base, self.active_profile(version)),
                [{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            log.error("[qa] keyword_llm_failed group_id=%s rule_id=%s error=%s", msg.group_id, rule.id, exc)
            return None
        return strip_leading_mentions(reply)[: self._cfg.max_reply_chars] or None

    # ---- 统一的发送过程（问答、关键词回复、新成员欢迎共用）----
    def send_reply(self, group_id: str, text: str, sticker_ids: list[int] = (),
                   wait_seconds: int | None = None) -> str:
        """发送一条逻辑回复：等待随机间隔、复查免打扰、分段连续发送文字、再发送附带的表情包；整条回复只计入一次限流。

        wait_seconds 是发送前要等待的秒数，缺省用限流器的随机发送间隔；对话窗口内的回复与问答共用限流器，
        但节奏仍取 chatter.reply_gap_seconds，由调用方指定（不指定的话 20–60 秒的等待会把跟进回复拖出对话窗口）。
        发送之前先确认附件线程（表情包截图）已经结束，最多再等 ATTACHMENT_JOIN_SECONDS 秒：截图线程操作微信窗口时，
        发送回复会与它争用同一个窗口。
        返回 sent / quiet / send_failed，调用方据此决定如何记录结果：quiet 不是发送故障，
        而是等到发送时已进入免打扰时段，这一条并没有发出去。
        第一段文字（只发表情时是第一张发出去的表情）发送成功就计入一次限流，之后的分段与表情不再重复记录。
        文字没发出去时不接着发表情。表情发不出去（编号不存在、文件缺失、发送失败）只记录日志，
        不影响已经发出的文字，也不改变这条回复的结果；但回复里只有表情、而表情一张都没发出去时，
        群里什么也没有出现，返回 send_failed——调用方据此记为发送失败，而不是记为已回答。
        """
        self._sleep(self._limiter.wait_seconds() if wait_seconds is None else wait_seconds)
        now = self._clock()
        if self._limiter.in_quiet_hours(now):
            log.info("[qa] skipped_quiet_before_send group_id=%s", group_id)
            return "quiet"
        # 熄屏/锁屏时微信窗口收不到粘贴、点击会落到锁屏界面、截图也会失败：等桌面恢复后再发，
        # 最多等 max_question_age_minutes 分钟（超过这个时长的回复已经失去意义）。恢复后重新按当前时间判断免打扰
        if self._desktop_ready is not None and not self._desktop_ready():
            waited = self._wait_for_desktop(group_id)
            if waited is None:
                log.warning("[qa] send_skipped_desktop_unavailable group_id=%s max_wait_seconds=%s",
                            group_id, max(0, self._cfg.max_question_age_minutes * 60))
                return "desktop_unavailable"
            log.info("[qa] desktop_restored group_id=%s waited_seconds=%.1f", group_id, waited)
            if self._limiter.in_quiet_hours(self._clock()):
                log.info("[qa] skipped_quiet_before_send group_id=%s", group_id)
                return "quiet"
            # 发送时刻按桌面恢复、真正开始发送时算：限流记录用这个时间，不用等待之前的时间
            now = self._clock()
        # 附件线程还没结束（截图卡住，附件等待已经超时）时，发送前最多再等 ATTACHMENT_JOIN_SECONDS 秒：
        # 它还在操作微信窗口，这时发送回复会与它争用窗口。等不完也照常发送，但留下日志
        worker = self._attachment_worker
        if worker is not None and worker.is_alive():
            worker.join(ATTACHMENT_JOIN_SECONDS)
            if worker.is_alive():
                log.info("[qa] attachment_worker_still_running group_id=%s waited_seconds=%s",
                         group_id, ATTACHMENT_JOIN_SECONDS)
        counted = False
        for segment in split_text(text, SEGMENT_CHARS):
            if not self._send_segment(group_id, segment):
                return "send_failed"
            if not counted:
                # 第一段已经发到群里，这条回复就占了一次发送额度：后面的分段即使发送失败，
                # 也不能当作「没发过」而不计数，否则紧接着的下一条回复会突破每分钟上限
                self._limiter.record(group_id, now)
                counted = True
        # 上限按「实际发出去的张数」计算：发不出去的请求（编号不存在、文件缺失）不占名额，
        # 否则模型多写了一个无效编号，后面本来能发的表情就发不出去
        sent_stickers = 0
        skipped_for_quiet = False
        for sticker_id in sticker_ids:
            if sent_stickers >= self._cfg.stickers_max_per_reply:
                break
            # 发文字与发上一张表情都要操作微信窗口、需要时间：每张表情发出之前按当前时刻重新检查免打扰时段，
            # 进入免打扰后剩下的表情不再发
            if self._limiter.in_quiet_hours(self._clock()):
                log.info("[qa] skipped_quiet_before_sticker group_id=%s sticker_id=%s sent_stickers=%s",
                         group_id, sticker_id, sent_stickers)
                skipped_for_quiet = True
                break
            if self._send_sticker(group_id, sticker_id):
                sent_stickers += 1
                if not counted:
                    # 只发表情、没有文字的回复同样占一次发送额度
                    self._limiter.record(group_id, now)
                    counted = True
        if counted:
            return "sent"
        # 文字与表情都没有发出去：群里什么也没出现。因免打扰而一张表情都没发时按「免打扰跳过」处理（不是发送故障）；
        # 其余情况（回复只有表情而表情全部失败，或传入的文字只有空白）按发送失败处理
        return "quiet" if skipped_for_quiet else "send_failed"

    def _wait_for_desktop(self, group_id: str) -> float | None:
        """熄屏/锁屏时等待桌面恢复可用，返回实际等待的秒数；等满 max_question_age_minutes 仍未恢复返回 None。

        等待期间主循环停在这里：桌面不可用时本来也发不出消息，监听线程照常把群里的新消息排进队列。
        轮询间隔取 DESKTOP_CHECK_INTERVAL_SECONDS；时钟与 sleep 都来自构造参数，测试里可以推进假时钟。
        """
        started = self._clock()
        max_wait = max(0, self._cfg.max_question_age_minutes * 60)
        deadline = started + max_wait
        log.info("[qa] desktop_unavailable_waiting group_id=%s max_wait_seconds=%s", group_id, max_wait)
        while not self._desktop_ready():
            if self._clock() >= deadline:
                return None
            self._sleep(DESKTOP_CHECK_INTERVAL_SECONDS)
        return self._clock() - started

    def _send_segment(self, group_id: str, segment: str) -> bool:
        """发送一段文字，返回是否成功；失败的原因已经记录在日志里。"""
        try:
            result = self._adapter.send_text(group_id, segment)
        except Exception as exc:
            # 发送本身抛出异常（如接入层操作微信窗口失败）也要留下 qa_log 记录：
            # 主循环据此按 send_failed 推进游标，同一条消息不会被反复重发
            log.exception("[qa] send_failed group_id=%s error=%s: %s", group_id, type(exc).__name__, exc)
            return False
        if not result.ok:
            log.error("[qa] send_failed group_id=%s error=%s", group_id, result.error)
            return False
        return True

    def _send_sticker(self, group_id: str, sticker_id: int) -> bool:
        """发送一个表情包，返回是否发出；编号不存在、图片文件缺失或发送失败都只记录日志。"""
        path = self._stickers.path_of(sticker_id) if self._stickers is not None else None
        if path is None:
            log.warning("[qa] sticker_missing group_id=%s sticker_id=%s", group_id, sticker_id)
            return False
        try:
            result = self._adapter.send_image(group_id, path)
        except Exception as exc:
            log.exception("[qa] sticker_send_failed group_id=%s sticker_id=%s path=%s error=%s: %s",
                          group_id, sticker_id, path, type(exc).__name__, exc)
            return False
        if not result.ok:
            log.error("[qa] sticker_send_failed group_id=%s sticker_id=%s path=%s error=%s",
                      group_id, sticker_id, path, result.error)
            return False
        log.info("[qa] sticker_sent group_id=%s sticker_id=%s", group_id, sticker_id)
        return True

    def check_rate_limit(self, group_id: str, now: float) -> tuple[bool, str]:
        """供关键词流程复用的限流检查（免打扰 + 每分钟/每小时上限）。"""
        return self._limiter.check(group_id, now)

    def active_profile(self, version: int) -> StyleProfile:
        """指定版本的风格档案。版本不存在或档案内容损坏时返回默认风格，不让整条流程因此失败。"""
        saved = self._db.get_style(version)
        if saved is None:
            return StyleProfile()
        try:
            return StyleProfile.from_json(saved[0])
        except ValueError as exc:
            log.error("[qa] style_profile_invalid style_version=%s error=%s", version, exc)
            return StyleProfile()

    # ---- 内部 ----
    def _record(self, msg: NewMessage, question: str, answer: str, version: int, status: str) -> str:
        self._db.add_qa(msg.group_id, msg.sender_name, question, answer, version, status, self._clock())
        log.info("[qa] group_id=%s sort_seq=%s status=%s style_version=%s",
                 msg.group_id, msg.sort_seq, status, version)
        return status
