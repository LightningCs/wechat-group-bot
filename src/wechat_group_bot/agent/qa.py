"""问答流程、关键词回复生成，以及统一的发送流程。"""
from __future__ import annotations

import base64
import logging
import threading
import time
from pathlib import Path
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import StyleProfile, build_context_messages, render_system_prompt
from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.core.trigger import is_stale
from wechat_group_bot.models import FILE_MSG, IMAGE_MSG, NewMessage
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.documents import SUPPORTED_SUFFIXES, extract_text
from wechat_group_bot.utils.images import encode_image
from wechat_group_bot.utils.text import split_text, strip_leading_mentions

log = logging.getLogger("wechat_group_bot.qa")

ANSWERED = "answered"
SKIPPED_RATE_LIMIT = "skipped_rate_limit"
SKIPPED_QUIET = "skipped_quiet"
SKIPPED_STALE = "skipped_stale"
LLM_FAILED = "llm_failed"
SEND_FAILED = "send_failed"

SEGMENT_CHARS = 500
# 提示词里标出「本次要回答的那一条」的标记：系统提示词的回答规则要求模型只回应带这个标记的消息。
# 对话窗口内的回复（见 agent/chatter.py）沿用同一个标记，才能适用同一套回答规则
QUESTION_MARK = "【本次提问】"


# 附件处理（下载、解析）的最长等待时间。主循环是单线程的：附件处理得再久，也不能让轮询一直停在这里
ATTACHMENT_TIMEOUT_SECONDS = 60
ATTACHMENT_LABEL = "附件内容（节选）："
# 模型网关能识别的图片格式。库解密不出这些格式时会把原始数据存成 .wxgf 等文件，模型看不了，这样的图片不发送。
# 认可的图片在发送前统一压缩并转成 JPEG（见 utils/images.py），所以 data URL 的 MIME 类型固定是 image/jpeg
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".gif"})


def _nearest_attachments(question: NewMessage, context: list[NewMessage], lookback: int,
                         max_age_minutes: int) -> tuple[NewMessage | None, NewMessage | None]:
    """提问之前的最近 lookback 条消息里，距提问不超过 max_age 分钟的图片与文件，各取离提问最近的一个。

    新旧按消息的发送时间计算，而不是按当前时间：停机后补答时，附件算不算「刚发的」只取决于它与提问的先后。
    """
    # lookback 为 0 表示不附带附件。不能直接写 context[-lookback:]：切片 [-0:] 会取到全部
    window = context[-lookback:] if lookback > 0 else []
    fresh = [m for m in window if question.msg_time - m.msg_time <= max_age_minutes * 60]
    return (next((m for m in reversed(fresh) if m.msg_type == IMAGE_MSG), None),
            next((m for m in reversed(fresh) if m.msg_type == FILE_MSG), None))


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
        # 最近一次附件处理线程。主循环是单线程的，只在处理提问时读写，用来保证同一时间只有一个附件线程在运行
        self._attachment_worker: threading.Thread | None = None

    # ---- 问答 ----
    def answer(self, msg: NewMessage, question: str, context: list[NewMessage], now: float) -> str:
        """处理一条提问，返回写入 qa_log 的状态。

        提问之前紧挨着的图片与文件会随问题一并交给模型；附件拿不到时照常只回答文字，
        带图片的请求失败时也退回只带文字的请求重试一次。
        """
        if is_stale(msg, now, self._cfg.max_question_age_minutes):
            return self._record(msg, question, "", 0, SKIPPED_STALE)
        allowed, reason = self._limiter.check(msg.group_id, now)
        if not allowed:
            status = SKIPPED_QUIET if reason == "quiet" else SKIPPED_RATE_LIMIT
            return self._record(msg, question, "", 0, status)

        version = self._db.active_style_version()
        system_prompt = render_system_prompt(self._cfg.system_prompt_base, self.active_profile(version))
        messages = build_context_messages(context, self._cfg.anonymize_context)
        # 明确标出本次要回答的提问，避免模型把上下文里其他人的发言也当作问题逐条回应
        messages.append({"role": "user", "content": self._question_content(msg, question, context)})
        reply = self._generate_reply(system_prompt, messages, msg)
        if reply is None:
            return self._record(msg, question, "", version, LLM_FAILED)
        if not reply:
            log.error("[qa] llm_empty_reply group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return self._record(msg, question, "", version, LLM_FAILED)

        # 模型偶尔会模仿上下文的格式在回复开头写「@某人」：问答回复同样不带 @，只保留内容
        reply = strip_leading_mentions(reply)[: self._cfg.max_reply_chars]
        text = f"@{msg.sender_name} {reply}" if self._cfg.mention_asker and msg.sender_name else reply
        send_status = self.send_reply(msg.group_id, text)
        if send_status != "sent":
            status = SKIPPED_QUIET if send_status == "quiet" else SEND_FAILED
            return self._record(msg, question, reply, version, status)
        return self._record(msg, question, reply, version, ANSWERED)

    def _generate_reply(self, system_prompt: str, messages: list[dict], msg: NewMessage) -> str | None:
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
            # 多段内容的第一段是文字（问题与文件内容），其余各段是图片：重试时只保留文字那一段
            retry = messages[:-1] + [{"role": "user", "content": content[0]["text"]}]
        try:
            return self._llm.chat(system_prompt, retry)
        except Exception as exc:
            log.error("[qa] llm_failed group_id=%s sort_seq=%s error=%s", msg.group_id, msg.sort_seq, exc)
            return None

    # ---- 提问附带的附件 ----
    def _question_content(self, msg: NewMessage, question: str, context: list[NewMessage]) -> str | list[dict]:
        """组装本次提问的内容：纯文本；带图片时是「文字 + 图片」的多段内容，与问题放进同一条 user 消息。"""
        image_url, file_text = self._prepare_attachments(msg, context)
        text = f"{QUESTION_MARK}{question}"
        if file_text:
            text = f"{text}\n{ATTACHMENT_LABEL}\n{file_text}"
        if image_url is None:
            return text
        return [{"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": image_url}}]

    def _prepare_attachments(self, msg: NewMessage, context: list[NewMessage]) -> tuple[str | None, str]:
        """下载并解析提问附带的图片与文件，返回 (图片的 data URL, 文件文本)；没有可用附件时为 (None, 空串)。

        附件处理在后台线程里进行，最多等待 ATTACHMENT_TIMEOUT_SECONDS 秒。超时就不再等：
        这段时间里已经准备好的附件照常带上，其余的放弃，照常只回答文字问题。
        同一时间只处理一条提问的附件：上一条提问的附件线程还没结束时（下载卡住，或已经超时放弃），
        这一条不再启动新的线程，直接只回答文字——否则卡住的下载会越积越多，每个都占着一个线程。
        """
        image_msg, file_msg = _nearest_attachments(
            msg, context, self._cfg.attachment_lookback_messages, self._cfg.attachment_max_age_minutes)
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
            if file_msg is not None:
                handle("file", file_msg, self._file_text)

        if image_msg is None and file_msg is None:
            return None, ""
        if self._attachment_worker is not None and self._attachment_worker.is_alive():
            log.info("[qa] attachment_busy group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return None, ""
        # 守护线程：下载卡住时线程无法强行终止，只能让它在后台自然结束（结果不再采用），也不能拖住进程退出
        worker = threading.Thread(target=work, name="attachment", daemon=True)
        self._attachment_worker = worker
        worker.start()
        worker.join(ATTACHMENT_TIMEOUT_SECONDS)
        if worker.is_alive():
            log.warning("[qa] attachment_timeout group_id=%s sort_seq=%s seconds=%s",
                        msg.group_id, msg.sort_seq, ATTACHMENT_TIMEOUT_SECONDS)
        return outcome.get("image"), outcome.get("file", "")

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
        if Path(path).suffix.lower() not in _IMAGE_SUFFIXES:
            log.info("[qa] attachment_unsupported_format kind=image group_id=%s sort_seq=%s path=%s",
                     media.group_id, media.sort_seq, path)
            return None
        data = encode_image(path)
        if data is None:
            log.info("[qa] attachment_image_too_large group_id=%s sort_seq=%s path=%s",
                     media.group_id, media.sort_seq, path)
            return None
        return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"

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
    def send_reply(self, group_id: str, text: str) -> str:
        """发送一条逻辑回复：等待随机间隔、复查免打扰、分段连续发送、计入限流。

        返回 sent / quiet / send_failed，调用方据此决定如何记录结果：quiet 不是发送故障，
        而是等到发送时已进入免打扰时段，这一条并没有发出去。
        第一段发送成功就计入一次限流，后续分段不再重复记录。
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
