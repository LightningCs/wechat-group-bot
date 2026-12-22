"""基于 wechatauto-replica 的真实接入层（仅适用于 Windows 版微信）。

读消息只走只读数据库接口，不调用会操作微信窗口的读取方法；发消息由库操作微信窗口完成。
库返回的群消息 content 形如「发送者wxid:\n正文」，这里把发送者与正文拆开。
"""
from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from PIL import Image, ImageChops, ImageStat

from wechat_group_bot.config import DEFAULT_MEDIA_DIR
from wechat_group_bot.models import (FILE_MSG, IMAGE_MSG, STICKER_MSG, SYSTEM_MSG, TEXT_MSG, GroupInfo, NewMessage,
                                     SendResult)
from wechat_group_bot.utils.images import (IMAGE_SUFFIXES, STICKER_SCREENSHOT_PREFIX, STICKER_SCREENSHOT_SUFFIX)

log = logging.getLogger("wechat_group_bot.adapter")

# 库把文件、链接、卡片、小程序等应用消息统一标成这个类型，单看类型分不出哪一个是文件
APP_MSG_TYPE = "文件/链接/卡片"
# appmsg 的 type 为 6 表示文件消息；库的下载接口也是按这个判据找文件的
FILE_APPMSG_TYPE = "6"
# appmsg 的 type 为 57 表示引用回复：<title> 是回复的正文，<refermsg><type> 是被引用消息的原始类型
QUOTE_APPMSG_TYPE = "57"
# 带 DOCTYPE / ENTITY 的 XML 不解析：正文来自群成员，实体展开可能耗尽内存
_DOCTYPE_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)

# 批次上限切在一组重复 sort_seq 中间时，重新取整组所用的大上限
TIE_OVERFETCH = 5000
# 微信消息列表里表情包消息行的名称；库的 EmojiMessage.capture 也是按它查找消息行的
_STICKER_ROW_NAME = "动画表情"
_STICKER_ROW_CLASS = "mmui::ChatBubbleItemView"
# 截图表情包时，打开会话后等消息列表渲染稳定的秒数（与库的 EmojiMessage.capture 相同）
_STICKER_SETTLE_SECONDS = 0.6

# ---- 表情截图的裁剪与检查（见 _crop_sticker_bubble、_is_black_image）----
# 「空白像素」的判据与库的 EmojiMessage._crop_bubble_from_row 相同：很亮、且几乎不带颜色的像素是聊天气泡周围的空白
_BLANK_BRIGHTNESS = 235
_BLANK_COLOR_SPREAD = 22
# 一列里非空白像素的比例低于它就不算「有内容」：零星的几个像素是昵称文字的笔画、滚动条之类的噪点
_CONTENT_FRACTION = 0.05
# 相邻的两片内容相隔不超过这么多像素时算同一片（文字的笔画之间、表情内部的细缝都比它窄）
_CONTENT_GAP = 6
# 窄于这么多像素的一片内容是滚动条、分隔线之类的噪点，不是表情
_MIN_BUBBLE_WIDTH = 10
# 整行截图里非空白像素的占比超过它，说明背景本身就不是空白（深色模式，或锁屏时截到的黑屏），无从区分头像与表情
_MAX_ROW_CONTENT_FRACTION = 0.9
# 表情上方细窄的文字行（群聊里显示的发送者昵称、时间分隔）的高度上限；表情本身比它高得多
_CAPTION_MAX_HEIGHT = 40
# 截出来的表情四周保留的空白（像素），与库的裁剪相同
_BUBBLE_PADDING = 4
# 截出来的表情任一边小于这么多像素就认为不是表情（与库的 EmojiMessage.capture 的判断相同）
_STICKER_MIN_SIDE = 50


def _content_mask(image: Image.Image) -> Image.Image:
    """标记 RGB 截图里「非空白」像素的掩码（255 = 非空白，0 = 空白）；空白像素的判据见 _BLANK_BRIGHTNESS。"""
    red, green, blue = image.split()
    brightest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    darkest = ImageChops.darker(ImageChops.darker(red, green), blue)
    bright = brightest.point(lambda value: 255 if value > _BLANK_BRIGHTNESS else 0)
    pale = ImageChops.subtract(brightest, darkest).point(lambda value: 255 if value < _BLANK_COLOR_SPREAD else 0)
    return ImageChops.invert(ImageChops.multiply(bright, pale))


def _content_spans(flags: list[bool], max_gap: int) -> list[tuple[int, int]]:
    """把一串按位置排列的标记（每一列或每一行是否「有内容」）合并成连续的区间，返回 [(起点, 终点)]（都含端点）。

    两段内容之间相隔不超过 max_gap 个位置时并成一段：文字的笔画之间、头像内部的细缝都不该把它们拆开。
    """
    spans: list[tuple[int, int]] = []
    for position, flag in enumerate(flags):
        if not flag:
            continue
        if spans and position - spans[-1][1] <= max_gap:
            spans[-1] = (spans[-1][0], position)
        else:
            spans.append((position, position))
    return spans


def _has_content(along: Image.Image, fraction: float) -> list[bool]:
    """把单行（或单列）的掩码换算成「这个位置有没有内容」：非空白像素的占比超过 fraction 才算有（0 表示有一个像素就算）。"""
    return [value > fraction * 255 for value in along.tobytes()]


def _is_black_image(image: Image.Image) -> bool:
    """整张图是否没有一点亮于深黑的像素（锁屏时截到的就是这样的画面）。"""
    return image.convert("L").getextrema()[1] < 24


def _is_caption_band(rgb: Image.Image, mask: Image.Image, bubble: tuple[int, int], band: tuple[int, int]) -> bool:
    """表情上方的一段内容是不是细窄的灰色文字行（发送者昵称、时间分隔），而不是表情的一部分。

    只凭高度分不清昵称与文字类表情的第一行，所以再看颜色：昵称和时间分隔是界面用的灰色小字（不深也不鲜艳），
    而表情里的文字通常是深色的，图案是彩色的。
    """
    if band[1] - band[0] + 1 > _CAPTION_MAX_HEIGHT:
        return False
    box = (bubble[0], band[0], bubble[1] + 1, band[1] + 1)
    red, green, blue = ImageStat.Stat(rgb.crop(box), mask=mask.crop(box)).mean
    return 90 <= (red + green + blue) / 3 <= 215 and max(red, green, blue) - min(red, green, blue) < 45


def _crop_sticker_bubble(row: Image.Image) -> Image.Image | None:
    """从消息行的整行截图里裁出表情本身（去掉发送者的头像与昵称）；定位不到表情时返回 None。

    UIA 给出的是整行的矩形，里面还有发送者的头像与昵称：它们与提问无关，也不该交给模型。
    做法与库的 EmojiMessage.capture 相同——把很亮且几乎不带颜色的像素当作空白，按列找出成片的非空白区域，
    最左侧的一片是头像，头像右边的一片才是对方发来的表情。库里的裁剪是私有方法（挂在真实的消息对象上），
    这里不依赖它，按同样的判据实现，并多做一步：去掉表情上方细窄的灰色文字行（群聊里的发送者昵称）。
    只适用于浅色背景：背景本身就不是空白时（深色模式、锁屏截到的黑屏），整行都会被当成内容，
    无从区分头像与表情；裁出来的内容整块全黑时也不是正常的表情画面。这两种情况都返回 None，由调用方放弃这次截图。
    """
    width, height = row.size
    rgb = row.convert("RGB")
    mask = _content_mask(rgb)
    if mask.histogram()[255] > width * height * _MAX_ROW_CONTENT_FRACTION:
        return None
    # 按列统计整列上下非空白像素的占比（占比太低的列是昵称文字的笔画，不算）：头像占的几列与表情占的几列
    # 之间隔着空白，所以是分开的两片
    columns = [span for span in _content_spans(
        _has_content(mask.resize((width, 1), Image.Resampling.BOX), _CONTENT_FRACTION), _CONTENT_GAP)
               if span[1] - span[0] >= _MIN_BUBBLE_WIDTH]
    if not columns:
        return None
    # 对方发来的表情在左侧头像的右边：最左边的一片内容从行的很靠左处开始，那是头像，表情是它右边的那一片；
    # 没有头像时（第一片内容不在行的最左侧，或整行只有一片内容）第一片就是表情
    bubble = columns[1] if len(columns) > 1 and columns[0][0] < width * 0.15 else columns[0]
    # 只看表情所占的那几列，按行统计：表情上方细窄的灰色文字行是昵称或时间分隔，去掉（最多两行），其余的内容是表情
    strip = mask.crop((bubble[0], 0, bubble[1] + 1, height))
    # 行的判据放得很宽（有一个非空白像素就算）：文字类表情的一行字只占几行高，不能漏掉
    bands = _content_spans(_has_content(strip.resize((1, height), Image.Resampling.BOX), 0), _CONTENT_GAP)
    for _ in range(2):
        if len(bands) > 1 and _is_caption_band(rgb, mask, bubble, bands[0]):
            bands.pop(0)
    if not bands:
        return None
    content = rgb.crop((bubble[0], bands[0][0], bubble[1] + 1, bands[-1][1] + 1))
    # 整块内容全黑：不是正常的表情画面（锁屏、窗口被遮挡时截到的），交给人看也没有意义
    if _is_black_image(content):
        return None
    left, top = max(0, bubble[0] - _BUBBLE_PADDING), max(0, bands[0][0] - _BUBBLE_PADDING)
    right, bottom = min(width, bubble[1] + _BUBBLE_PADDING + 1), min(height, bands[-1][1] + _BUBBLE_PADDING + 1)
    return rgb.crop((left, top, right, bottom))


def _load_quick_send() -> Callable[[str, str], object]:
    from wechatauto.guia import quick_send  # 延迟导入：单元测试不依赖真实库

    return quick_send


def _load_gui_factory() -> Callable[[int], object]:
    """返回按主窗口句柄构造发送器的函数；指定账号发送时用它绑定到该账号的窗口。"""
    from wechatauto.guia import WeChatGUI  # 延迟导入：单元测试不依赖真实库

    return lambda hwnd: WeChatGUI(hwnd=hwnd)


def _load_media_downloader() -> type:
    """返回库的媒体下载器类型。"""
    from wechatauto import MediaDownloader  # 延迟导入：单元测试不依赖真实库

    return MediaDownloader


def list_detected_accounts() -> list[dict]:
    """列出本机数据目录下的全部微信账号（目录名、wxid、最近活动时间）。

    多个微信同时登录时，库会按「最近有活动的目录」自动选账号，可能选到不是智能体的那个；
    这里把候选列出来，供 check 命令展示、供用户在配置里显式指定。
    """
    from wechatauto import list_accounts  # 延迟导入：单元测试不依赖真实库

    return list_accounts()


class DuplicateGroupNameError(Exception):
    """目标群与另一个群同名：库按名称打开会话，无法保证发到的是目标群。"""


def _parse_appmsg(text: str) -> tuple[str, ET.Element] | None:
    """解析应用消息（appmsg）XML，返回 (appmsg 的 type, appmsg 元素)；不是 appmsg 或无法解析时返回 None。"""
    if "<appmsg" not in text or _DOCTYPE_RE.search(text):
        return None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    # appmsg 是应用消息的最外层元素（个别情况下外面还包一层 msg）；与库的下载接口一样只认这一层
    appmsg = root if root.tag == "appmsg" else root.find("appmsg")
    kind = appmsg.find("type") if appmsg is not None else None
    if kind is None:
        return None
    return (kind.text or "").strip(), appmsg


def _appmsg_title(appmsg: ET.Element) -> str:
    """appmsg 的 <title> 文本（没有 title 时为空串）；实体已由 XML 解析还原。"""
    title = appmsg.find("title")
    return (title.text or "").strip() if title is not None else ""


def _quoted_type(appmsg: ET.Element) -> str:
    """引用回复所引用那条消息的原始类型码（<refermsg><type>），取不到时为空串。"""
    refer = appmsg.find("refermsg")
    qtype = refer.find("type") if refer is not None else None
    return (qtype.text or "").strip() if qtype is not None else ""


def _classify(row_type: str, text: str) -> tuple[str, str, str]:
    """把库给出的消息类型归一成几类，返回 (类别, 正文, 引用的消息类型码)。

    图片与文件不再是系统消息：提问时要在上下文里找到它们，把附件交给模型。
    图片正文只是库生成的占位符，没有含义，置空；文件的正文只保留文件名。
    表情包的内容加密存放，正文（旧版是一段 XML，新版常为空）没有可读内容，同样置空。
    引用回复（appmsg type=57）在库里与链接、卡片同属「文件/链接/卡片」：它是一句话，按文本处理，
    正文取 <title>；同时记下被引用消息的类型码，引用的是表情包时提问要据此去截图那条表情包。
    """
    if row_type == TEXT_MSG:
        return TEXT_MSG, text, ""
    if row_type == IMAGE_MSG:
        return IMAGE_MSG, "", ""
    if row_type == STICKER_MSG:
        return STICKER_MSG, "", ""
    if row_type == FILE_MSG:
        parsed = _parse_appmsg(text)
        title = _appmsg_title(parsed[1]) if parsed is not None and parsed[0] == FILE_APPMSG_TYPE else ""
        return FILE_MSG, title, ""
    if row_type == APP_MSG_TYPE:
        parsed = _parse_appmsg(text)
        if parsed is not None:
            kind, appmsg = parsed
            if kind == FILE_APPMSG_TYPE:
                return FILE_MSG, _appmsg_title(appmsg), ""
            if kind == QUOTE_APPMSG_TYPE:
                return TEXT_MSG, _appmsg_title(appmsg), _quoted_type(appmsg)
    return SYSTEM_MSG, text, ""


def _extract_account_wxid(pid: int) -> str:
    """返回某个微信进程所登录账号的 wxid；取不到时返回空串并记录日志。"""
    from wechatauto.db import extract_master_key_from_cfg  # 延迟导入：单元测试不依赖真实库

    try:
        info = extract_master_key_from_cfg(pid)
    except Exception as exc:
        log.warning("[adapter] account_probe_failed pid=%s error=%s: %s", pid, type(exc).__name__, exc)
        return ""
    return str(info[2]) if info else ""


def _is_sticker_row(class_name: str, name: str) -> bool:
    """UIA 消息列表里的一行是不是表情包消息：名称为「动画表情」（与库的 EmojiMessage.capture 的判据一致）。"""
    return name == _STICKER_ROW_NAME or (class_name == _STICKER_ROW_CLASS and f"[{_STICKER_ROW_NAME}" in name)


class WechatautoReplicaAdapter:
    def __init__(self, account: str | None = None, media_dir: str = DEFAULT_MEDIA_DIR,
                 recognize_received: bool = False):
        self._account = account
        # 下载的图片、文件存放在这里（来自配置 storage.media_dir）
        self._media_dir = media_dir
        # 识别群成员发来的表情包（来自配置 stickers.recognize_received）：要操作微信窗口截图，实验性功能，默认关闭
        self._recognize_received = recognize_received
        self._db = None
        self._self_id = ""
        self._names: dict[str, str] = {}
        self._quick_send: Callable[[str, str], object] | None = None
        # 构造 WeChatGUI 的函数（测试时替换成替身）：参数是主窗口句柄，None 表示由库自己选择窗口
        self._gui_factory: Callable[[int | None], object] | None = None

    # ---- WeChatAdapter 接口 ----
    def list_groups(self) -> list[GroupInfo]:
        with self._connection() as db:
            groups = db.get_groups()
        return [GroupInfo(str(g["username"]), str(g.get("name") or g["username"])) for g in groups]

    def messages_after(self, group_id: str, after_sort_seq: int, limit: int) -> list[NewMessage]:
        with self._connection() as db:
            # 多取的一行只用来探测批次边界，不返回给调用方
            rows = sorted(db.get_new_messages(group_id, since_seq=after_sort_seq, limit=limit + 1),
                          key=lambda r: int(r["sort_seq"]))
            if len(rows) > limit and int(rows[limit]["sort_seq"]) == int(rows[limit - 1]["sort_seq"]):
                # 库里的 sort_seq 可能重复，而游标按「sort_seq > 上次值」取新消息：
                # 若上限恰好切在一组重复值中间，剩下的同号消息之后永远取不到。
                # 所以把整组重复值一次取回，排在后面的行留给下一次调用。
                boundary = int(rows[limit - 1]["sort_seq"])
                rows = [r for r in db.get_new_messages(group_id, since_seq=after_sort_seq,
                                                        limit=TIE_OVERFETCH)
                        if int(r["sort_seq"]) <= boundary]
                rows.sort(key=lambda r: int(r["sort_seq"]))
                if len(rows) == TIE_OVERFETCH:
                    # 一组重复值就超过了单次取回的上限，说明仍在中间被切开；正常群聊不会出现，留日志便于排查
                    log.warning("[adapter] tie_group_overfetch_exceeded group_id=%s sort_seq=%s",
                                group_id, boundary)
            else:
                rows = rows[:limit]
        return [self._to_message(group_id, row) for row in rows]

    def recent_messages(self, group_id: str, limit: int) -> list[NewMessage]:
        with self._connection() as db:
            rows = db.get_messages(group_id, limit=limit)
        return [self._to_message(group_id, row) for row in reversed(rows)]

    def send_text(self, group_id: str, text: str) -> SendResult:
        try:
            # 库按会话名称打开聊天窗口，群 ID 未必能直接被识别：先解析成群名，解析不到时再用群 ID。
            # 解析群名时若数据库故障，不会退回群 ID 盲发（库按名称搜索会话，可能发到错误的会话），
            # 而是与发送阶段的异常一样作为发送失败返回；连接缓存已在 list_groups 里清空
            target = self._group_name(group_id)
            response = self._deliver(text, target)
        except DuplicateGroupNameError as exc:
            # 群名重复的原因已在 _group_name 里记录；这里不退回群 ID、也不尝试发送
            return SendResult(False, str(exc))
        except Exception as exc:
            log.error("[adapter] send_failed group_id=%s error=%s: %s", group_id, type(exc).__name__, exc)
            return SendResult(False, f"{type(exc).__name__}: {exc}")
        return self._send_result(response, group_id, "send_failed")

    def send_image(self, group_id: str, path: str) -> SendResult:
        """把本地图片发到群里（表情包以图片消息发出）；失败原因在 error 里。

        文件不存在或不是图片时不调用库：库只认几种图片后缀，其他文件粘贴进输入框也发不成图片消息。
        """
        image = Path(path)
        if not image.is_file():
            log.warning("[adapter] image_file_missing group_id=%s path=%s", group_id, path)
            return SendResult(False, f"图片文件不存在：{path}")
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            log.warning("[adapter] image_not_an_image group_id=%s path=%s", group_id, path)
            return SendResult(False, f"不是图片文件：{path}")
        try:
            target = self._group_name(group_id)
            gui = self._gui()
            response = self._send_image_via_uia(gui, target, path)
            if response is None:
                # 界面自动化通道不可用：退回库的默认方式（依赖截图定位输入框）
                response = gui.send_image(path, target)
        except DuplicateGroupNameError as exc:
            # 与发送文字一样：群名重复时无法保证打开的是目标群，不发送
            return SendResult(False, str(exc))
        except Exception as exc:
            log.error("[adapter] image_send_failed group_id=%s error=%s: %s", group_id, type(exc).__name__, exc)
            return SendResult(False, f"{type(exc).__name__}: {exc}")
        return self._send_result(response, group_id, "image_send_failed")

    def _send_image_via_uia(self, gui, who: str, path: str) -> object | None:
        """优先通过界面自动化控件粘贴图片并发送；该通道不可用时返回 None，由调用方退回库的默认方式。

        库的 send_image 入口在粘贴之前先用截图探测输入框：微信窗口位于副屏（窗口坐标为负）时，
        截图得到的是空画面，探测必然失败并报「无法打开会话」，而真正的粘贴发送并不需要截图。
        这里先打开会话，再直接取输入框控件完成粘贴。
        """
        get_uia = getattr(gui, "_get_uia", None)
        if get_uia is None:
            return None
        if not gui.ensure_visible():
            return None
        uia = get_uia()
        if uia is None or not uia.open_chat(who):
            log.warning("[adapter] image_uia_open_chat_failed who=%s", who)
            return None
        edit = gui._uia_edit_control()
        if edit is None:
            log.info("[adapter] image_uia_input_unavailable who=%s", who)
            return None
        ok = bool(gui._paste_attachment_and_send_uia(edit, path))
        if not ok:
            log.error("[adapter] image_uia_paste_failed who=%s path=%s", who, path)
        return SimpleNamespace(is_success=ok, message="" if ok else "图片已粘贴但未检测到草稿")

    def capture_sticker(self, group_id: str, deadline: float | None = None) -> str | None:
        """对该群聊天窗口里可见的最靠下一条表情包消息截图，返回 PNG 文件路径（实验性）；取不到时返回 None。

        微信 4.x 把表情包内容加密存放，无法从数据库取出表情文件，只能对屏幕上显示的那条消息截图，
        做法与库的 EmojiMessage.capture 相同：打开群会话 → 用 UIA 引擎在消息列表当前的可视区里找到最靠下的
        一条「动画表情」消息行（不向历史消息翻页）→
        按它的屏幕矩形截图 → 从整行截图里裁出表情本身（去掉发送者的头像与昵称，见 _crop_sticker_bubble），
        保存到 media_dir。截到的不一定是群里最新的表情消息：表情之后又来了别的消息时，只要它还在可视区里，
        截到的仍是这一条；被挤出可视区的表情截不到。不翻页是为了不让消息列表停在历史消息上（之后发出去的
        消息用户看不到）。
        裁出来的画面太小或全黑（锁屏、定位到了别的文字行等）时不保存，按失败处理。
        deadline（epoch 秒）是这次截图的截止时间：每一步之后都检查，超过后不再做后面的步骤（不查找消息、不截图），
        返回 None。截图在后台线程里运行，而问答流程只在有限的时间里等它（见 agent/qa.py）：
        不设截止时间的话，截图线程会在问答流程开始发送回复之后还在操作微信窗口，两边争用同一个窗口。
        每一步失败都返回 None 并记录原因（问答层据此照常只回答文字）；stickers.recognize_received 关闭时直接返回 None。
        """
        if not self._recognize_received:
            return None

        def expired(step: str) -> bool:
            """超过截止时间了吗？超过时记一条日志，说明是在哪一步之后放弃的。"""
            if deadline is None or time.time() <= deadline:
                return False
            log.info("[adapter] sticker_capture_timeout group_id=%s step=%s deadline=%s", group_id, step, deadline)
            return True

        try:
            if expired("before_open_chat"):
                return None
            target = self._group_name(group_id)
            gui = self._gui()
            uia = gui._get_uia()
            if uia is None or not uia.ensure_window():
                raise RuntimeError("UIA 不可用，无法定位表情消息")
            if expired("ensure_window"):
                return None
            if uia.current_chat() != target and not uia.open_chat(target):
                raise RuntimeError(f"无法打开会话：{target}")
            time.sleep(_STICKER_SETTLE_SECONDS)
            if expired("open_chat"):
                return None
            # max_scrolls=0：只在可视区里找，不向历史消息翻页。翻页之后列表停在旧消息上，之后发出去的消息用户看不到
            found = uia.find_in_message_list(_is_sticker_row, match_last=True, max_scrolls=0)
            if found is None:
                raise RuntimeError("可视区里没有找到动画表情消息")
            _, _, rect = found
            if expired("find_in_message_list"):
                return None
            image = _crop_sticker_bubble(gui._grab_screen((rect.left, rect.top, rect.right, rect.bottom)))
            if image is None:
                raise RuntimeError(f"无法从消息行截图里定位到可用的表情：截图全黑或背景不是浅色（{rect.right - rect.left}"
                                   f"×{rect.bottom - rect.top}）")
            if min(image.size) < _STICKER_MIN_SIDE:
                raise RuntimeError(f"截到的内容过小（{image.width}×{image.height}），不是表情画面")
            path = Path(self._media_dir) / f"{STICKER_SCREENSHOT_PREFIX}{int(time.time() * 1000)}{STICKER_SCREENSHOT_SUFFIX}"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
        except DuplicateGroupNameError:
            # 群名重复的原因已在 _group_name 里记录；不截图
            return None
        except Exception as exc:
            log.warning("[adapter] sticker_capture_failed group_id=%s error=%s: %s",
                        group_id, type(exc).__name__, exc)
            return None
        log.info("[adapter] sticker_captured group_id=%s path=%s", group_id, path)
        return str(path)

    def download_image(self, msg: NewMessage) -> str | None:
        """下载图片消息并解密成常见图片格式，返回落盘路径；下载不到时返回 None。

        本机有哪一档就用哪一档（原图 > 压缩版 > 缩略图）：原图只有点过「查看原图」才会存在，不能只认它。
        """
        return self._download(
            "image", msg,
            lambda media: media.download_image(msg.group_id, msg.local_id, save_dir=self._media_dir,
                                               tier="best", shard=msg.shard or None))

    def download_file(self, msg: NewMessage) -> str | None:
        """下载文件消息（从微信的文件缓存里复制出来），返回落盘路径；下载不到时返回 None。"""
        return self._download(
            "file", msg,
            lambda media: media.download_file(msg.group_id, msg.local_id, save_dir=self._media_dir,
                                              shard=msg.shard or None))

    def _deliver(self, text: str, target: str) -> object:
        """把文本发到指定会话。

        多个微信同时登录时，库默认按窗口标题找「微信」主窗口，可能选到别的账号；
        指定了 bot.account 时，改为先找到该账号对应的进程，再用它的主窗口发送，
        确保消息是从智能体账号发出的。
        """
        if self._quick_send is not None:
            return self._quick_send(text, target)
        if not self._account:
            # 未指定账号（单开场景）：交给库自己选择窗口
            return _load_quick_send()(text, target)
        return self._gui().send_msg(text, target)

    def _gui(self) -> object:
        """构造发送文字、图片与截图表情包共用的 WeChatGUI，绑定到智能体账号自己的微信主窗口。

        多个微信同时登录时，库默认按窗口标题找「微信」主窗口，可能选到别的账号；
        指定了 bot.account 时，先找到该账号的进程，再用它的主窗口，确保图片是从智能体账号发出的。
        未指定账号（单开场景）时句柄传 None：库会按窗口标题自己选择主窗口。
        找不到指定账号的主窗口时抛出异常，不退回到库自动选择的窗口（那可能是别的账号）。
        """
        factory = self._gui_factory or _load_gui_factory()
        if not self._account:
            return factory(None)
        hwnd = self._account_main_hwnd()
        if hwnd is None:
            raise RuntimeError("找不到智能体账号对应的微信主窗口，请确认该账号的微信已登录且窗口已打开")
        return factory(hwnd)

    @staticmethod
    def _send_result(response: object, group_id: str, event: str) -> SendResult:
        """把库的发送结果转成 SendResult；失败时用 event 作为日志里的事件名（send_failed / image_send_failed）。"""
        if isinstance(response, bool):
            ok = response
        else:
            ok = bool(getattr(response, "is_success", getattr(response, "success", True)))
        if not ok:
            log.error("[adapter] %s group_id=%s response=%s", event, group_id, response)
        # 库的返回值是 dict 子类：失败原因在 message 键里，没有时退回整个返回值
        detail = getattr(response, "message", None)
        if detail is None and isinstance(response, dict):
            detail = response.get("message")
        return SendResult(ok, "" if ok else str(detail or response))

    def _account_main_hwnd(self) -> int | None:
        """定位指定账号的微信主窗口句柄：先用密钥提取接口找出登录该账号的进程，再找它的主窗口。"""
        db = self._ensure()
        wxid = str(getattr(db, "wxid", "") or "")
        if not wxid:
            # 库用「目录名去掉末尾 4 位后缀」作为 wxid
            wxid = self._account.rsplit("_", 1)[0]
        for pid in self._weixin_pids():
            if _extract_account_wxid(pid) == wxid:
                return self._main_hwnd_of_pid(pid)
        log.error("[adapter] account_process_not_found wxid=%s", wxid)
        return None

    @staticmethod
    def _weixin_pids() -> list[int]:
        import psutil  # wechatauto-replica 的依赖

        return [p.pid for p in psutil.process_iter(["pid", "name"]) if (p.info["name"] or "").lower() == "weixin.exe"]

    @staticmethod
    def _main_hwnd_of_pid(pid: int) -> int | None:
        """在指定进程的可见顶层窗口里找微信主窗口（与库的判定口径一致），取面积最大的一个。"""
        import ctypes
        import ctypes.wintypes as wintypes

        from wechatauto import guia  # 延迟导入：单元测试不依赖真实库

        user32 = ctypes.windll.user32
        candidates: list[tuple[int, int]] = []

        def callback(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return True
            owner = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value != pid:
                return True
            title = ctypes.create_unicode_buffer(256)
            cls = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, title, 256)
            user32.GetClassNameW(hwnd, cls, 256)
            class_prefix = getattr(guia, "WX_MAIN_WIN_CLASS_PREFIX", "Qt")
            title_keywords = getattr(guia, "MAIN_TITLE_KEYWORDS", ("微信", "Weixin"))
            if not (cls.value.startswith(class_prefix) or any(k in title.value for k in title_keywords)):
                return True
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            width, height = rect.right - rect.left, rect.bottom - rect.top
            if width <= 0 or height <= 0:
                return True
            candidates.append((width * height, hwnd))
            return True

        enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)(callback)
        user32.EnumWindows(enum_proc, 0)
        return max(candidates)[1] if candidates else None

    def _group_name(self, group_id: str) -> str:
        """把群 ID 解析成库打开会话时使用的群名。

        群列表里找不到这个群时退回群 ID；目标群与别的群同名时抛出 DuplicateGroupNameError；
        数据库故障时异常原样抛出（连接缓存已在 list_groups 里清空）。
        后两种情况都由 send_text 报告失败，而不是在出错时盲目退回群 ID。
        """
        groups = self.list_groups()
        name = next((g.name for g in groups if g.group_id == group_id), None)
        if name is None:
            log.warning("[adapter] group_name_missing group_id=%s", group_id)
            return group_id
        if name and any(g.name == name for g in groups if g.group_id != group_id):
            # 库按名称搜索并打开会话：同名的群不止一个时，无法保证打开的是目标群
            log.error("[adapter] duplicate_group_name group_id=%s name=%s", group_id, name)
            raise DuplicateGroupNameError("群名重复，无法唯一定位")
        return name

    def check(self) -> tuple[bool, str]:
        """环境检查：能否连接微信数据库并识别当前账号。"""
        try:
            self._ensure()
            return True, f"账号 {self._self_id}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    # ---- 内部 ----
    def _ensure(self):
        if self._db is None:
            from wechatauto import WeChatDB

            db = WeChatDB(account=self._account) if self._account else WeChatDB()
            # 全部成功后才写入缓存，中途失败不会留下半初始化的连接
            self_id = str((db.get_self_info() or {}).get("username") or "")
            if not self_id:
                # 识别不到账号时 _self_id 会是空串，之后无法把自己的消息与群友的区分开，
                # 机器人会把刚发出去的回复当成新的提问；所以在这里直接失败
                raise RuntimeError("无法识别当前登录的微信账号")
            self._db, self._self_id = db, self_id
            log.info("[adapter] connected account=%s", self._self_id)
        return self._db

    @contextmanager
    def _connection(self):
        """借用数据库连接；借用期间抛出的任何异常都先清空缓存再原样抛出。

        连接失效（如微信重启后数据库文件被替换）时，缓存的连接会一直报错，
        由它推出的自身账号、昵称表也不再可信；清空后下一次调用会重新连接。
        """
        try:
            yield self._ensure()
        except Exception:
            self._reset()
            raise

    def _reset(self) -> None:
        """丢弃数据库连接，以及由这个连接推出的自身账号与昵称表。"""
        self._db = None
        self._self_id = ""
        self._names = {}

    def _download(self, kind: str, msg: NewMessage, download: Callable[[object], str | None]) -> str | None:
        """把一条媒体消息的附件下载到 media_dir，返回落盘路径；下载不到或出错时返回 None。

        下载失败只影响这一个附件（问答会退回成只回答文字），所以不向外抛异常。
        也不清空数据库连接缓存：失败的原因通常在附件本身（如微信还没把它下载到本机），与连接是否有效无关。
        本机没有这份文件（库返回 None）的情况由问答层记录一次日志（attachment_unavailable），这里不再重复记录。
        """
        try:
            # 每次按当前的数据库连接新建下载器：连接失效重连后，缓存的下载器会一直拿着失效的连接
            downloader = _load_media_downloader()(self._ensure(), save_dir=self._media_dir)
            return download(downloader)
        except Exception as exc:
            log.error("[adapter] media_download_failed kind=%s group_id=%s local_id=%s shard=%s error=%s: %s",
                      kind, msg.group_id, msg.local_id, msg.shard, type(exc).__name__, exc)
            return None

    def _to_message(self, group_id: str, row: dict) -> NewMessage:
        content = str(row.get("content") or "")
        sender = str(row.get("sender_username") or "")
        text = content
        # 群消息的正文前面带着「发送者wxid:\n」前缀；无论库是否单独给出 sender_username，都把前缀剥掉
        if sender and content.startswith(f"{sender}:\n"):
            text = content[len(sender) + 2:]
        elif not sender and ":\n" in content:
            head, body = content.split(":\n", 1)
            if head and " " not in head:
                sender, text = head, body
        msg_type, text, quoted_type = _classify(str(row.get("type") or ""), text)
        return NewMessage(
            group_id=group_id,
            sort_seq=int(row["sort_seq"]),
            sender_id=sender,
            sender_name=self._name_of(sender) if sender else "",
            is_self=bool(sender) and sender == self._self_id,
            is_system=msg_type == SYSTEM_MSG,
            text=text,
            msg_time=int(row.get("create_time") or 0),
            local_id=int(row.get("local_id") or 0),
            shard=str(row.get("shard") or ""),
            msg_type=msg_type,
            quoted_type=quoted_type,
        )

    def _name_of(self, sender_id: str) -> str:
        if sender_id not in self._names:
            try:
                self._names[sender_id] = str(self._db.get_nickname(sender_id) or "")
            except Exception as exc:
                # 取不到昵称不影响处理：上下文里会退回显示 wxid；记一条日志，避免数据库故障被静默掩盖
                self._names[sender_id] = ""
                log.warning("[adapter] nickname_lookup_failed sender_id=%s error=%s: %s",
                            sender_id, type(exc).__name__, exc)
        return self._names[sender_id]
