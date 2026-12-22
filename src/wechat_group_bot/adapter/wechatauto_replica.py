"""基于 wechatauto-replica 的真实接入层（仅适用于 Windows 版微信）。

读消息只走只读数据库接口，不调用会操作微信窗口的读取方法；发消息由库操作微信窗口完成。
库返回的群消息 content 形如「发送者wxid:\n正文」，这里把发送者与正文拆开。
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from typing import Callable

from wechat_group_bot.config import DEFAULT_MEDIA_DIR
from wechat_group_bot.models import (FILE_MSG, IMAGE_MSG, SYSTEM_MSG, TEXT_MSG, GroupInfo, NewMessage,
                                     SendResult)

log = logging.getLogger("wechat_group_bot.adapter")

# 库把文件、链接、卡片、小程序等应用消息统一标成这个类型，单看类型分不出哪一个是文件
APP_MSG_TYPE = "文件/链接/卡片"
# appmsg 的 type 为 6 表示文件消息；库的下载接口也是按这个判据找文件的
FILE_APPMSG_TYPE = "6"
# 带 DOCTYPE / ENTITY 的 XML 不解析：正文来自群成员，实体展开可能耗尽内存
_DOCTYPE_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)

# 批次上限切在一组重复 sort_seq 中间时，重新取整组所用的大上限
TIE_OVERFETCH = 5000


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


def _file_appmsg_title(text: str) -> str | None:
    """文件消息返回 XML 中 <title> 里的文件名（没有 title 时为空串），不是文件消息返回 None。"""
    if "<appmsg" not in text or _DOCTYPE_RE.search(text):
        return None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    # appmsg 是应用消息的最外层元素（个别情况下外面还包一层 msg）；与库的下载接口一样只认这一层
    appmsg = root if root.tag == "appmsg" else root.find("appmsg")
    kind = appmsg.find("type") if appmsg is not None else None
    if kind is None or (kind.text or "").strip() != FILE_APPMSG_TYPE:
        return None
    title = appmsg.find("title")
    return (title.text or "").strip() if title is not None else ""


def _classify(row_type: str, text: str) -> tuple[str, str]:
    """把库给出的消息类型归一成四类，返回 (类别, 正文)。

    图片与文件不再是系统消息：提问时要在上下文里找到它们，把附件交给模型。
    图片正文只是库生成的占位符，没有含义，置空；文件的正文只保留文件名。
    """
    if row_type == TEXT_MSG:
        return TEXT_MSG, text
    if row_type == IMAGE_MSG:
        return IMAGE_MSG, ""
    if row_type == FILE_MSG:
        return FILE_MSG, _file_appmsg_title(text) or ""
    if row_type == APP_MSG_TYPE:
        title = _file_appmsg_title(text)
        if title is not None:
            return FILE_MSG, title
    return SYSTEM_MSG, text


def _extract_account_wxid(pid: int) -> str:
    """返回某个微信进程所登录账号的 wxid；取不到时返回空串并记录日志。"""
    from wechatauto.db import extract_master_key_from_cfg  # 延迟导入：单元测试不依赖真实库

    try:
        info = extract_master_key_from_cfg(pid)
    except Exception as exc:
        log.warning("[adapter] account_probe_failed pid=%s error=%s: %s", pid, type(exc).__name__, exc)
        return ""
    return str(info[2]) if info else ""


class WechatautoReplicaAdapter:
    def __init__(self, account: str | None = None, media_dir: str = DEFAULT_MEDIA_DIR):
        self._account = account
        # 下载的图片、文件存放在这里（来自配置 storage.media_dir）
        self._media_dir = media_dir
        self._db = None
        self._self_id = ""
        self._names: dict[str, str] = {}
        self._quick_send: Callable[[str, str], object] | None = None
        self._gui_factory: Callable[[int], object] | None = None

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
        if isinstance(response, bool):
            ok = response
        else:
            ok = bool(getattr(response, "is_success", getattr(response, "success", True)))
        if not ok:
            log.error("[adapter] send_failed group_id=%s response=%s", group_id, response)
        # 库的返回值是 dict 子类：失败原因在 message 键里，没有时退回整个返回值
        detail = getattr(response, "message", None)
        if detail is None and isinstance(response, dict):
            detail = response.get("message")
        return SendResult(ok, "" if ok else str(detail or response))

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
        hwnd = self._account_main_hwnd()
        if hwnd is None:
            raise RuntimeError("找不到智能体账号对应的微信主窗口，请确认该账号的微信已登录且窗口已打开")
        gui = self._gui_factory or _load_gui_factory()
        return gui(hwnd).send_msg(text, target)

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
        """
        try:
            # 每次按当前的数据库连接新建下载器：连接失效重连后，缓存的下载器会一直拿着失效的连接
            downloader = _load_media_downloader()(self._ensure(), save_dir=self._media_dir)
            path = download(downloader)
        except Exception as exc:
            log.error("[adapter] media_download_failed kind=%s group_id=%s local_id=%s shard=%s error=%s: %s",
                      kind, msg.group_id, msg.local_id, msg.shard, type(exc).__name__, exc)
            return None
        if path is None:
            log.info("[adapter] media_unavailable kind=%s group_id=%s local_id=%s shard=%s",
                     kind, msg.group_id, msg.local_id, msg.shard)
        return path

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
        msg_type, text = _classify(str(row.get("type") or ""), text)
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
