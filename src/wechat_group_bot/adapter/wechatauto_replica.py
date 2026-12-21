"""基于 wechatauto-replica 的真实接入层（仅适用于 Windows 版微信）。

读消息只走只读数据库接口，不调用会操作微信窗口的读取方法；发消息由库操作微信窗口完成。
库返回的群消息 content 形如「发送者wxid:\n正文」，这里把发送者与正文拆开。
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Callable

from wechat_group_bot.models import GroupInfo, NewMessage, SendResult

log = logging.getLogger("wechat_group_bot.adapter")

TEXT_TYPE = "文本"
# 批次上限切在一组重复 sort_seq 中间时，重新取整组所用的大上限
TIE_OVERFETCH = 5000


def _load_quick_send() -> Callable[[str, str], object]:
    from wechatauto.guia import quick_send  # 延迟导入：单元测试不依赖真实库

    return quick_send


def list_detected_accounts() -> list[dict]:
    """列出本机数据目录下的全部微信账号（目录名、wxid、最近活动时间）。

    多个微信同时登录时，库会按「最近有活动的目录」自动选账号，可能选到不是智能体的那个；
    这里把候选列出来，供 check 命令展示、供用户在配置里显式指定。
    """
    from wechatauto import list_accounts  # 延迟导入：单元测试不依赖真实库

    return list_accounts()


class DuplicateGroupNameError(Exception):
    """目标群与另一个群同名：库按名称打开会话，无法保证发到的是目标群。"""


class WechatautoReplicaAdapter:
    def __init__(self, account: str | None = None):
        self._account = account
        self._db = None
        self._self_id = ""
        self._names: dict[str, str] = {}
        self._quick_send: Callable[[str, str], object] | None = None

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
        quick_send = self._quick_send or _load_quick_send()
        try:
            # 库按会话名称打开聊天窗口，群 ID 未必能直接被识别：先解析成群名，解析不到时再用群 ID。
            # 解析群名时若数据库故障，不会退回群 ID 盲发（库按名称搜索会话，可能发到错误的会话），
            # 而是与发送阶段的异常一样作为发送失败返回；连接缓存已在 list_groups 里清空
            target = self._group_name(group_id)
            response = quick_send(text, target)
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
        return NewMessage(
            group_id=group_id,
            sort_seq=int(row["sort_seq"]),
            sender_id=sender,
            sender_name=self._name_of(sender) if sender else "",
            is_self=bool(sender) and sender == self._self_id,
            is_system=str(row.get("type") or "") != TEXT_TYPE,
            text=text,
            msg_time=int(row.get("create_time") or 0),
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
