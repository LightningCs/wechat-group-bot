"""测试用假接入层：消息按脚本提供，发送内容记录到 sent 列表。"""
from __future__ import annotations

from wechat_group_bot.models import GroupInfo, NewMessage, SendResult


class FakeAdapter:
    def __init__(self):
        self._messages: dict[str, list[NewMessage]] = {}
        self.sent: list[tuple[str, str]] = []
        self.send_should_fail = False

    def add(self, *messages: NewMessage) -> None:
        for m in messages:
            self._messages.setdefault(m.group_id, []).append(m)
        for group in self._messages:
            self._messages[group].sort(key=lambda m: m.sort_seq)

    def list_groups(self) -> list[GroupInfo]:
        return [GroupInfo(group_id, f"群{group_id}") for group_id in self._messages]

    def messages_after(self, group_id, after_sort_seq, limit):
        return [m for m in self._messages.get(group_id, []) if m.sort_seq > after_sort_seq][:limit]

    def recent_messages(self, group_id, limit):
        history = self._messages.get(group_id, [])
        return [] if limit <= 0 else history[-limit:]

    def send_text(self, group_id, text):
        self.sent.append((group_id, text))
        if self.send_should_fail:
            return SendResult(False, "模拟发送失败")
        return SendResult(True)
