"""测试用假接入层：消息按脚本提供，发送内容记录到 sent 列表。"""
from __future__ import annotations

from wechat_group_bot.models import GroupInfo, NewMessage, SendResult


class FakeAdapter:
    def __init__(self):
        self._messages: dict[str, list[NewMessage]] = {}
        self.sent: list[tuple[str, str]] = []
        self.send_should_fail = False
        # 发送的图片 (群 ID, 路径)，与文字的 sent 分开记录；image_send_should_fail 让图片发送一律失败
        self.sent_images: list[tuple[str, str]] = []
        self.image_send_should_fail = False
        # capture_sticker 返回的预设路径；None 表示截不到表情包
        self.captured_sticker: str | None = None
        # 成功发送达到这个次数后，之后的发送一律失败（None 表示不限制）；用于模拟分段回复发到一半失败
        self.fail_after_sends: int | None = None
        # 媒体消息对应的本地文件 {(群 ID, sort_seq): 路径}；没有登记的消息视为下载不到
        self.attachments: dict[tuple[str, int], str] = {}
        self._ok_sends = 0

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
        if (self.send_should_fail
                or (self.fail_after_sends is not None and self._ok_sends >= self.fail_after_sends)):
            return SendResult(False, "模拟发送失败")
        self._ok_sends += 1
        return SendResult(True)

    def send_image(self, group_id, path):
        self.sent_images.append((group_id, path))
        if self.image_send_should_fail:
            return SendResult(False, "模拟图片发送失败")
        return SendResult(True)

    def capture_sticker(self, group_id, deadline=None):
        return self.captured_sticker

    def download_image(self, msg):
        return self.attachments.get((msg.group_id, msg.sort_seq))

    def download_file(self, msg):
        return self.attachments.get((msg.group_id, msg.sort_seq))
