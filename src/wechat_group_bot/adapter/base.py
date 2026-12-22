"""微信接入层接口。

核心逻辑只依赖这个协议：单元测试用假实现，真实环境用 wechatauto-replica 的封装；
以后迁移运行环境时也只需要提供一个新的实现。
"""
from __future__ import annotations

from typing import Protocol

from wechat_group_bot.models import GroupInfo, NewMessage, SendResult


class WeChatAdapter(Protocol):
    def list_groups(self) -> list[GroupInfo]: ...

    def messages_after(self, group_id: str, after_sort_seq: int, limit: int) -> list[NewMessage]:
        """返回 sort_seq 大于 after_sort_seq 的消息，按 sort_seq 升序，最多 limit 条。"""
        ...

    def recent_messages(self, group_id: str, limit: int) -> list[NewMessage]:
        """返回最近 limit 条消息，按 sort_seq 升序（旧在前），用于组装问答上下文。"""
        ...

    def send_text(self, group_id: str, text: str) -> SendResult: ...

    def send_image(self, group_id: str, path: str) -> SendResult:
        """发送本地图片（表情包以图片消息发出）；失败原因在 error 里。"""
        ...

    def capture_sticker(self, group_id: str, deadline: float | None = None) -> str | None:
        """（实验性）对聊天窗口里当前可见的最靠下一条表情包消息截图，返回图片路径；取不到时返回 None。

        deadline 是截图必须在此之前完成的时刻（epoch 秒）：截图要操作微信窗口，每一步都可能卡住，
        超过这个时刻后不再做后面的步骤、返回 None。不传时不限时间。
        """
        ...

    def download_image(self, msg: NewMessage) -> str | None:
        """下载图片消息，返回本地文件路径；下载不到时返回 None。"""
        ...

    def download_file(self, msg: NewMessage) -> str | None:
        """下载文件消息，返回本地文件路径；下载不到时返回 None。"""
        ...
