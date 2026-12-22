"""接入层与核心模块之间传递的数据结构。核心逻辑只认识这些类型，不接触第三方库。"""
from __future__ import annotations

from dataclasses import dataclass


# NewMessage.msg_type 的取值。接入层把库里的各种消息类型归一成这几类，核心模块只认这些值
TEXT_MSG = "文本"
IMAGE_MSG = "图片"
FILE_MSG = "文件"
SYSTEM_MSG = "系统"
STICKER_MSG = "动画表情"


@dataclass(frozen=True)
class NewMessage:
    """一条群消息。sort_seq 在同一群内单调递增，用作游标。

    local_id 与 shard 是这条消息在微信数据库里的行标识：下载图片、文件时要靠它们回查原消息。
    msg_type 是消息类别（文本 / 图片 / 文件 / 系统 / 表情包）。
    quoted_type 是引用回复所引用那条消息的原始类型码（如 47 表示表情包）；不是引用回复时为空串。
    """
    group_id: str
    sort_seq: int
    sender_id: str
    sender_name: str
    is_self: bool
    is_system: bool
    text: str
    msg_time: int  # epoch 秒
    local_id: int = 0
    shard: str = ""
    msg_type: str = TEXT_MSG
    quoted_type: str = ""


@dataclass(frozen=True)
class SendResult:
    ok: bool
    error: str = ""


@dataclass(frozen=True)
class GroupInfo:
    group_id: str
    name: str
