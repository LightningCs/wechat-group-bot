"""接入层与核心模块之间传递的数据结构。核心逻辑只认识这些类型，不接触第三方库。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NewMessage:
    """一条群消息。sort_seq 在同一群内单调递增，用作游标。"""
    group_id: str
    sort_seq: int
    sender_id: str
    sender_name: str
    is_self: bool
    is_system: bool
    text: str
    msg_time: int  # epoch 秒


@dataclass(frozen=True)
class SendResult:
    ok: bool
    error: str = ""


@dataclass(frozen=True)
class GroupInfo:
    group_id: str
    name: str
