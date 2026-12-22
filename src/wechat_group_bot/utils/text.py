"""文本处理小工具。"""
from __future__ import annotations

import re

# 开头的「@某某」：昵称到空白或常见分隔标点为止（昵称本身可以含中文、字母、数字）。
# 微信在 @ 之后跟一个特殊空格（U+2005，属于 \s）；模型也常写成「@某某：」「@某某,」
_LEADING_MENTION = re.compile(r"^(?:@[^\s:：,，]+[\s:：,，]*)+")


def strip_leading_mentions(text: str) -> str:
    """去掉文本开头的「@某某」（可以连续 @ 多个人）并去掉首尾空白。

    用于不需要 @ 任何人的消息（主动发言、对话窗口内的回复、欢迎语）：模型可能顺着上下文在开头 @ 人。
    「@」后面是空白的不算提及（如「@ 是 at 符号」），不在开头的 @ 也不处理。
    """
    return _LEADING_MENTION.sub("", text).strip()


def split_text(text: str, max_chars: int = 500) -> list[str]:
    """按固定长度分段。微信单条文本有长度上限，超长回复需要分段发送。"""
    text = text.strip()
    if not text:
        return []
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def strip_code_fence(text: str) -> str:
    """去掉模型输出外面包着的 ```json ... ``` 围栏。"""
    result = text.strip()
    if result.startswith("```"):
        lines = result.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        result = "\n".join(lines)
    return result.strip()
