"""文本处理小工具。"""
from __future__ import annotations

import re

# 开头的「@某某」：昵称到空白或常见分隔标点为止（昵称本身可以含中文、字母、数字）。
# 微信在 @ 之后跟一个特殊空格（U+2005，属于 \s）；模型也常写成「@某某：」「@某某,」
_LEADING_MENTION = re.compile(r"^(?:@[^\s:：,，]+[\s:：,，]*)+")
# 回复里单独成行的表情包请求：[表情: 编号]。中文或英文冒号、括号内外多余的空格、全角括号都认可
# （模型偶尔会这样写）；必须整行只有这一项才算，夹在句子中间的「[表情: 3]」是正文。
# 模型常把表情请求当成一句话来写、句末带上标点（「[表情: 3]。」）：后面跟着的句末标点不影响识别
_STICKER_REQUEST = re.compile(r"^\s*[\[［]\s*表情\s*[:：]\s*(\d+)\s*[\]］]\s*[。！!；;]?\s*$")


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


def parse_sticker_requests(text: str) -> tuple[str, list[int]]:
    """挑出模型回复里单独成行的「[表情: 编号]」，返回 (去掉这些行之后的文字, 表情编号列表)。

    编号按出现的先后排列，重复的只保留一个。夹在一行中间的不算表情请求，照原样留在文字里。
    去掉表情行之后首尾多出来的空行一并去掉，中间各行的内容与顺序不变。
    """
    sticker_ids: list[int] = []
    lines = []
    for line in text.splitlines():
        match = _STICKER_REQUEST.match(line)
        if match is None:
            lines.append(line)
        elif int(match[1]) not in sticker_ids:
            sticker_ids.append(int(match[1]))
    return "\n".join(lines).strip(), sticker_ids


def strip_code_fence(text: str) -> str:
    """去掉模型输出外面包着的 ```json ... ``` 围栏。"""
    result = text.strip()
    if result.startswith("```"):
        lines = result.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        result = "\n".join(lines)
    return result.strip()
