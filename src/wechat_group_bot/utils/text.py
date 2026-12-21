"""文本处理小工具。"""
from __future__ import annotations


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
