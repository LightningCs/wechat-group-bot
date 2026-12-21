"""@ 与前缀触发判断、提问时效。"""
from __future__ import annotations

from wechat_group_bot.models import NewMessage

# 微信在「@昵称」之后会跟一个特殊空格，这里连同常见分隔符一并去掉
_SEPARATORS = " \u2005\u00a0:：,，"


def extract_question(msg: NewMessage, nickname: str, prefixes: tuple[str, ...]) -> str | None:
    """返回去掉触发词后的问题；没有触发或问题为空时返回 None。"""
    if msg.is_self or msg.is_system:
        return None
    text = msg.text.strip()
    question = None
    token = f"@{nickname}"
    if token in text:
        question = text.replace(token, "", 1)
    else:
        for prefix in prefixes:
            if text.startswith(prefix):
                question = text[len(prefix):]
                break
    if question is None:
        return None
    question = question.strip(_SEPARATORS).strip()
    return question or None


def is_stale(msg: NewMessage, now: float, max_age_minutes: int) -> bool:
    """提问是否太旧：停机期间积累的旧问题不再补答。"""
    return now - msg.msg_time > max_age_minutes * 60
