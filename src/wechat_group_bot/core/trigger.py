"""@ 与前缀触发判断、提问时效。"""
from __future__ import annotations

import re

from wechat_group_bot.models import NewMessage

# 微信在「@昵称」之后会跟一个特殊空格，这里连同常见分隔符一并去掉；
# 判断 @ 是否完整时也用同一组字符：昵称后面必须是结尾或其中一个分隔符
_SEPARATORS = " \u2005\u00a0:：,，"


def extract_question(msg: NewMessage, nickname: str, prefixes: tuple[str, ...]) -> str | None:
    """返回去掉触发词后的问题；没有触发时返回 None，只 @ 了昵称而没说话时返回空字符串。"""
    if msg.is_self or msg.is_system:
        return None
    text = msg.text.strip()
    question = None
    # @ 之后必须是完整的昵称，且昵称后面紧跟结尾或分隔符：
    # 否则「@小助手2」会命中昵称「小助手」，把发给别人的消息当成对自己的提问
    mention = re.search(rf"@{re.escape(nickname)}(?=$|[{re.escape(_SEPARATORS)}])", text)
    if mention is not None:
        question = text[:mention.start()] + text[mention.end():]
    else:
        for prefix in prefixes:
            if text.startswith(prefix):
                question = text[len(prefix):]
                break
    if question is None:
        return None
    question = question.strip(_SEPARATORS).strip()
    # 只 @ 了昵称、没有其余内容：返回空字符串（被 @ 了但没说话），与没有触发（None）区分开，
    # 由主循环决定是等待同一发送者补充问题还是按固定提示语回答；只有前缀、后面没内容的仍视为没有触发
    if mention is not None:
        return question
    return question or None


def is_stale(msg: NewMessage, now: float, max_age_minutes: int) -> bool:
    """提问是否太旧：停机期间积累的旧问题不再补答。"""
    return now - msg.msg_time > max_age_minutes * 60
