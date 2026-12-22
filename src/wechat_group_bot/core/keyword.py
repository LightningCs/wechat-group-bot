"""关键词规则匹配与冷却。"""
from __future__ import annotations

from wechat_group_bot.config import KeywordRule
from wechat_group_bot.models import NewMessage
from wechat_group_bot.storage.db import Database


def match_rule(msg: NewMessage, rules: tuple[KeywordRule, ...], group_id: str) -> KeywordRule | None:
    """返回第一条命中的规则；一条消息只回复一次。"""
    if msg.is_self or msg.is_system:
        return None
    for rule in rules:
        if rule.applies_to(group_id) and rule.matches(msg.text):
            return rule
    return None


def in_cooldown(db: Database, group_id: str, rule: KeywordRule, now: float) -> bool:
    """冷却按「规则 + 群」计算，只统计实际回复过的命中。"""
    last = db.last_keyword_reply_time(group_id, rule.id)
    return last is not None and now - last < rule.cooldown_minutes * 60
