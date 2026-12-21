"""单条消息的路由判断。纯函数，便于测试。"""
from __future__ import annotations

from dataclasses import dataclass

from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.keyword import match_rule
from wechat_group_bot.core.trigger import extract_question
from wechat_group_bot.models import NewMessage


@dataclass(frozen=True)
class Route:
    kind: str  # ignore | qa | keyword | sample
    question: str = ""
    rule: KeywordRule | None = None


def route(msg: NewMessage, cfg: Config) -> Route:
    if msg.is_self or msg.is_system:
        return Route("ignore")
    question = extract_question(msg, cfg.nickname_for(msg.group_id), cfg.prefixes)
    if question is not None:
        return Route("qa", question=question)
    rule = match_rule(msg, cfg.keywords, msg.group_id)
    if rule is not None:
        return Route("keyword", rule=rule)
    return Route("sample")
