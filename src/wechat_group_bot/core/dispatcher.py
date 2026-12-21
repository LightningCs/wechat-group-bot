"""单条消息的路由判断。纯函数，便于测试。"""
from __future__ import annotations

from dataclasses import dataclass

from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.keyword import match_rule
from wechat_group_bot.core.trigger import extract_question
from wechat_group_bot.models import FILE_MSG, IMAGE_MSG, NewMessage


@dataclass(frozen=True)
class Route:
    kind: str  # ignore | qa | keyword | sample | media
    question: str = ""
    rule: KeywordRule | None = None


def route(msg: NewMessage, cfg: Config) -> Route:
    if msg.is_self or msg.is_system:
        return Route("ignore")
    # 图片与文件既不是提问，也不参与关键词匹配（文件名不是群友的发言）：
    # 它们只作为问答上下文，是否要看由之后提问的人决定
    if msg.msg_type in (IMAGE_MSG, FILE_MSG):
        return Route("media")
    question = extract_question(msg, cfg.nickname_for(msg.group_id), cfg.prefixes)
    if question is not None:
        return Route("qa", question=question)
    rule = match_rule(msg, cfg.keywords, msg.group_id)
    if rule is not None:
        return Route("keyword", rule=rule)
    return Route("sample")
