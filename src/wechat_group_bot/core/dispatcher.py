"""单条消息的路由判断。纯函数，便于测试。"""
from __future__ import annotations

from dataclasses import dataclass

from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.keyword import match_rule
from wechat_group_bot.core.trigger import extract_question
from wechat_group_bot.models import FILE_MSG, IMAGE_MSG, STICKER_MSG, NewMessage

# 入群通知的系统消息正文里带有其中一句：被邀请加入是「加入了群聊」，扫描群二维码加入是「加入群聊」
# （少一个「了」，两种文案不能互相包含）。微信可能把这句文案包在 XML 里，所以按包含判断
JOIN_NOTICE_TEXTS = ("加入了群聊", "加入群聊")


@dataclass(frozen=True)
class Route:
    kind: str  # ignore | qa | keyword | sample | media | welcome
    question: str = ""
    rule: KeywordRule | None = None


def route(msg: NewMessage, cfg: Config) -> Route:
    if msg.is_self:
        return Route("ignore")
    if msg.is_system:
        # 入群通知是唯一需要回应的系统消息；其余系统消息（撤回、拍一拍等）不回复，也不写群聊样本
        return Route("welcome") if any(notice in msg.text for notice in JOIN_NOTICE_TEXTS) else Route("ignore")
    # 图片与文件既不是提问，也不参与关键词匹配（文件名不是群友的发言）：
    # 它们只作为问答上下文，是否要看由之后提问的人决定
    # 表情包与图片、文件一样：内容取不出来，只作为问答上下文（需要时由问答层截图）
    if msg.msg_type in (IMAGE_MSG, FILE_MSG, STICKER_MSG):
        return Route("media")
    question = extract_question(msg, cfg.nickname_for(msg.group_id), cfg.prefixes)
    if question is not None:
        return Route("qa", question=question)
    rule = match_rule(msg, cfg.keywords, msg.group_id)
    if rule is not None:
        return Route("keyword", rule=rule)
    return Route("sample")
