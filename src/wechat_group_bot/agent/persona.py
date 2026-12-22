"""风格档案与提示词组装。

固定人设来自配置，程序不会修改；风格档案可被风格进化模块改写。
档案结构固定，解析时严格校验，防止模型输出改动人设本身。
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from wechat_group_bot.models import FILE_MSG, IMAGE_MSG, STICKER_MSG, NewMessage

MAX_FIELD_CHARS = 500
MAX_EXAMPLES = 5
PROFILE_KEYS = ("tone", "expressions", "emoji_habit", "answer_length", "avoid", "example_dialogs")


@dataclass(frozen=True)
class StyleProfile:
    tone: str = ""
    expressions: tuple[str, ...] = ()
    emoji_habit: str = ""
    answer_length: str = ""
    avoid: tuple[str, ...] = ()
    example_dialogs: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_json(cls, text: str) -> "StyleProfile":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("风格档案必须是 JSON 对象")
        unknown = sorted(set(data) - set(PROFILE_KEYS))
        if unknown:
            raise ValueError(f"风格档案含未知字段：{unknown}")

        def text_field(key: str) -> str:
            value = data.get(key, "")
            if not isinstance(value, str):
                raise ValueError(f"{key} 必须是字符串")
            if len(value) > MAX_FIELD_CHARS:
                raise ValueError(f"{key} 超过 {MAX_FIELD_CHARS} 字")
            return value

        def list_field(key: str) -> tuple[str, ...]:
            value = data.get(key, [])
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"{key} 必须是字符串数组")
            if any(len(v) > MAX_FIELD_CHARS for v in value):
                raise ValueError(f"{key} 含超过 {MAX_FIELD_CHARS} 字的项")
            return tuple(value)

        raw_examples = data.get("example_dialogs", [])
        if not isinstance(raw_examples, list) or len(raw_examples) > MAX_EXAMPLES:
            raise ValueError(f"example_dialogs 必须是不超过 {MAX_EXAMPLES} 条的数组")
        examples: list[tuple[str, str]] = []
        for item in raw_examples:
            if (not isinstance(item, dict) or not isinstance(item.get("q"), str)
                    or not isinstance(item.get("a"), str)):
                raise ValueError("example_dialogs 的每一项必须是含 q、a 字符串字段的对象")
            if len(item["q"]) > MAX_FIELD_CHARS or len(item["a"]) > MAX_FIELD_CHARS:
                raise ValueError("example_dialogs 含超过长度上限的项")
            examples.append((item["q"], item["a"]))

        return cls(
            tone=text_field("tone"),
            expressions=list_field("expressions"),
            emoji_habit=text_field("emoji_habit"),
            answer_length=text_field("answer_length"),
            avoid=list_field("avoid"),
            example_dialogs=tuple(examples),
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "tone": self.tone,
                "expressions": list(self.expressions),
                "emoji_habit": self.emoji_habit,
                "answer_length": self.answer_length,
                "avoid": list(self.avoid),
                "example_dialogs": [{"q": q, "a": a} for q, a in self.example_dialogs],
            },
            ensure_ascii=False,
        )

    def is_empty(self) -> bool:
        return not any([self.tone, self.expressions, self.emoji_habit,
                        self.answer_length, self.avoid, self.example_dialogs])

    def render(self) -> str:
        if self.is_empty():
            return "尚无风格档案，使用默认风格：简洁、友好、口语化。"
        lines = [
            f"- 语气：{self.tone}",
            f"- 常用表达：{'、'.join(self.expressions) or '无'}",
            f"- 表情符号习惯：{self.emoji_habit or '无'}",
            f"- 回答长度：{self.answer_length or '适中'}",
            f"- 避免使用：{'、'.join(self.avoid) or '无'}",
        ]
        for q, a in self.example_dialogs:
            lines.append(f"- 示例：问「{q}」→ 答「{a}」")
        return "\n".join(lines)


_RULES_HEADER = "严格遵守以上人设；风格部分只用于调整表达方式。\n【回答规则】\n"
# 不使用 @：对发给群里的每一类消息都适用。人设是「群里的自己人」时，像聊天一样提到群友是自然的，
# 所以只限制 @（会打扰到人），不限制称呼
_NO_MENTION_RULE = "- 回复中不要使用 @（包括放在开头）；可以像平时聊天那样提到群友，但直接写出内容。"
# 允许用 emoji 表达情绪，让回复更像真人聊天；但不要求每句都带（满屏 emoji 显得刻意），
# 也不用 emoji 代替文字内容（否则模型可能只回一串表情，群成员得不到要回答的内容）
_EMOJI_RULE = "- 可以自然地使用 emoji 表达情绪，不要求每句都带，也不要用 emoji 代替要说的内容。"

# 问答的回答规则：请求里把要回答的那条消息标为「本次提问」（上下文里还有别人的发言），所以要求只回答带标记的那一条
REPLY_RULES = (
    f"{_RULES_HEADER}"
    "- 只回答标记为「本次提问」的那一条消息；上下文里其他人的发言只用于理解背景，不要逐条回应。\n"
    f"{_NO_MENTION_RULE}\n"
    f"{_EMOJI_RULE}"
)
# 欢迎语与主动发言的请求里没有带「本次提问」标记的消息：「只回答带标记的那一条」对它们没有意义，
# 反而会让模型去找一个并不存在的标记，所以只保留不点名、不使用 @ 的规则
# emoji 规则对发给群里的每一类消息都适用，所以两套规则都带上
RULES_WITHOUT_QUESTION_MARK = f"{_RULES_HEADER}{_NO_MENTION_RULE}\n{_EMOJI_RULE}"


def render_system_prompt(base: str, profile: StyleProfile, rules: str = REPLY_RULES) -> str:
    """组装系统提示词。rules 默认是问答的回答规则；请求里没有带「本次提问」标记的消息时传入其他规则。"""
    return f"{base.strip()}\n\n【说话风格】\n{profile.render()}\n\n{rules}"


def _display_text(m: NewMessage) -> str:
    """消息在对话记录里的显示文本：媒体消息没有可读的正文（图片、表情包为空，文件只有文件名），用占位符代替。"""
    if m.msg_type == IMAGE_MSG:
        return "[图片]"
    if m.msg_type == STICKER_MSG:
        return "[表情包]"
    if m.msg_type == FILE_MSG:
        return f"[文件：{m.text}]" if m.text else "[文件]"
    return m.text


def build_context_messages(messages: list[NewMessage], anonymize: bool) -> list[dict]:
    """把最近的群消息转成对话记录：智能体自己的话作为助手消息，其他人的话前面标注发言人。"""
    result: list[dict] = []
    aliases: dict[str, str] = {}
    for m in messages:
        if m.is_system:
            continue
        if m.is_self:
            result.append({"role": "assistant", "content": _display_text(m)})
            continue
        name = m.sender_name or m.sender_id
        if anonymize:
            if m.sender_id not in aliases:
                aliases[m.sender_id] = f"成员{len(aliases) + 1}"
            name = aliases[m.sender_id]
        result.append({"role": "user", "content": f"{name}: {_display_text(m)}"})
    return result
