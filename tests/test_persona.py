import json

import pytest

from tests.helpers import msg
from wechat_group_bot.agent.persona import (
    REPLY_RULES, RULES_WITHOUT_QUESTION_MARK, StyleProfile, build_context_messages, render_system_prompt)


def test_profile_json_roundtrip_and_validation():
    profile = StyleProfile(tone="轻松", expressions=("哈哈",), example_dialogs=(("你好", "嗨~"),))
    assert StyleProfile.from_json(profile.to_json()) == profile
    with pytest.raises(ValueError, match="未知字段"):
        StyleProfile.from_json('{"name": "改名"}')
    with pytest.raises(ValueError, match="超过"):
        StyleProfile.from_json(json.dumps({"tone": "长" * 501}))
    with pytest.raises(ValueError):
        StyleProfile.from_json(json.dumps({"example_dialogs": [{"q": "a", "a": "b"}] * 6}))
    with pytest.raises(ValueError):
        StyleProfile.from_json("[]")


def test_render_empty_and_full_profile():
    assert "默认风格" in StyleProfile().render()
    profile = StyleProfile(tone="轻松", expressions=("哈哈",), emoji_habit="偶尔用 😄",
                           answer_length="两三句话", avoid=("废话",), example_dialogs=(("你好", "嗨~"),))
    text = profile.render()
    for part in ("轻松", "哈哈", "偶尔用 😄", "两三句话", "废话", "嗨~"):
        assert part in text
    assert "严格遵守以上人设" in render_system_prompt("你是小助手", profile)
    assert "只回答标记为「本次提问」" in render_system_prompt("你是小助手", profile)


def test_render_system_prompt_accepts_other_rules():
    # 「只回答本次提问」只适用于请求里确实标出了「本次提问」的问答（如欢迎语、主动发言就没有这样的消息），
    # 但「不要 @、不要点名」对发给群里的每类消息都适用
    prompt = render_system_prompt("你是小助手", StyleProfile(), rules=RULES_WITHOUT_QUESTION_MARK)
    assert "只回答标记为「本次提问」" not in prompt and "本次提问" not in prompt
    assert "不要使用 @" in prompt and "提到群友" in prompt
    assert "严格遵守以上人设" in prompt and "默认风格" in prompt


def test_reply_rules_allow_emoji():
    # 两套回答规则（问答；欢迎语与主动发言）都要说明可以使用 emoji：缺了哪一套，对应场景的回复就不会出现 emoji。
    # 说明里同时写明两条约束——不要求每句都带（满屏 emoji 显得刻意）、不用 emoji 代替文字内容（否则模型可能只回一串表情）
    for rules in (REPLY_RULES, RULES_WITHOUT_QUESTION_MARK):
        assert rules.count("- 可以自然地使用 emoji") == 1
        # emoji 规则排在「不要使用 @」之后
        assert rules.index("不要使用 @") < rules.index("emoji")
        assert "不要求每句都带" in rules and "不要用 emoji 代替" in rules
    assert "emoji" in render_system_prompt("你是小助手", StyleProfile())


def test_context_roles_and_anonymization():
    context = build_context_messages(
        [msg("大家好"), msg("我是机器人", is_self=True), msg("[图片]", is_system=True),
         msg("我是乙", sender="wxid_b", name="乙")],
        anonymize=False,
    )
    assert context == [
        {"role": "user", "content": "甲: 大家好"},
        {"role": "assistant", "content": "我是机器人"},
        {"role": "user", "content": "乙: 我是乙"},
    ]
    anonymized = build_context_messages(
        [msg("大家好"), msg("我", sender="wxid_b", name="乙"), msg("又是我")], anonymize=True
    )
    assert [c["content"] for c in anonymized] == ["成员1: 大家好", "成员2: 我", "成员1: 又是我"]


def test_context_media_placeholders():
    # 图片与文件没有可读的正文，上下文里用占位符代替；角色仍按发送者区分，发言人标注与文字消息一致
    context = build_context_messages(
        [msg("", msg_type="图片"), msg("周报.pdf", msg_type="文件"), msg("", msg_type="文件"),
         msg("", msg_type="图片", is_self=True), msg("[图片]", is_system=True),
         msg("", msg_type="图片", sender="wxid_b", name="乙")],
        anonymize=False,
    )
    assert context == [
        {"role": "user", "content": "甲: [图片]"},
        {"role": "user", "content": "甲: [文件：周报.pdf]"},
        {"role": "user", "content": "甲: [文件]"},  # 取不到文件名
        {"role": "assistant", "content": "[图片]"},
        {"role": "user", "content": "乙: [图片]"},
    ]
    # 系统消息不进上下文；匿名化时媒体消息与文字消息一样用编号代替发言人
    assert [c["content"] for c in build_context_messages([msg("", msg_type="文件")], anonymize=True)] == [
        "成员1: [文件]",
    ]


def test_context_shows_a_placeholder_for_stickers():
    # 表情包消息的正文是空的（内容加密存放），上下文里用占位符代替，模型才知道群友发过表情
    context = build_context_messages([msg("", msg_type="动画表情"), msg("", msg_type="动画表情", is_self=True)],
                                     anonymize=False)
    assert context == [{"role": "user", "content": "甲: [表情包]"},
                       {"role": "assistant", "content": "[表情包]"}]
