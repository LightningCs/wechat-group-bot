import json

import pytest

from tests.helpers import msg
from wechat_group_bot.agent.persona import StyleProfile, build_context_messages, render_system_prompt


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
