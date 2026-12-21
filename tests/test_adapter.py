import logging
from types import SimpleNamespace

import pytest

from wechat_group_bot.adapter.wechatauto_replica import WechatautoReplicaAdapter
from wechat_group_bot.models import GroupInfo


class FakeRawDb:
    """模拟 wechatauto-replica 的 WeChatDB：只提供接入层用到的方法。"""

    def __init__(self):
        self.rows = [
            {"sort_seq": 300, "sender_username": "wxid_b", "type": "文本", "create_time": 1003,
             "content": "wxid_b:\n@小助手 你好"},
            {"sort_seq": 200, "sender_username": "", "type": "文本", "create_time": 1002,
             "content": "wxid_a:\n大家好"},
            {"sort_seq": 100, "sender_username": "wxid_me", "type": "文本", "create_time": 1001,
             "content": "wxid_me:\n我是机器人"},
            {"sort_seq": 50, "sender_username": "", "type": "系统", "create_time": 1000,
             "content": "xxx 加入了群聊"},
        ]

    def get_self_info(self):
        return {"username": "wxid_me", "nick_name": "我"}

    def get_groups(self):
        return [{"username": "1@chatroom", "name": "测试群", "owner": "x", "member_count": 3, "members": []}]

    def get_new_messages(self, user, since_seq=0, limit=200):
        # 与真实库一致：按 sort_seq 升序返回
        rows = sorted((r for r in self.rows if r["sort_seq"] > since_seq), key=lambda r: r["sort_seq"])
        return rows[:limit]

    def get_messages(self, user, limit=20, offset=0):
        return sorted(self.rows, key=lambda r: -r["sort_seq"])[offset:offset + limit]

    def get_nickname(self, username):
        return {"wxid_a": "甲", "wxid_b": "乙"}.get(username, "")


@pytest.fixture
def adapter():
    instance = WechatautoReplicaAdapter()
    instance._db = FakeRawDb()
    instance._self_id = "wxid_me"
    return instance


def test_list_groups(adapter):
    assert adapter.list_groups() == [GroupInfo("1@chatroom", "测试群")]


def test_messages_after_parses_group_content(adapter):
    messages = adapter.messages_after("1@chatroom", 100, 10)
    assert [m.sort_seq for m in messages] == [200, 300]
    assert (messages[0].sender_id, messages[0].sender_name, messages[0].text) == ("wxid_a", "甲", "大家好")
    assert (messages[1].sender_id, messages[1].sender_name, messages[1].text) == ("wxid_b", "乙", "@小助手 你好")


def test_recent_messages_marks_self_and_system(adapter):
    messages = adapter.recent_messages("1@chatroom", 10)
    assert [m.sort_seq for m in messages] == [50, 100, 200, 300]
    assert messages[1].is_self
    assert messages[0].is_system and not messages[0].is_self


def test_send_failure_is_reported(adapter):
    def raise_error(text, who):
        raise RuntimeError("窗口未找到")

    adapter._quick_send = raise_error
    result = adapter.send_text("1@chatroom", "hi")
    assert not result.ok and "窗口未找到" in result.error
    adapter._quick_send = lambda text, who: SimpleNamespace(is_success=False, message="发送校验失败")
    result = adapter.send_text("1@chatroom", "hi")
    assert not result.ok and "发送校验失败" in result.error


def test_send_targets_group_name(adapter):
    sent_to = []
    adapter._quick_send = lambda text, who: sent_to.append(who) or SimpleNamespace(is_success=True)
    assert adapter.send_text("1@chatroom", "hi").ok
    assert sent_to == ["测试群"]


def test_nickname_lookup_failure_degrades_with_warning(adapter, caplog):
    # 取不到昵称时消息照常解析（退回显示 wxid），并留下可检索的告警日志
    def raise_nickname(username):
        raise RuntimeError("昵称查询失败")

    adapter._db.get_nickname = raise_nickname
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.adapter"):
        message = adapter.recent_messages("1@chatroom", 1)[0]
    assert message.sender_id == "wxid_b" and message.sender_name == ""
    assert "nickname_lookup_failed" in caplog.text
