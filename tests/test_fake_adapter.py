"""假接入层自身的行为测试：后续任务的测试都依赖它，先保证它本身是正确的。"""
from tests.helpers import msg
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.models import GroupInfo


def test_fake_adapter_behaviour():
    adapter = FakeAdapter()
    adapter.add(msg("三", seq=3), msg("一", seq=1), msg("二", seq=2))
    assert adapter.list_groups() == [GroupInfo("1@chatroom", "群1@chatroom")]
    assert [m.sort_seq for m in adapter.recent_messages("1@chatroom", 2)] == [2, 3]
    assert [m.sort_seq for m in adapter.messages_after("1@chatroom", 1, 10)] == [2, 3]
    assert adapter.recent_messages("1@chatroom", 0) == []
    assert adapter.send_text("1@chatroom", "hi").ok
    assert adapter.sent == [("1@chatroom", "hi")]
    adapter.send_should_fail = True
    assert not adapter.send_text("1@chatroom", "again").ok
