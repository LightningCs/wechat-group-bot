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


def test_fake_adapter_can_fail_after_n_successful_sends():
    # 按次失败只数「发送成功」的次数：用于模拟分段回复发到一半失败
    adapter = FakeAdapter()
    adapter.fail_after_sends = 1
    assert adapter.send_text("1@chatroom", "第一段").ok
    assert not adapter.send_text("1@chatroom", "第二段").ok
    assert not adapter.send_text("2@chatroom", "换一个群也失败").ok  # 计数按整个接入层累计


def test_fake_adapter_records_images_and_returns_a_preset_sticker_capture():
    # 图片发送记录到 sent_images（与文字的 sent 分开）；表情包截图默认取不到，登记路径后返回它
    adapter = FakeAdapter()
    assert adapter.capture_sticker("1@chatroom") is None
    assert adapter.send_image("1@chatroom", "data/stickers/a.gif").ok
    assert adapter.sent_images == [("1@chatroom", "data/stickers/a.gif")] and adapter.sent == []
    adapter.image_send_should_fail = True
    assert not adapter.send_image("1@chatroom", "data/stickers/b.gif").ok
    adapter.captured_sticker = "data/media/sticker_1.png"
    assert adapter.capture_sticker("1@chatroom") == "data/media/sticker_1.png"
