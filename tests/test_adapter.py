import logging
import sqlite3
from types import SimpleNamespace

import pytest

from tests.helpers import msg
from wechat_group_bot.adapter import wechatauto_replica as adapter_module
from wechat_group_bot.adapter.wechatauto_replica import TIE_OVERFETCH, WechatautoReplicaAdapter
from wechat_group_bot.config import DEFAULT_MEDIA_DIR
from wechat_group_bot.models import GroupInfo


class FakeRawDb:
    """模拟 wechatauto-replica 的 WeChatDB：只提供接入层用到的方法。"""

    def __init__(self):
        # 记录每次取新消息时的 (since_seq, limit)，用来断言接入层实际向库要了多少行
        self.new_message_queries: list[tuple[int, int]] = []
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
        self.new_message_queries.append((since_seq, limit))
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


class ClosedRawDb(FakeRawDb):
    """连接已失效的库：任何查询都像 sqlite 连接被关闭后一样报错。"""

    def _raise_closed(self, *args, **kwargs):
        raise sqlite3.OperationalError("closed")

    get_groups = get_messages = get_new_messages = _raise_closed


def test_list_groups(adapter):
    assert adapter.list_groups() == [GroupInfo("1@chatroom", "测试群")]


def test_messages_after_parses_group_content(adapter):
    messages = adapter.messages_after("1@chatroom", 100, 10)
    assert [m.sort_seq for m in messages] == [200, 300]
    assert (messages[0].sender_id, messages[0].sender_name, messages[0].text) == ("wxid_a", "甲", "大家好")
    assert (messages[1].sender_id, messages[1].sender_name, messages[1].text) == ("wxid_b", "乙", "@小助手 你好")


def _raw_db_with(*sort_seqs):
    """按给定的 sort_seq 生成群消息行，用来模拟库里 sort_seq 重复（同一序号多条消息）的情况。"""
    raw = FakeRawDb()
    raw.rows = [
        {"sort_seq": seq, "sender_username": "wxid_a", "type": "文本", "create_time": 1000 + seq,
         "content": f"wxid_a:\n消息{seq}"}
        for seq in sort_seqs
    ]
    return raw


def test_messages_after_keeps_whole_tie_group_at_batch_boundary():
    # 库里的 sort_seq 可能重复；批次上限恰好切在一组重复值中间时，剩下的同号消息
    # 用「sort_seq > 游标」永远取不到。接入层应把整组重复值一次返回，后面的留给下一次调用。
    adapter = WechatautoReplicaAdapter()
    adapter._db = _raw_db_with(1, 2, 2, 3)
    assert [m.sort_seq for m in adapter.messages_after("1@chatroom", 0, 2)] == [1, 2, 2]
    # 第一次多取一行只为探测边界；发现切在重复值中间后，才用大上限重新取整组
    assert adapter._db.new_message_queries == [(0, 3), (0, TIE_OVERFETCH)]
    # 游标推进到 2 之后，下一批从 3 开始，没有消息丢失
    assert [m.sort_seq for m in adapter.messages_after("1@chatroom", 2, 2)] == [3]


def test_messages_after_returns_exactly_limit_without_boundary_tie():
    adapter = WechatautoReplicaAdapter()
    adapter._db = _raw_db_with(1, 2, 3, 4)
    # 边界两侧 sort_seq 不同：多取的那一行只用于探测，不返回
    assert [m.sort_seq for m in adapter.messages_after("1@chatroom", 0, 2)] == [1, 2]
    assert adapter._db.new_message_queries == [(0, 3)]
    # 重复值整组落在批次内部、上限没有切到它时，同样只返回 limit 条且不重新取
    adapter._db = _raw_db_with(1, 2, 2, 3, 4)
    assert [m.sort_seq for m in adapter.messages_after("1@chatroom", 0, 3)] == [1, 2, 2]
    assert adapter._db.new_message_queries == [(0, 4)]


def test_recent_messages_marks_self_and_system(adapter):
    messages = adapter.recent_messages("1@chatroom", 10)
    assert [m.sort_seq for m in messages] == [50, 100, 200, 300]
    assert messages[1].is_self
    assert messages[0].is_system and not messages[0].is_self


def _media_rows():
    """按真实库的行格式模拟媒体消息：图片的 type 是「图片」；
    文件与链接、卡片共用 type「文件/链接/卡片」，只能靠正文（appmsg XML）区分，文件名在 <title> 里。
    """
    file_xml = ('<appmsg appid="" sdkver="0"><title>周报 &amp; 总结.pdf</title><des></des><type>6</type>'
                "<appattach><totallen>1024</totallen><fileext>pdf</fileext></appattach></appmsg>")
    link_xml = "<appmsg><title>文章</title><type>5</type><url>https://example.com</url></appmsg>"
    return [
        {"sort_seq": 400, "sender_username": "wxid_b", "type": "图片", "create_time": 1004,
         "content": "[图片]", "local_id": 7, "shard": "message_0"},
        {"sort_seq": 401, "sender_username": "wxid_b", "type": "文件/链接/卡片", "create_time": 1005,
         "content": f"wxid_b:\n{file_xml}", "local_id": 8, "shard": "message_0"},
        {"sort_seq": 402, "sender_username": "wxid_b", "type": "文件/链接/卡片", "create_time": 1006,
         "content": f"wxid_b:\n{link_xml}", "local_id": 9, "shard": "message_1"},
        {"sort_seq": 403, "sender_username": "wxid_b", "type": "文本", "create_time": 1007,
         "content": "wxid_b:\n@小助手 这是什么", "local_id": 10, "shard": "message_1"},
        {"sort_seq": 404, "sender_username": "", "type": "系统消息", "create_time": 1008,
         "content": "xxx 撤回了一条消息", "local_id": 11, "shard": "message_1"},
    ]


def test_image_and_file_rows_are_media_not_system(adapter):
    # 图片与文件不再当作系统消息：下载附件要靠行标识（local_id、shard）回查，问答要靠类别找到附件
    adapter._db.rows = _media_rows()
    image, file, link, text, system = adapter.recent_messages("1@chatroom", 10)
    assert (image.msg_type, image.is_system, image.text) == ("图片", False, "")
    assert (image.local_id, image.shard) == (7, "message_0")
    # 文件正文只保留文件名；XML 里的实体（&amp;）要还原成字符
    assert (file.msg_type, file.is_system, file.text) == ("文件", False, "周报 & 总结.pdf")
    assert (file.local_id, file.shard) == (8, "message_0")
    assert (link.is_system, system.is_system) == (True, True)
    assert (text.msg_type, text.is_system, text.text) == ("文本", False, "@小助手 这是什么")


def test_file_row_is_recognized_without_a_title(adapter):
    # 取不到文件名的文件仍是文件消息（正文为空）；库直接给出「文件」类型时同样按文件处理
    adapter._db.rows = [
        {"sort_seq": 1, "sender_username": "wxid_a", "type": "文件/链接/卡片", "create_time": 1001,
         "content": "wxid_a:\n<appmsg><type>6</type></appmsg>", "local_id": 1, "shard": "message_0"},
        {"sort_seq": 2, "sender_username": "wxid_a", "type": "文件", "create_time": 1002,
         "content": "wxid_a:\n<appmsg><title>名单.txt</title><type>6</type></appmsg>",
         "local_id": 2, "shard": "message_0"},
    ]
    untitled, named = adapter.recent_messages("1@chatroom", 10)
    assert (untitled.msg_type, untitled.is_system, untitled.text) == ("文件", False, "")
    assert (named.msg_type, named.is_system, named.text) == ("文件", False, "名单.txt")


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


@pytest.mark.parametrize("call", [
    lambda a: a.list_groups(),
    lambda a: a.messages_after("1@chatroom", 0, 5),
    lambda a: a.recent_messages("1@chatroom", 5),
])
def test_db_failure_clears_cached_connection(adapter, call):
    # 连接失效后必须清掉缓存的连接（以及由它推出的自身账号、昵称表），否则之后的每次调用都复用坏连接
    adapter._db = ClosedRawDb()
    with pytest.raises(sqlite3.OperationalError, match="closed"):
        call(adapter)
    assert adapter._db is None and adapter._self_id == "" and adapter._names == {}


def test_db_failure_clears_cached_connection_then_reconnects(monkeypatch):
    class ClosedRawDbOnce(FakeRawDb):
        def get_new_messages(self, user, since_seq=0, limit=200):
            raise sqlite3.OperationalError("closed")

    created = []

    def fake_wechat_db():
        # 第一次连接拿到的是失效的库，之后恢复正常：验证清空缓存后确实会重新连接
        created.append(1)
        return ClosedRawDbOnce() if len(created) == 1 else FakeRawDb()

    monkeypatch.setattr("wechatauto.WeChatDB", fake_wechat_db)
    adapter = WechatautoReplicaAdapter()
    with pytest.raises(sqlite3.OperationalError, match="closed"):
        adapter.messages_after("1@chatroom", 0, 10)
    assert adapter._db is None
    assert [m.sort_seq for m in adapter.messages_after("1@chatroom", 0, 10)] == [50, 100, 200, 300]
    assert len(created) == 2


def test_send_reports_db_failure_without_falling_back_to_group_id(adapter):
    # 解析群名时数据库故障：不能退回用群 ID 盲发（库按名称搜索会话，可能发到错误的会话），直接报告失败
    adapter._db = ClosedRawDb()
    sent_to = []
    adapter._quick_send = lambda text, who: sent_to.append(who) or SimpleNamespace(is_success=True)
    result = adapter.send_text("1@chatroom", "hi")
    assert not result.ok and "closed" in result.error
    assert sent_to == [] and adapter._db is None


def test_duplicate_group_name_blocks_sending(caplog):
    # 多个群同名时，库按名称搜索会话无法确定目标群：宁可发送失败，也不能冒发错群的风险
    raw = FakeRawDb()
    raw.get_groups = lambda: [
        {"username": "1@chatroom", "name": "测试群"},
        {"username": "2@chatroom", "name": "测试群"},
    ]
    adapter = WechatautoReplicaAdapter()
    adapter._db, adapter._self_id = raw, "wxid_me"
    sent_to = []
    adapter._quick_send = lambda text, who: sent_to.append(who) or SimpleNamespace(is_success=True)
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.adapter"):
        result = adapter.send_text("1@chatroom", "hi")
    assert not result.ok and "群名重复" in result.error
    assert sent_to == []
    assert "[adapter] duplicate_group_name group_id=1@chatroom name=测试群" in caplog.text


@pytest.mark.parametrize("self_info", [{}, None, {"username": ""}])
def test_empty_self_id_fails_fast(monkeypatch, self_info):
    # 识别不到当前登录账号时 _self_id 会是空串，之后无法把自己的消息与群友的区分开：
    # 机器人会把刚发出去的回复当成群友的新消息。宁可连接失败，也不能带着空账号继续运行
    class LoggedOutRawDb(FakeRawDb):
        def get_self_info(self):
            return self_info

    monkeypatch.setattr("wechatauto.WeChatDB", LoggedOutRawDb)
    adapter = WechatautoReplicaAdapter()
    with pytest.raises(RuntimeError, match="无法识别当前登录的微信账号"):
        adapter.list_groups()
    assert adapter._db is None
    assert adapter.check() == (False, "RuntimeError: 无法识别当前登录的微信账号")


def test_pinned_account_sends_through_its_own_window(adapter, monkeypatch):
    # 多个微信同时登录时：按账号找到对应进程，再通过该进程的主窗口发送，而不是库自动选择的窗口
    adapter._account = "wxid_me_14e2"
    adapter._db.wxid = "wxid_me"
    monkeypatch.setattr(WechatautoReplicaAdapter, "_weixin_pids", staticmethod(lambda: [11, 22]))
    monkeypatch.setattr(adapter_module, "_extract_account_wxid",
                        lambda pid: {11: "wxid_other", 22: "wxid_me"}.get(pid, ""))
    monkeypatch.setattr(WechatautoReplicaAdapter, "_main_hwnd_of_pid",
                        staticmethod(lambda pid: {22: 4321}.get(pid)))
    sent = []

    class FakeGui:
        def __init__(self, hwnd):
            self.hwnd = hwnd

        def send_msg(self, text, who):
            sent.append((self.hwnd, who, text))
            return SimpleNamespace(is_success=True)

    adapter._gui_factory = FakeGui
    assert adapter.send_text("1@chatroom", "hi").ok
    assert sent == [(4321, "测试群", "hi")]


def test_pinned_account_without_window_fails(adapter, monkeypatch):
    # 找不到账号对应的微信窗口时明确失败，不退回到库自动选择的窗口（那可能是别的账号）
    adapter._account = "wxid_me_14e2"
    monkeypatch.setattr(WechatautoReplicaAdapter, "_weixin_pids", staticmethod(lambda: [11]))
    monkeypatch.setattr(adapter_module, "_extract_account_wxid", lambda pid: "wxid_other")
    result = adapter.send_text("1@chatroom", "hi")
    assert not result.ok and "微信主窗口" in result.error


@pytest.fixture
def media(monkeypatch):
    """用假的下载器替换真实库的 MediaDownloader。

    calls 记录每次下载的参数；paths 指定某个 (类别, local_id) 的结果：路径表示下载成功，
    没登记表示本机没有这份文件（库返回 None），登记为异常则模拟库在下载时抛出异常。
    """
    state = SimpleNamespace(calls=[], paths={})

    class FakeMediaDownloader:
        def __init__(self, db, save_dir=None, **kwargs):
            pass

        def _download(self, kind, user, local_id, save_dir, *rest):
            state.calls.append((kind, user, local_id, save_dir, *rest))
            result = state.paths.get((kind, local_id))
            if isinstance(result, Exception):
                raise result
            return result

        def download_image(self, user, local_id, save_dir=None, aes_key=None, xor_key=None, tier=None, shard=None):
            return self._download("image", user, local_id, save_dir, tier, shard)

        def download_file(self, user, local_id, save_dir=None, shard=None):
            return self._download("file", user, local_id, save_dir, shard)

    monkeypatch.setattr(adapter_module, "_load_media_downloader", lambda: FakeMediaDownloader)
    return state


def test_media_downloads_address_the_message_by_row_identity(adapter, media):
    # 下载要靠 (群 ID, local_id, shard) 回查原消息：local_id 在不同分片之间会重复，所以必须把 shard 一起传给库；
    # 下载目录取自 storage.media_dir
    adapter._media_dir = "data/media"
    image = msg("", msg_type="图片", local_id=7, shard="message_0")
    file = msg("周报.pdf", msg_type="文件", local_id=7, shard="message_1")
    media.paths = {("image", 7): "data/media/1@chatroom_7_h.jpg", ("file", 7): "data/media/abc/1@chatroom_7_周报.pdf"}
    assert adapter.download_image(image) == "data/media/1@chatroom_7_h.jpg"
    assert adapter.download_file(file) == "data/media/abc/1@chatroom_7_周报.pdf"
    # 图片按「本机有什么就用什么」取档（原图 > 压缩版 > 缩略图）
    assert media.calls == [("image", "1@chatroom", 7, "data/media", "best", "message_0"),
                           ("file", "1@chatroom", 7, "data/media", "message_1")]


def test_media_download_without_shard_passes_none(adapter, media):
    # 库的 shard 参数默认是 None：消息行没有分片信息时按 None 传，而不是空串
    adapter.download_image(msg("", msg_type="图片", local_id=3))
    assert media.calls == [("image", "1@chatroom", 3, "data/media", "best", None)]


def test_media_dir_default_has_a_single_definition():
    # 下载目录的默认值只在配置模块里定义一份，接入层引用的是同一个对象：
    # 两处各写一份字符串，改了其中一处就会悄悄不一致
    assert DEFAULT_MEDIA_DIR == "data/media"
    assert adapter_module.DEFAULT_MEDIA_DIR is DEFAULT_MEDIA_DIR
    assert WechatautoReplicaAdapter()._media_dir is DEFAULT_MEDIA_DIR


def test_media_download_failure_returns_none(adapter, media, caplog):
    # 下载失败（库抛出异常）不能让问答流程中断：返回 None 并留下带业务键的日志（异常只有接入层看得到）
    media.paths = {("image", 7): RuntimeError("图片密钥不存在")}  # local_id 为 8 的文件没有登记
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.adapter"):
        assert adapter.download_image(msg("", msg_type="图片", local_id=7, shard="message_0")) is None
        assert adapter.download_file(msg("周报.pdf", msg_type="文件", local_id=8)) is None
    assert "[adapter] media_download_failed kind=image group_id=1@chatroom local_id=7 shard=message_0" in caplog.text
    assert "图片密钥不存在" in caplog.text
    # 本机没有这份文件（库返回 None）时同样返回 None。这种情况由问答层记录一次 attachment_unavailable，
    # 接入层不再重复记录同一条日志
    assert "media_unavailable" not in caplog.text
    # 下载失败的原因在媒体文件本身，与数据库连接是否有效无关：不清空缓存的连接
    assert adapter._db is not None
