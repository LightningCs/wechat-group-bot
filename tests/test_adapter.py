import logging
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tests.helpers import msg
from wechat_group_bot.adapter import wechatauto_replica as adapter_module
from wechat_group_bot.adapter.wechatauto_replica import TIE_OVERFETCH, WechatautoReplicaAdapter
from wechat_group_bot.agent import qa as qa_module
from wechat_group_bot.config import DEFAULT_MEDIA_DIR
from wechat_group_bot.models import STICKER_MSG, GroupInfo
from wechat_group_bot.utils import images as images_module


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


def test_quote_reply_rows_are_text_and_record_the_quoted_type(adapter):
    # 引用回复在库里与链接、卡片同属「文件/链接/卡片」，靠 appmsg 的 type=57 区分：
    # 正文是 <title> 里回复的那句话；<refermsg><type> 记下被引用消息的原始类型（47 = 表情包）
    quote_sticker = ('<msg><appmsg appid="" sdkver="0"><title>你看得到奶龙表情包吗</title><type>57</type>'
                     '<refermsg><content>&lt;msg&gt;&lt;emoji md5="x"/&gt;&lt;/msg&gt;</content>'
                     "<type>47</type><fromusr>wxid_b</fromusr></refermsg></appmsg></msg>")
    quote_text = '<appmsg><title>你说得对</title><type>57</type><refermsg><type>1</type></refermsg></appmsg>'
    adapter._db.rows = [
        {"sort_seq": 1, "sender_username": "wxid_b", "type": "文件/链接/卡片", "create_time": 1001,
         "content": f"wxid_b:\n{quote_sticker}", "local_id": 3, "shard": "message_0"},
        {"sort_seq": 2, "sender_username": "wxid_b", "type": "文件/链接/卡片", "create_time": 1002,
         "content": f"wxid_b:\n{quote_text}", "local_id": 4, "shard": "message_0"},
    ]
    sticker_quote, text_quote = adapter.recent_messages("1@chatroom", 10)
    assert (sticker_quote.msg_type, sticker_quote.is_system, sticker_quote.text,
            sticker_quote.quoted_type) == ("文本", False, "你看得到奶龙表情包吗", "47")
    assert (text_quote.msg_type, text_quote.is_system, text_quote.text,
            text_quote.quoted_type) == ("文本", False, "你说得对", "1")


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


def test_image_suffixes_have_a_single_definition():
    # 「哪些后缀算图片」只定义一份（utils/images.py）：接入层用它判断文件能否作为图片消息发送，
    # 问答层用它判断下载的附件能否交给模型。两处各写一份的话，改了其中一处就会悄悄不一致
    assert images_module.IMAGE_SUFFIXES == frozenset({".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"})
    assert adapter_module.IMAGE_SUFFIXES is images_module.IMAGE_SUFFIXES
    assert qa_module.IMAGE_SUFFIXES is images_module.IMAGE_SUFFIXES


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


# ---- 表情包 ----

def test_sticker_rows_are_recognized_as_sticker_messages(adapter):
    # 库把表情包消息标成「动画表情」，正文只是占位符：归一成单独的一类（正文置空），
    # 既不是系统消息（提问附带表情包截图时要能找到它），也不当作图片（它的文件取不出来，下载不到）
    adapter._db.rows = [
        {"sort_seq": 1, "sender_username": "wxid_a", "type": "动画表情", "create_time": 1001,
         "content": "wxid_a:\n<msg><emoji md5=\"abc\" /></msg>", "local_id": 1, "shard": "message_0"},
        {"sort_seq": 2, "sender_username": "wxid_b", "type": "动画表情", "create_time": 1002,
         "content": "", "local_id": 2, "shard": "message_0"},
    ]
    first, second = adapter.recent_messages("1@chatroom", 10)
    assert (first.msg_type, first.is_system, first.text) == (STICKER_MSG, False, "")
    assert (second.msg_type, second.sender_name) == (STICKER_MSG, "乙")


class FakeImageGui:
    """替身 WeChatGUI：记录收到的参数，不接触微信窗口。sent 记录 (句柄, 会话名, 图片路径)。"""

    def __init__(self, hwnd, sent=None, image_ok=True):
        self.hwnd = hwnd
        self.sent = sent if sent is not None else []
        self.image_ok = image_ok

    def send_image(self, path, who):
        self.sent.append((self.hwnd, who, path))
        return SimpleNamespace(is_success=self.image_ok, message="" if self.image_ok else "图片发送失败")


def _image(tmp_path, name="smile.gif") -> str:
    path = tmp_path / name
    Image.new("RGB", (4, 4)).save(path)
    return str(path)


def test_send_image_goes_through_the_pinned_account_window(adapter, monkeypatch, tmp_path):
    # 与发送文字一样：按账号找到对应进程，通过该进程的主窗口发送图片；群 ID 解析成群名后交给库
    adapter._account = "wxid_me_14e2"
    adapter._db.wxid = "wxid_me"
    monkeypatch.setattr(WechatautoReplicaAdapter, "_weixin_pids", staticmethod(lambda: [11, 22]))
    monkeypatch.setattr(adapter_module, "_extract_account_wxid",
                        lambda pid: {11: "wxid_other", 22: "wxid_me"}.get(pid, ""))
    monkeypatch.setattr(WechatautoReplicaAdapter, "_main_hwnd_of_pid",
                        staticmethod(lambda pid: {22: 4321}.get(pid)))
    sent = []
    adapter._gui_factory = lambda hwnd: FakeImageGui(hwnd, sent)
    path = _image(tmp_path)
    assert adapter.send_image("1@chatroom", path).ok
    assert sent == [(4321, "测试群", path)]


class FakeUiaEditGui(FakeImageGui):
    """带界面自动化通道的替身：uia_edit 为 None 表示取不到输入框控件。"""

    def __init__(self, hwnd, sent=None, uia_edit=object(), paste_ok=True):
        super().__init__(hwnd, sent)
        self.uia_edit = uia_edit
        self.paste_ok = paste_ok
        self.pasted = []
        self.opened = []
        self._uia = SimpleNamespace(open_chat=lambda who: self.opened.append(who) or True)

    def ensure_visible(self):
        return True

    def _get_uia(self):
        return self._uia

    def _uia_edit_control(self):
        return self.uia_edit

    def _paste_attachment_and_send_uia(self, edit, path):
        self.pasted.append((self.hwnd, path))
        return self.paste_ok


def _pin_account(adapter, monkeypatch):
    adapter._account = "wxid_me_14e2"
    adapter._db.wxid = "wxid_me"
    monkeypatch.setattr(WechatautoReplicaAdapter, "_weixin_pids", staticmethod(lambda: [11, 22]))
    monkeypatch.setattr(adapter_module, "_extract_account_wxid",
                        lambda pid: {11: "wxid_other", 22: "wxid_me"}.get(pid, ""))
    monkeypatch.setattr(WechatautoReplicaAdapter, "_main_hwnd_of_pid",
                        staticmethod(lambda pid: {22: 4321}.get(pid)))


def test_send_image_prefers_the_uia_paste_path_without_screenshot(adapter, monkeypatch, tmp_path):
    # 微信窗口在副屏时，库的 send_image 入口靠截图探测输入框会失败；
    # 这里直接通过界面自动化控件粘贴，不再调用库的 send_image
    _pin_account(adapter, monkeypatch)
    sent, gui_holder = [], {}

    def make_gui(hwnd):
        gui_holder["gui"] = FakeUiaEditGui(hwnd, sent)
        return gui_holder["gui"]

    adapter._gui_factory = make_gui
    path = _image(tmp_path)
    assert adapter.send_image("1@chatroom", path).ok
    gui = gui_holder["gui"]
    assert gui.opened == ["测试群"] and gui.pasted == [(4321, path)]
    assert sent == []  # 没有走库的 send_image


def test_send_image_falls_back_to_the_library_when_uia_input_is_unavailable(adapter, monkeypatch, tmp_path):
    # 取不到输入框控件（界面自动化不可用）时，退回库的默认发送方式
    _pin_account(adapter, monkeypatch)
    sent = []
    adapter._gui_factory = lambda hwnd: FakeUiaEditGui(hwnd, sent, uia_edit=None)
    path = _image(tmp_path)
    assert adapter.send_image("1@chatroom", path).ok
    assert sent == [(4321, "测试群", path)]


def test_send_image_reports_a_failed_uia_paste(adapter, monkeypatch, tmp_path, caplog):
    _pin_account(adapter, monkeypatch)
    sent = []
    adapter._gui_factory = lambda hwnd: FakeUiaEditGui(hwnd, sent, paste_ok=False)
    result = adapter.send_image("1@chatroom", _image(tmp_path))
    assert not result.ok and "未检测到草稿" in result.error
    assert sent == []


def test_send_image_without_a_pinned_account_uses_the_library_default_window(adapter, tmp_path):
    # 没有指定账号（单开场景）时，由库自己选择微信主窗口：句柄传 None，库会按窗口标题去找
    sent = []
    adapter._gui_factory = lambda hwnd: FakeImageGui(hwnd, sent)
    assert adapter.send_image("1@chatroom", _image(tmp_path)).ok
    assert [hwnd for hwnd, _, _ in sent] == [None]


def test_pinned_account_without_window_cannot_send_images(adapter, monkeypatch, tmp_path):
    # 找不到账号对应的微信窗口时明确失败，不退回到库自动选择的窗口（那可能是别的账号）
    adapter._account = "wxid_me_14e2"
    monkeypatch.setattr(WechatautoReplicaAdapter, "_weixin_pids", staticmethod(lambda: [11]))
    monkeypatch.setattr(adapter_module, "_extract_account_wxid", lambda pid: "wxid_other")
    sent = []
    adapter._gui_factory = lambda hwnd: FakeImageGui(hwnd, sent)
    result = adapter.send_image("1@chatroom", _image(tmp_path))
    assert not result.ok and "微信主窗口" in result.error and sent == []


def test_send_image_refuses_duplicate_group_names(caplog, tmp_path):
    # 同名的群不止一个时无法保证打开的是目标群：与发送文字一样拒绝发送图片
    raw = FakeRawDb()
    raw.get_groups = lambda: [
        {"username": "1@chatroom", "name": "测试群"},
        {"username": "2@chatroom", "name": "测试群"},
    ]
    adapter = WechatautoReplicaAdapter()
    adapter._db, adapter._self_id = raw, "wxid_me"
    sent = []
    adapter._gui_factory = lambda hwnd: FakeImageGui(hwnd, sent)
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.adapter"):
        result = adapter.send_image("1@chatroom", _image(tmp_path))
    assert not result.ok and "群名重复" in result.error and sent == []
    assert "[adapter] duplicate_group_name group_id=1@chatroom name=测试群" in caplog.text


def test_send_image_rejects_missing_and_non_image_files(adapter, tmp_path, caplog):
    # 文件不存在或不是图片时不去操作微信窗口：库只认这几种图片后缀，其他文件粘贴进去也发不成图片消息
    sent = []
    adapter._gui_factory = lambda hwnd: FakeImageGui(hwnd, sent)
    notes = tmp_path / "notes.txt"
    notes.write_text("hello", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.adapter"):
        missing = adapter.send_image("1@chatroom", str(tmp_path / "gone.png"))
        not_image = adapter.send_image("1@chatroom", str(notes))
    assert not missing.ok and "不存在" in missing.error
    assert not not_image.ok and "不是图片" in not_image.error
    assert sent == []
    assert "[adapter] image_file_missing group_id=1@chatroom path=" in caplog.text
    assert "[adapter] image_not_an_image group_id=1@chatroom path=" in caplog.text


def test_send_image_reports_failures_of_the_library(adapter, tmp_path, caplog):
    # 库报告发送失败时，把原因带回去；库抛出异常（如操作窗口失败）同样报告失败并记录日志
    adapter._gui_factory = lambda hwnd: FakeImageGui(hwnd, image_ok=False)
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.adapter"):
        result = adapter.send_image("1@chatroom", _image(tmp_path))
    assert not result.ok and "图片发送失败" in result.error
    assert "[adapter] image_send_failed group_id=1@chatroom" in caplog.text

    def raise_window_error(hwnd):
        raise RuntimeError("窗口未找到")

    adapter._gui_factory = raise_window_error
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.adapter"):
        result = adapter.send_image("1@chatroom", _image(tmp_path))
    assert not result.ok and "窗口未找到" in result.error
    assert "error=RuntimeError" in caplog.text


def test_send_image_reports_db_failure_without_sending(adapter, tmp_path):
    # 解析群名时数据库故障：不盲发图片
    adapter._db = ClosedRawDb()
    sent = []
    adapter._gui_factory = lambda hwnd: FakeImageGui(hwnd, sent)
    result = adapter.send_image("1@chatroom", _image(tmp_path))
    assert not result.ok and "closed" in result.error
    assert sent == [] and adapter._db is None


class FakeStickerUia:
    """替身 UIA 引擎：记录打开过的会话、查找谓词与回滚动作；found 指定找到的消息行，None 表示没找到。"""

    def __init__(self, found):
        self.found = found
        self.opened: list[str] = []
        self.predicate = None
        self.match_last = None
        self.max_scrolls = None
        self.scrolled_to_bottom = 0

    def ensure_window(self):
        return True

    def current_chat(self):
        return "别的群"

    def open_chat(self, who):
        self.opened.append(who)
        return True

    def find_in_message_list(self, predicate, match_last=False, max_scrolls=40):
        self.predicate, self.match_last, self.max_scrolls = predicate, match_last, max_scrolls
        return self.found

    def scroll_message_list_to_bottom(self):
        self.scrolled_to_bottom += 1
        return True


class FakeStickerGui(FakeImageGui):
    """能截图的替身 WeChatGUI：uia 指定 UIA 引擎（None 表示 UIA 不可用），grabbed 记录截图区域，
    screen 是「屏幕画面」，截图时原样返回（接入层按消息行的矩形裁出表情）。"""

    def __init__(self, hwnd, uia, grabbed, grab_error=None, screen=None):
        super().__init__(hwnd)
        self.uia = uia
        self.grabbed = grabbed
        self.grab_error = grab_error
        self.screen = screen if screen is not None else _sticker_row()

    def _get_uia(self):
        return self.uia

    def _grab_screen(self, box):
        if self.grab_error is not None:
            raise self.grab_error
        self.grabbed.append(box)
        return self.screen


RECT = SimpleNamespace(left=10, top=20, right=110, bottom=120)
# UIA 引擎找到的一条「动画表情」消息行：(控件类名, 控件名称, 行的屏幕矩形)
STICKER_ROW = ("mmui::ChatBubbleItemView", "动画表情", RECT)

# 合成的消息行截图里各部分的颜色：头像（蓝）、昵称文字（灰）、表情本身（红）、聊天气泡周围的空白
AVATAR_COLOR = (30, 120, 220)
NICKNAME_COLOR = (150, 150, 150)
STICKER_COLOR = (240, 40, 40)
BLANK_COLOR = (250, 250, 250)


def _sticker_row(with_nickname: bool = True, sticker_color=STICKER_COLOR) -> Image.Image:
    """模拟一行「动画表情」消息的整行截图：左侧头像，头像右边一行灰色的昵称文字，表情本身在昵称下方。

    昵称文字用几段灰色短横代替。with_nickname 为 False 时表情紧贴行的顶部（例如单聊里不显示昵称）。
    """
    row = Image.new("RGB", (600, 160), BLANK_COLOR)
    row.paste(Image.new("RGB", (40, 40), AVATAR_COLOR), (10, 10))
    if with_nickname:
        for x in range(62, 150, 6):
            row.paste(Image.new("RGB", (4, 12), NICKNAME_COLOR), (x, 14))
    top = 46 if with_nickname else 10
    row.paste(Image.new("RGB", (110, 110), sticker_color), (60, top))
    return row


def _capture_adapter(monkeypatch, tmp_path, uia, grabbed, recognize=True, grab_error=None, screen=None):
    """打开识别开关、绑定账号窗口的接入层；截图保存在临时目录下的 media 里。

    截图前接入层会先等会话渲染稳定（0.6 秒），单元测试里把这段等待去掉。screen 指定替身截到的画面。
    """
    monkeypatch.setattr(adapter_module, "_STICKER_SETTLE_SECONDS", 0)
    adapter = WechatautoReplicaAdapter(account="wxid_me_14e2", media_dir=str(tmp_path / "media"),
                                      recognize_received=recognize)
    adapter._db, adapter._self_id = FakeRawDb(), "wxid_me"
    adapter._account_main_hwnd = lambda: 4321
    adapter._gui_factory = lambda hwnd: FakeStickerGui(hwnd, uia, grabbed, grab_error, screen)
    return adapter


def test_capture_sticker_is_off_by_default(monkeypatch, tmp_path):
    # 识别收到的表情包是实验性功能，默认关闭：关闭时直接返回 None，不碰微信窗口
    grabbed: list = []
    uia = FakeStickerUia(RECT)
    # recognize_received 取默认值（False）
    adapter = _capture_adapter(monkeypatch, tmp_path, uia, grabbed, recognize=False)
    assert adapter.capture_sticker("1@chatroom") is None
    assert grabbed == [] and uia.opened == []


def test_capture_sticker_crops_the_row_to_the_sticker_itself(monkeypatch, tmp_path, caplog):
    # 打开该群会话 → 在可视区里找到最靠下一条「动画表情」消息行 → 按它的屏幕矩形截图 → 从整行截图里裁出表情本身
    # （去掉发送者的头像与昵称，它们与问题无关，也不该交给模型）→ 保存到 media_dir，返回文件路径
    uia = FakeStickerUia(("mmui::ChatBubbleItemView", "动画表情", RECT))
    grabbed: list = []
    adapter = _capture_adapter(monkeypatch, tmp_path, uia, grabbed)
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.adapter"):
        path = adapter.capture_sticker("1@chatroom")
    assert path is not None
    assert path.startswith(str(tmp_path / "media")) and re.fullmatch(r"sticker_\d+\.png", Path(path).name)
    assert uia.opened == ["测试群"]  # 当前打开的是别的群，所以先打开目标群
    assert uia.match_last is True
    # 只在消息列表当前的可视区里找，不向历史消息翻页：翻页之后列表停在旧消息上，之后发出去的消息用户看不到
    assert uia.max_scrolls == 0
    # 谓词只认「动画表情」消息行：截的就是它
    assert uia.predicate("mmui::ChatBubbleItemView", "动画表情") is True
    assert uia.predicate("mmui::ChatBubbleItemView", "你好") is False
    assert uia.predicate("mmui::ChatItemView", "动画表情") is True
    # 截图区域就是消息行的屏幕矩形
    assert grabbed == [(RECT.left, RECT.top, RECT.right, RECT.bottom)]
    # 查找不翻页，消息列表没有被翻动，也就不需要再滚回底部
    assert uia.scrolled_to_bottom == 0
    saved = Image.open(path)
    # 裁出来的只有表情本身（四周留几像素空白）：头像的蓝色和昵称的灰色都不在里面
    assert saved.size[0] > 110 and saved.size[1] > 110
    assert {color for _, color in saved.getcolors(1 << 16)} == {STICKER_COLOR, BLANK_COLOR}
    assert "[adapter] sticker_captured group_id=1@chatroom path=" in caplog.text


def test_capture_sticker_keeps_a_sticker_that_has_no_nickname_above_it(monkeypatch, tmp_path):
    # 行的顶部就是表情本身（上面没有昵称）时不能把它当成文字行裁掉
    grabbed: list = []
    adapter = _capture_adapter(monkeypatch, tmp_path, FakeStickerUia(STICKER_ROW), grabbed,
                               screen=_sticker_row(with_nickname=False))
    saved = Image.open(adapter.capture_sticker("1@chatroom"))
    # 表情占 110×110，加上四周留白（各 4 像素，受行高限制）
    assert saved.size == (118, 118)
    assert saved.getpixel((55, 55)) == STICKER_COLOR


def test_capture_sticker_ignores_a_sticker_whose_top_line_is_dark_text(monkeypatch, tmp_path):
    # 文字类表情的第一行是深色文字：它不是灰色的昵称，裁剪时必须保留
    row = Image.new("RGB", (600, 160), BLANK_COLOR)
    row.paste(Image.new("RGB", (40, 40), AVATAR_COLOR), (10, 10))
    row.paste(Image.new("RGB", (4, 12), (20, 20, 20)), (62, 14))   # 表情的第一行文字（深色）
    row.paste(Image.new("RGB", (110, 80), STICKER_COLOR), (60, 46))
    grabbed: list = []
    adapter = _capture_adapter(monkeypatch, tmp_path, FakeStickerUia(STICKER_ROW), grabbed, screen=row)
    saved = Image.open(adapter.capture_sticker("1@chatroom"))
    # 从第一行文字到表情底部：第 14 到 125 行，加上下各 4 像素的留白；左右是表情的列加留白
    assert saved.size == (118, 120)
    assert (20, 20, 20) in {color for _, color in saved.getcolors(1 << 16)}


@pytest.mark.parametrize("screen, reason", [
    # 锁屏时截到的可能是整块黑屏；深色模式下整行都是深色背景。两种情况都定位不到表情
    (Image.new("RGB", (600, 160), (0, 0, 0)), "截图全黑或背景不是浅色"),
    (Image.new("RGB", (600, 160), (30, 30, 30)), "截图全黑或背景不是浅色"),
    # 行里只剩头像和昵称（表情不在这一行里）：裁出来的内容太小，不是表情
    (_sticker_row().crop((0, 0, 600, 30)), "过小"),
    # 裁出来的是一整块黑色：不是正常的表情画面（如锁屏）
    (_sticker_row(sticker_color=(0, 0, 0)), "截图全黑或背景不是浅色"),
])
def test_capture_sticker_rejects_a_capture_that_is_not_a_usable_sticker(monkeypatch, tmp_path, caplog, screen, reason):
    # 截到了画面但内容不可用（全黑、太小）时不保存、返回 None 并记录原因：宁可只回答文字，也不把无意义的截图交给模型
    grabbed: list = []
    adapter = _capture_adapter(monkeypatch, tmp_path, FakeStickerUia(STICKER_ROW), grabbed, screen=screen)
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.adapter"):
        assert adapter.capture_sticker("1@chatroom") is None
    assert "[adapter] sticker_capture_failed group_id=1@chatroom" in caplog.text and reason in caplog.text
    assert not (tmp_path / "media").exists() or list((tmp_path / "media").glob("sticker_*.png")) == []


@pytest.mark.parametrize("uia, grab_error, reason", [
    (None, None, "UIA 不可用"),                                    # UIA 引擎不可用
    (FakeStickerUia(None), None, "没有找到"),                       # 可视区里没有表情包消息
    (FakeStickerUia(("mmui::ChatBubbleItemView", "动画表情", RECT)), RuntimeError("屏幕锁定"), "屏幕锁定"),  # 截图失败
])
def test_capture_sticker_returns_none_when_a_step_fails(monkeypatch, tmp_path, caplog, uia, grab_error, reason):
    # 任何一步失败都返回 None 并记录原因：问答层据此照常只回答文字问题
    grabbed_boxes: list = []
    adapter = _capture_adapter(monkeypatch, tmp_path, uia, grabbed_boxes, grab_error=grab_error)
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.adapter"):
        assert adapter.capture_sticker("1@chatroom") is None
    assert "[adapter] sticker_capture_failed group_id=1@chatroom" in caplog.text and reason in caplog.text
    if uia is not None:
        # 可视区里没有表情时也不翻动消息列表
        assert uia.max_scrolls == 0 and uia.scrolled_to_bottom == 0
    assert grabbed_boxes == []


def test_capture_sticker_fails_when_the_chat_cannot_be_opened(monkeypatch, tmp_path, caplog):
    uia = FakeStickerUia(RECT)
    uia.open_chat = lambda who: False
    adapter = _capture_adapter(monkeypatch, tmp_path, uia, [])
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.adapter"):
        assert adapter.capture_sticker("1@chatroom") is None
    assert "无法打开会话" in caplog.text


def test_capture_sticker_fails_on_duplicate_group_names(monkeypatch, tmp_path, caplog):
    # 同名的群无法唯一定位：不截图
    raw = FakeRawDBWithDuplicateNames()
    uia = FakeStickerUia(RECT)
    adapter = _capture_adapter(monkeypatch, tmp_path, uia, [])
    adapter._db = raw
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.adapter"):
        assert adapter.capture_sticker("1@chatroom") is None
    assert "duplicate_group_name" in caplog.text and uia.opened == []


def _capture_with_clock(monkeypatch, tmp_path, uia, clock):
    """让接入层按给定的假时钟读取当前时间（截图的截止时间按它比较）；返回打开识别开关的接入层。"""
    monkeypatch.setattr(adapter_module, "time", SimpleNamespace(time=lambda: clock[0], sleep=lambda seconds: None))
    grabbed: list = []
    return _capture_adapter(monkeypatch, tmp_path, uia, grabbed)


def test_capture_sticker_gives_up_when_the_deadline_has_already_passed(monkeypatch, tmp_path, caplog):
    # 截图有截止时间：还没开始就已经超过时直接放弃——不打开会话、不查找消息、不截图
    clock = [1001.0]
    uia = FakeStickerUia(STICKER_ROW)
    adapter = _capture_with_clock(monkeypatch, tmp_path, uia, clock)
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.adapter"):
        assert adapter.capture_sticker("1@chatroom", deadline=1000.0) is None
    assert "[adapter] sticker_capture_timeout group_id=1@chatroom step=before_open_chat" in caplog.text
    assert uia.opened == [] and uia.predicate is None and uia.scrolled_to_bottom == 0


def test_capture_sticker_gives_up_between_steps_when_the_deadline_passes(monkeypatch, tmp_path, caplog):
    # 截图分几步操作微信窗口，每一步都可能卡住：每一步之后都检查截止时间，超过就不再做后面的步骤
    clock = [1000.0]
    uia = FakeStickerUia(STICKER_ROW)
    grabbed: list = []
    adapter = _capture_with_clock(monkeypatch, tmp_path, uia, clock)

    # 打开会话之后超时：不再查找消息行
    original_open = uia.open_chat

    def slow_open_chat(who):
        clock[0] += 1.0  # 模拟打开会话花了 1 秒，超过了截止时间（0.5 秒后）
        return True

    uia.open_chat = slow_open_chat
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.adapter"):
        assert adapter.capture_sticker("1@chatroom", deadline=1000.5) is None
    assert "[adapter] sticker_capture_timeout group_id=1@chatroom step=open_chat" in caplog.text
    assert uia.predicate is None and grabbed == []
    uia.open_chat = original_open  # 第二次只让「查找消息行」变慢

    # 查找消息行之后超时：不再截图
    clock[0] = 1000.0
    original_find = uia.find_in_message_list

    def slow_find(predicate, match_last=False, max_scrolls=40):
        clock[0] += 1.0
        return original_find(predicate, match_last, max_scrolls)

    uia.find_in_message_list = slow_find
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.adapter"):
        assert adapter.capture_sticker("1@chatroom", deadline=1000.5) is None
    assert "[adapter] sticker_capture_timeout group_id=1@chatroom step=find_in_message_list" in caplog.text
    assert grabbed == []  # 找到了消息行也不截图


def test_capture_sticker_without_a_deadline_is_not_limited(monkeypatch, tmp_path):
    # 不传截止时间时不做时间限制（与之前的行为一致）
    clock = [1000.0]
    uia = FakeStickerUia(STICKER_ROW)
    grabbed: list = []
    adapter = _capture_with_clock(monkeypatch, tmp_path, uia, clock)

    def slow_open_chat(who):
        clock[0] = 5000.0  # 模拟打开会话花了很久
        return True

    uia.open_chat = slow_open_chat
    assert adapter.capture_sticker("1@chatroom") is not None
class FakeRawDBWithDuplicateNames(FakeRawDb):
    def get_groups(self):
        return [{"username": "1@chatroom", "name": "测试群"}, {"username": "2@chatroom", "name": "测试群"}]
