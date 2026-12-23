import logging
from datetime import datetime
from types import SimpleNamespace

import pytest

from tests.helpers import TEST_NOW, FakeLLM, OrderedAdapter, index_stickers, msg, png_bytes, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.chatter import (
    CONVERSATION_ANSWERED, CONVERSATION_LLM_FAILED, CONVERSATION_SEND_FAILED, CONVERSATION_SKIPPED_DESKTOP,
    CONVERSATION_SKIPPED_QUIET, CONVERSATION_SKIPPED_RATE_LIMIT, ChatterService)
from wechat_group_bot.agent.qa import STICKER_ONLY_ANSWER
from wechat_group_bot.agent.stickers import StickerLibrary

GROUP = "1@chatroom"


def _local_ts(hour, minute=0, second=0):
    return datetime(2026, 12, 21, hour, minute, second).timestamp()


def _make_env(tmp_path, db, adapter=None, llm=None, sleep=lambda s: None, reply_limiter=None, **overrides):
    """按给定配置组装对话窗口服务：时钟由测试推进，默认的接入层与模型都是假实现。"""
    cfg = write_config(tmp_path, **overrides)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = llm or FakeLLM("窗口回复")
    service = ChatterService(db, adapter, llm, cfg, clock=lambda: clock[0], sleep=sleep,
                             reply_limiter=reply_limiter)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, service=service, db=db)


def _statuses(db):
    return [row[0] for row in db._conn.execute("SELECT status FROM qa_log ORDER BY id")]


def _qa_rows(db):
    return [tuple(row) for row in db._conn.execute(
        "SELECT asker_name, question, answer, style_version, status FROM qa_log ORDER BY id")]


def test_converse_prompt_keeps_the_rule_for_marked_messages(tmp_path, db):
    # 对话窗口内的回复会把要回复的那条消息标为「本次提问」（上下文里还有别人的发言），
    # 「只回答带标记的那一条」在这里仍然适用，规则保留
    env = _make_env(tmp_path, db, llm=FakeLLM("回复"))
    env.service.converse(msg("在吗", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5)
    system_prompt = env.llm.calls[0][0]
    assert "只回答标记为「本次提问」" in system_prompt
    assert "不要使用 @" in system_prompt


def test_converse_replies_without_mention_and_records_the_reply(tmp_path, db):
    env = _make_env(tmp_path, db, llm=FakeLLM("窗口回复", "窗口回复"))
    message = msg("那家店几点关门", seq=7)
    assert env.service.converse(message, [msg("在聊", seq=6)], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.sent == [(GROUP, "窗口回复")]
    # 提示词的组装与问答相同：人设、风格档案、群聊上下文，以及标出来的要回复的那条消息
    system_prompt, messages = env.llm.calls[0]
    assert "你是小助手" in system_prompt
    assert messages == [{"role": "user", "content": "甲: 在聊"},
                        {"role": "user", "content": "【本次提问】那家店几点关门"}]
    assert _qa_rows(db)[-1] == ("甲", "那家店几点关门", "窗口回复", 0, CONVERSATION_ANSWERED)
    assert env.service.converse(msg("谢谢", seq=8), [], TEST_NOW + 6) == CONVERSATION_ANSWERED
    assert len(env.adapter.sent) == 2


def test_converse_reads_a_nearby_sticker_screenshot(tmp_path, db):
    # 对话窗口内的消息也能看到紧挨着的表情包：与问答一样，截图随问题交给模型
    env = _make_env(tmp_path, db, llm=FakeLLM("窗口回复"), stickers={"recognize_received": True})
    sticker_path = tmp_path / "sticker_1.png"
    sticker_path.write_bytes(png_bytes())
    env.adapter.captured_sticker = str(sticker_path)
    sticker = msg("", seq=6, msg_type="动画表情")
    assert env.service.converse(msg("你是乐子吗", seq=7), [sticker], TEST_NOW + 5) == CONVERSATION_ANSWERED
    content = env.llm.calls[0][1][-1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "【本次提问】你是乐子吗"}
    assert content[1]["text"].startswith("提问之前")
    assert content[2]["type"] == "image_url"
    assert env.adapter.sent[-1] == (GROUP, "窗口回复")


def test_each_consecutive_reply_extends_the_conversation_window(tmp_path, db):
    # 对话窗口随每一条回复续期：回复完之后再等满 listen_seconds 秒才结束，不再按窗口打开的时刻计时
    env = _make_env(tmp_path, db, llm=FakeLLM("回复一"))
    env.service.open_window(GROUP, TEST_NOW)
    assert env.service.in_window(GROUP, TEST_NOW + 59) is True
    assert env.service.in_window(GROUP, TEST_NOW + 60) is False
    env.clock[0] = TEST_NOW + 50
    assert env.service.converse(msg("还在吗", seq=2), [], env.clock[0]) == CONVERSATION_ANSWERED
    # 从这条回复（TEST_NOW+50）起再续 60 秒：直到 TEST_NOW+110 才结束
    assert env.service.in_window(GROUP, TEST_NOW + 109) is True
    assert env.service.in_window(GROUP, TEST_NOW + 110) is False
    # 没有发出去的回复不续期
    env.clock[0] = TEST_NOW + 80
    env.llm.error = RuntimeError("模型不可用")
    assert env.service.converse(msg("嗯？", seq=3), [], env.clock[0]) == CONVERSATION_LLM_FAILED
    assert env.service.in_window(GROUP, TEST_NOW + 110) is False


def test_converse_reads_the_sticker_it_quotes(tmp_path, db):
    # 引用一条表情包问「你看得到吗」：问题本身就指向那条表情包，即使上下文里没有它也要截图
    env = _make_env(tmp_path, db, llm=FakeLLM("看得到"), stickers={"recognize_received": True})
    sticker_path = tmp_path / "sticker_1.png"
    sticker_path.write_bytes(png_bytes())
    env.adapter.captured_sticker = str(sticker_path)
    quote = msg("你看得到奶龙表情包吗", seq=7, msg_type="文本", quoted_type="47")
    assert env.service.converse(quote, [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    content = env.llm.calls[0][1][-1]["content"]
    assert content[0] == {"type": "text", "text": "【本次提问】你看得到奶龙表情包吗"}
    assert content[2]["type"] == "image_url"


def test_converse_never_mentions_anyone_even_when_mention_asker_is_enabled(tmp_path, db):
    # 对话窗口内的回复不需要 @：即使打开了 qa.mention_asker（它只用于问答），或模型自己在开头 @ 了人，
    # 发出去的回复也不以 @ 开头；去掉之后没有内容的回复不发送，记为生成失败
    env = _make_env(tmp_path, db, llm=FakeLLM("@甲 回复", "回复", "@乙"), qa={"mention_asker": True})
    assert env.service.converse(msg("在吗", seq=7), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("谢谢", seq=8), [], TEST_NOW + 6) == CONVERSATION_ANSWERED
    assert env.adapter.sent[-2:] == [(GROUP, "回复"), (GROUP, "回复")]
    assert _qa_rows(db)[-1][:3] == ("甲", "谢谢", "回复")
    assert env.service.converse(msg("还在吗", seq=9), [], TEST_NOW + 7) == CONVERSATION_LLM_FAILED
    assert env.adapter.sent[-1] == (GROUP, "回复")


def test_window_replies_have_no_per_window_cap(tmp_path, db):
    # 对话窗口内没有「最多回复 N 条」的上限：窗口还在（每条回复都会续期）就一直回复
    env = _make_env(tmp_path, db, llm=FakeLLM(*[f"回复{i}" for i in range(12)]),
                    limit={"min_interval_seconds": [0, 0], "per_group_hourly": 50})
    env.service.open_window(GROUP, TEST_NOW)
    for i in range(12):
        env.clock[0] = TEST_NOW + i
        assert env.service.converse(msg(f"消息{i}", seq=2 + i), [], env.clock[0]) == CONVERSATION_ANSWERED
    assert len(env.adapter.sent) == 12
    assert env.service.in_window(GROUP, TEST_NOW + 11 + 59) is True
    assert env.service.in_window(GROUP, TEST_NOW + 11 + 60) is False


def test_window_replies_count_against_the_qa_hourly_cap(tmp_path, db):
    # 窗口内回复计入问答的每小时额度（limit.per_group_hourly）：额度用尽后记为限流跳过，也不再调用模型
    env = _make_env(tmp_path, db, llm=FakeLLM("回复一"),
                    limit={"min_interval_seconds": [0, 0], "per_group_hourly": 1})
    assert env.service.converse(msg("一", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("二", seq=3), [], TEST_NOW + 6) == CONVERSATION_SKIPPED_RATE_LIMIT
    assert len(env.llm.calls) == 1 and len(env.adapter.sent) == 1
    assert _statuses(db) == [CONVERSATION_ANSWERED, CONVERSATION_SKIPPED_RATE_LIMIT]


def test_converse_records_desktop_skip_status(tmp_path, db):
    # 熄屏/锁屏等满时效仍未恢复：对话窗口内的回复记为 conversation_skipped_desktop（跳过而不是发送故障）
    env = _make_env(tmp_path, db, llm=FakeLLM("回复"))
    env.service._reply_sender.send_reply = lambda *a, **k: "desktop_unavailable"
    assert env.service.converse(msg("在吗", seq=2), [], TEST_NOW + 5) == CONVERSATION_SKIPPED_DESKTOP
    assert _statuses(db) == [CONVERSATION_SKIPPED_DESKTOP]


def test_window_replies_are_not_bound_by_the_qa_per_minute_cap(tmp_path, db):
    # 窗口内回复不受问答的每分钟上限约束：每分钟 1 条的问答节奏会把窗口里的连续回复全部挡住
    env = _make_env(tmp_path, db, llm=FakeLLM("回复一", "回复二", "回复三"),
                    limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 1,
                           "per_group_hourly": 5})
    assert env.service.converse(msg("一", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("二", seq=3), [], TEST_NOW + 6) == CONVERSATION_ANSWERED
    assert env.service.converse(msg("三", seq=4), [], TEST_NOW + 7) == CONVERSATION_ANSWERED
    assert len(env.adapter.sent) == 3
    # 窗口内回复计入的是问答限流器：随后一分钟内的问答提问照常受每分钟上限约束（窗口内回复已占用了这 1 条）
    assert env.service._reply_limiter.check(GROUP, TEST_NOW + 8) == (False, "per_minute")


def test_window_reply_waits_the_reply_gap_not_the_qa_send_interval(tmp_path, db):
    # 窗口内回复与问答共用限流器，但发送前的等待取 chatter.reply_gap_seconds：
    # 问答的随机发送间隔（默认 20–60 秒）会让跟进回复拖到对话窗口结束之后才发出
    waited = []
    env = _make_env(tmp_path, db, llm=FakeLLM("回复"), sleep=waited.append,
                    chatter={"reply_gap_seconds": 8}, limit={"min_interval_seconds": [20, 60]})
    assert env.service.converse(msg("在吗", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert waited == [8]


def test_converse_failure_statuses(tmp_path, db, caplog):
    env = _make_env(tmp_path, db, llm=FakeLLM("回复", "回复"))
    env.llm.error = RuntimeError("网关不可用")
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.chatter"):
        assert env.service.converse(msg("在吗", seq=2), [], TEST_NOW + 5) == CONVERSATION_LLM_FAILED
    assert "[chatter] conversation_llm_failed group_id=1@chatroom sort_seq=2" in caplog.text
    assert "网关不可用" in caplog.text
    env.llm.error = None
    # 发送失败（接入层返回失败或抛出异常）不能让异常冒到主循环：记为失败
    env.adapter.send_should_fail = True
    assert env.service.converse(msg("在吗", seq=3), [], TEST_NOW + 6) == CONVERSATION_SEND_FAILED

    def raise_window_error(group_id, text):
        raise RuntimeError("窗口未找到")

    env.adapter.send_text = raise_window_error
    assert env.service.converse(msg("在吗", seq=4), [], TEST_NOW + 7) == CONVERSATION_SEND_FAILED
    assert _statuses(db) == [CONVERSATION_LLM_FAILED, CONVERSATION_SEND_FAILED, CONVERSATION_SEND_FAILED]


def test_converse_is_skipped_when_quiet_hours_begin_before_sending(tmp_path, db):
    def advance(seconds):
        env.clock[0] += seconds

    env = _make_env(tmp_path, db, llm=FakeLLM("回复"), sleep=advance,
                    chatter={"reply_gap_seconds": 60, "listen_seconds": 600})
    env.clock[0] = _local_ts(22, 59, 30)
    assert env.service.converse(msg("晚安", seq=2), [], env.clock[0]) == CONVERSATION_SKIPPED_QUIET
    assert env.adapter.sent == []


def test_open_window_opens_a_window_and_never_shortens_an_existing_one(tmp_path, db):
    # 问答回复、关键词回复发出之后会打开对话窗口：从 now 起持续 listen_seconds
    env = _make_env(tmp_path, db)
    env.service.open_window(GROUP, TEST_NOW)
    assert env.service.in_window(GROUP, TEST_NOW + 59) is True
    assert env.service.in_window(GROUP, TEST_NOW + 60) is False
    # 这个群已有的窗口截止得更晚：只延长、不缩短
    env.db.set_setting(f"chatter_window_end_{GROUP}", str(TEST_NOW + 300))
    env.service.open_window(GROUP, TEST_NOW + 10)
    assert env.service.in_window(GROUP, TEST_NOW + 299) is True
    assert env.service.in_window(GROUP, TEST_NOW + 300) is False
    # 免打扰时段内不开窗口
    env.service.open_window(GROUP, _local_ts(23, 30))
    assert env.db.get_setting(f"chatter_window_end_{GROUP}") == str(TEST_NOW + 300)


def test_window_can_be_turned_off(tmp_path, db):
    env = _make_env(tmp_path, db, chatter={"enabled": False})
    env.service.open_window(GROUP, TEST_NOW)
    assert env.service.in_window(GROUP, TEST_NOW) is False
    # 关闭后即使留有还没结束的对话窗口，也不再回复
    env.db.set_setting(f"chatter_window_end_{GROUP}", str(TEST_NOW + 60))
    assert env.service.in_window(GROUP, TEST_NOW) is False


def test_converse_records_are_not_evolution_samples(tmp_path, db):
    env = _make_env(tmp_path, db, llm=FakeLLM("回复"))
    assert env.service.converse(msg("在吗", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    # 窗口内回复不进入风格进化的问答样本：进化的依据只有「已回答」的问答和群聊样本
    assert env.db.recent_qa(10) == []
    assert env.db.count_answered_qa_since(0) == 0
    # 窗口内回复计入问答的每小时额度：重启恢复问答限流时会从这些发送记录里把它算回来
    assert env.db.recent_send_times(0) == [(GROUP, TEST_NOW)]


# ---- 表情包 ----

def _make_sticker_env(tmp_path, db, adapter=None, llm=None, **overrides):
    """接入表情包库的对话窗口服务；库里预先登记了 a.png、b.gif、c.png 三张表情（编号 1、2、3）。"""
    cfg = write_config(tmp_path, stickers={"dir": str(tmp_path / "stickers"), **overrides.pop("stickers", {})},
                       **overrides)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = llm or FakeLLM("窗口回复")
    library = StickerLibrary(db, llm, cfg)
    service = ChatterService(db, adapter, llm, cfg, clock=lambda: clock[0], sleep=lambda s: None, stickers=library)
    paths = index_stickers(tmp_path, db, "a.png", "b.gif", "c.png")
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, service=service, db=db, paths=paths)


def test_converse_sends_requested_stickers_after_the_reply(tmp_path, db):
    # 对话窗口内的回复与问答一样：去掉表情请求行，先发文字、再发表情，合起来只计一次限流
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("好嘞\n[表情: 2]"))
    assert env.service.converse(msg("来个表情", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.events == [("text", "好嘞"), ("image", env.paths[2])]
    assert _qa_rows(db)[-1] == ("甲", "来个表情", "好嘞", 0, CONVERSATION_ANSWERED)
    assert "2：表情2（标签2）" in env.llm.calls[0][0]


def test_converse_sticker_only_reply(tmp_path, db):
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("[表情: 1]"))
    assert env.service.converse(msg("来个表情", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.events == [("image", env.paths[1])]
    assert _qa_rows(db)[-1] == ("甲", "来个表情", STICKER_ONLY_ANSWER, 0, CONVERSATION_ANSWERED)


def test_converse_whose_only_sticker_cannot_be_sent_fails(tmp_path, db):
    # 对话窗口内的回复只有表情请求，而这张表情发不出去：记为发送失败
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("[表情: 99]"))
    assert env.service.converse(msg("来个表情", seq=2), [msg("在聊", seq=1)], TEST_NOW + 5) == CONVERSATION_SEND_FAILED
    assert env.adapter.events == []
    assert _qa_rows(db)[-1] == ("甲", "来个表情", STICKER_ONLY_ANSWER, 0, CONVERSATION_SEND_FAILED)


def test_the_sticker_catalog_is_fetched_once_per_reply(tmp_path, db, monkeypatch):
    # 窗口内回复为「组装系统提示词」「解析回复里的表情请求」两处用到表情清单：每次回复只向表情包库取一次清单
    env = _make_sticker_env(tmp_path, db, adapter=OrderedAdapter(), llm=FakeLLM("好嘞\n[表情: 2]"))
    fetched = []
    catalog = env.service._reply_sender._stickers.catalog
    monkeypatch.setattr(env.service._reply_sender._stickers, "catalog", lambda: fetched.append(1) or catalog())
    assert env.service.converse(msg("来个表情", seq=2), [], TEST_NOW + 5) == CONVERSATION_ANSWERED
    assert env.adapter.events == [("text", "好嘞"), ("image", env.paths[2])]
    assert len(fetched) == 1
