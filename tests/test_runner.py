import logging
import queue
import threading
import _thread
from datetime import datetime
from types import SimpleNamespace

import pytest

from tests.helpers import TEST_NOW, FakeLLM, index_stickers, msg, png_bytes, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.chatter import IMAGE_ONLY_QUESTION, STICKER_ONLY_QUESTION, ChatterService
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.qa import EMPTY_QUESTION_TEXT, AnswerService
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.agent.welcome import WelcomeService
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.runner import MessageListener, Runner

KEYWORD_RULES = [
    {"id": "r1", "match": {"type": "contains", "pattern": "故障"}, "groups": ["all"],
     "reply": {"type": "text", "text": "正在处理"}},
]


class RecordingEvolver(Evolver):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_calls: list[float] = []

    def should_run(self, now):
        # 主循环测试只验证手动触发的进化；按 cron 自动触发的进化会消耗 FakeLLM 的预设回复，干扰问答断言
        forced = float(self._db.get_setting("evolve_force_at", "0") or 0)
        if forced > float(self._db.get_setting("last_evolve_at", "0") or 0):
            return True, "manual"
        return False, ""

    def run(self, now):
        self.run_calls.append(now)
        return super().run(now)


def make_env(tmp_path, db, keywords=KEYWORD_RULES, adapter=None, with_welcome=False, with_chatter=False,
             llm=None, with_stickers=False, **overrides):
    sections = {"keywords": keywords, **overrides}
    if with_stickers:
        sections["stickers"] = {"dir": str(tmp_path / "stickers")}
    cfg = write_config(tmp_path, **sections)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = llm or FakeLLM("回答")
    limiter = RateLimiter(cfg, randrange=lambda lo, hi: 0)
    # 表情包库只在命令行入口处组装：主循环靠它定期扫描表情包目录
    stickers = StickerLibrary(db, llm, cfg) if with_stickers else None
    # 与命令行入口一致：问答服务与活跃服务共用这一个表情包库（同一份索引与清单）
    qa = AnswerService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=lambda s: None,
                       stickers=stickers)
    evolver = RecordingEvolver(db, llm, cfg)
    # 欢迎服务与问答服务共用同一个限流器：欢迎语和回答的发送额度才会计在一起
    welcome = (WelcomeService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=lambda s: None)
               if with_welcome else None)
    # 对话窗口服务与问答共用同一个限流器与模型：窗口内回复计入问答的每小时额度，并与问答按顺序消耗预设回复
    chatter = (ChatterService(db, adapter, llm, cfg, clock=lambda: clock[0], sleep=lambda s: None,
                              stickers=stickers, reply_limiter=limiter)
               if with_chatter else None)
    runner = Runner(cfg, db, adapter, qa, evolver, limiter, clock=lambda: clock[0],
                    welcome=welcome, chatter=chatter, stickers=stickers)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, qa=qa, welcome=welcome,
                           chatter=chatter, stickers=stickers,
                           evolver=evolver, runner=runner, db=db)


def test_first_run_skips_history_and_cursor_advances(tmp_path, db):
    env = make_env(tmp_path, db)
    env.adapter.add(msg("旧消息1", seq=1), msg("旧消息2", seq=2))
    env.runner.startup()
    assert db.get_cursor("1@chatroom") == 2
    assert env.runner.tick() == 0
    env.adapter.add(msg("@小助手 你好", seq=3))
    assert env.runner.tick() == 1
    assert db.get_cursor("1@chatroom") == 3
    assert len(env.adapter.sent) == 1
    assert env.runner.tick() == 0
    assert len(env.adapter.sent) == 1


def test_startup_restores_rate_limit_state(tmp_path, db):
    # 重启后每分钟/每小时上限照常生效：最近一小时内发过的回复要从发送记录里恢复成限流计数
    db.add_qa("1@chatroom", "甲", "问", "答", 0, "answered", now=TEST_NOW - 10)
    env = make_env(tmp_path, db)
    env.runner.startup()
    assert env.qa.check_rate_limit("1@chatroom", TEST_NOW) == (False, "per_minute")
    assert env.qa.check_rate_limit("2@chatroom", TEST_NOW) == (True, "")


def test_messages_beyond_batch_size_are_read_next_tick(tmp_path, db):
    env = make_env(tmp_path, db, poll={"batch_size": 2})
    env.runner.startup()
    env.adapter.add(msg("一", seq=1), msg("二", seq=2), msg("三", seq=3))
    assert env.runner.tick() == 2
    assert db.get_cursor("1@chatroom") == 2
    assert env.runner.tick() == 1
    assert db.get_cursor("1@chatroom") == 3
    assert db.count_chat_samples_since(0) == 3


def test_routes_sample_keyword_and_question(tmp_path, db):
    # 同一轮里先后回复两条，放宽每分钟上限以免第二条被限流；限流本身在 test_qa.py 里验证
    env = make_env(tmp_path, db, limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 10})
    env.runner.startup()
    env.adapter.add(msg("吃了吗", seq=1), msg("服务器故障", seq=2), msg("@小助手 怎么回事", seq=3))
    assert env.runner.tick() == 3
    assert env.adapter.sent == [("1@chatroom", "正在处理"), ("1@chatroom", "回答")]
    assert db.count_chat_samples_since(0) == 1
    # 冷却期内同一规则再次命中，不重复回复
    env.adapter.add(msg("又故障了", seq=4))
    env.runner.tick()
    assert len(env.adapter.sent) == 2


def test_keyword_replies_obey_rate_limit(tmp_path, db):
    # 不同规则连续命中时，关键词回复同样受「每群每分钟 1 条」约束
    env = make_env(tmp_path, db, keywords=[
        {"id": "r1", "match": {"type": "contains", "pattern": "故障"}, "groups": ["all"],
         "reply": {"type": "text", "text": "A"}},
        {"id": "r2", "match": {"type": "contains", "pattern": "紧急"}, "groups": ["all"],
         "reply": {"type": "text", "text": "B"}},
    ])
    env.runner.startup()
    env.adapter.add(msg("故障", seq=1), msg("紧急", seq=2))
    assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "A")]


def test_keyword_hit_is_marked_replied_only_when_the_reply_was_sent(tmp_path, db):
    # 只有真正发进群里的回复才算「已回复」并开启冷却：发送失败的回复不标记，
    # 否则一次没发出去的回复会让这条规则在冷却期内对之后的命中全部沉默
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.adapter.send_should_fail = True
    env.adapter.add(msg("服务器故障", seq=1))
    env.runner.tick()
    assert db.last_keyword_reply_time("1@chatroom", "r1") is None
    assert db._conn.execute("SELECT COUNT(*) FROM keyword_hit WHERE replied = 1").fetchone()[0] == 0
    env.adapter.send_should_fail = False
    env.adapter.add(msg("服务器故障", seq=2))
    env.runner.tick()
    assert db.last_keyword_reply_time("1@chatroom", "r1") == TEST_NOW
    assert env.adapter.sent == [("1@chatroom", "正在处理")] * 2


def test_stale_keyword_hit_is_skipped(tmp_path, db, caplog):
    # 关键词命中与问答一样受 qa.max_question_age_minutes 限制：停机期间积压的旧消息即使命中规则，
    # 也只记日志，不回复、不写命中记录；同一规则的新消息照常回复，不受旧消息影响
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.adapter.add(msg("服务器故障", seq=1, msg_time=TEST_NOW - 11 * 60), msg("服务器故障", seq=2))
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.runner"):
        assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "正在处理")]
    assert db._conn.execute("SELECT COUNT(*) FROM keyword_hit").fetchone()[0] == 1
    assert "[runner] keyword_stale group_id=1@chatroom rule_id=r1" in caplog.text


def test_failed_send_is_not_replayed(tmp_path, db):
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.adapter.send_should_fail = True
    env.adapter.add(msg("@小助手 一", seq=1))
    env.runner.tick()
    assert db.get_cursor("1@chatroom") == 1
    assert db.count_answered_qa_since(0) == 0
    env.adapter.send_should_fail = False
    assert env.runner.tick() == 0
    assert len(env.adapter.sent) == 1


def test_evolution_runs_after_tick_when_requested(tmp_path, db):
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.evolver.request_run(env.clock[0])
    env.runner.tick()
    assert env.evolver.run_calls == [env.clock[0]]


def test_failing_message_does_not_stall_the_loop(tmp_path, db):
    # 某条消息处理时抛异常：游标照常前进，下一轮不会再次处理它，也不影响后面的消息
    env = make_env(tmp_path, db)
    env.runner.startup()

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    env.qa.answer = boom
    env.adapter.add(msg("@小助手 一", seq=1), msg("普通消息", seq=2))
    assert env.runner.tick() == 2
    assert db.get_cursor("1@chatroom") == 2
    assert db.count_chat_samples_since(0) == 1
    assert env.runner.tick() == 0


def test_cursor_advances_before_handling(tmp_path, db):
    # 开始处理一条消息时游标必须已经在它身上：处理途中进程崩溃，重启后这条消息不会被重复处理
    # （正在处理的那条可能得不到回复，这是「宁可漏答一条，也不重复回复」的代价）
    env = make_env(tmp_path, db)
    env.runner.startup()
    cursor_when_handling = []

    def boom(message, *args, **kwargs):
        cursor_when_handling.append(db.get_cursor(message.group_id))
        raise RuntimeError("boom")

    env.qa.answer = boom
    env.adapter.add(msg("@小助手 一", seq=1), msg("@小助手 二", seq=2))
    assert env.runner.tick() == 2
    assert cursor_when_handling == [1, 2]


def test_media_messages_are_context_only(tmp_path, db):
    # 图片与文件不写群聊样本（风格进化不学习它们），但会出现在之后的问答上下文里
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.adapter.add(msg("", seq=1, msg_type="图片"), msg("周报.pdf", seq=2, msg_type="文件"),
                    msg("吃了吗", seq=3))
    assert env.runner.tick() == 3
    assert db.count_chat_samples_since(0) == 1  # 只有那条文字消息
    env.adapter.add(msg("@小助手 图里是什么", seq=4))
    env.runner.tick()
    assert env.llm.calls[0][1][:2] == [{"role": "user", "content": "甲: [图片]"},
                                       {"role": "user", "content": "甲: [文件：周报.pdf]"}]
    assert env.adapter.sent == [("1@chatroom", "回答")]


def test_failing_group_does_not_block_other_groups(tmp_path, db, caplog):
    # 某个群轮询出错（如数据库故障）时，其余群照常处理，进化检查也照常执行
    class FlakyAdapter(FakeAdapter):
        def messages_after(self, group_id, after_sort_seq, limit):
            if group_id == "1@chatroom":
                raise RuntimeError("数据库已关闭")
            return super().messages_after(group_id, after_sort_seq, limit)

    env = make_env(tmp_path, db, groups=["1@chatroom", "2@chatroom"], adapter=FlakyAdapter())
    env.runner.startup()
    env.adapter.add(msg("@小助手 你好", group="2@chatroom"))
    evolve_checks = []
    env.evolver.should_run = lambda now: evolve_checks.append(now) or (False, "")
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.runner"):
        assert env.runner.tick() == 1
    assert env.adapter.sent == [("2@chatroom", "回答")]
    assert "[runner] poll_failed group_id=1@chatroom" in caplog.text
    assert evolve_checks == [env.clock[0]]


# ---- 新成员欢迎 ----

def _join_notice(seq, group="1@chatroom", msg_time=TEST_NOW - 10):
    """一条入群通知：系统消息，没有发送者，正文里带有「加入了群聊」。"""
    return msg('"甲"邀请"乙"加入了群聊', seq=seq, group=group, is_system=True, sender="", name="",
               msg_time=msg_time)


def test_join_notice_is_welcomed_when_welcome_service_is_wired(tmp_path, db):
    env = make_env(tmp_path, db, with_welcome=True)
    env.runner.startup()
    env.adapter.add(msg("大家好", seq=1), _join_notice(seq=2))
    assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "回答")]
    assert db.get_cursor("1@chatroom") == 2
    # 入群通知只触发欢迎：既不写群聊样本，欢迎记录也不算已回答的问答
    assert db.count_chat_samples_since(0) == 1
    assert db.count_answered_qa_since(0) == 0
    assert [row[0] for row in db._conn.execute("SELECT status FROM qa_log")] == ["welcome_sent"]


def test_stale_join_notice_is_not_welcomed(tmp_path, db):
    # 停机期间积压的入群通知在重启后不再补发欢迎
    env = make_env(tmp_path, db, with_welcome=True)
    env.runner.startup()
    env.adapter.add(_join_notice(seq=1, msg_time=TEST_NOW - 900))
    assert env.runner.tick() == 1
    assert env.adapter.sent == []
    assert db._conn.execute("SELECT COUNT(*) FROM qa_log").fetchone()[0] == 0


def test_join_notice_is_ignored_without_welcome_service(tmp_path, db):
    # 没有接入欢迎服务（构造参数取默认值 None）时，入群通知和其他系统消息一样只推进游标
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.adapter.add(_join_notice(seq=1))
    assert env.runner.tick() == 1
    assert db.get_cursor("1@chatroom") == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert db.count_chat_samples_since(0) == 0
    assert db._conn.execute("SELECT COUNT(*) FROM qa_log").fetchone()[0] == 0


def test_welcome_and_answers_share_the_rate_limit(tmp_path, db):
    # 欢迎语与问答共用限流：一条回答发出去后的一分钟内，入群通知也发不出欢迎语（也不为此调用模型）
    env = make_env(tmp_path, db, with_welcome=True)
    env.runner.startup()
    env.adapter.add(msg("@小助手 你好", seq=1), _join_notice(seq=2))
    assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "回答")]
    assert len(env.llm.calls) == 1
    assert [row[0] for row in db._conn.execute("SELECT status FROM qa_log")] == [
        "answered", "welcome_skipped_rate_limit"]


# ---- 对话窗口（group_reply_mode=window） ----

def _statuses(db):
    return [row[0] for row in db._conn.execute("SELECT status FROM qa_log ORDER BY id")]


def test_messages_inside_the_conversation_window_are_answered_without_mention(tmp_path, db):
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答", "回复一", "回复二", "回复三"))
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "回答")]
    # 回答之后打开 60 秒对话窗口：窗口内的普通消息不需要 @ 也会得到回复
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("楼下那家怎么样", seq=2))
    assert env.runner.tick() == 1
    assert env.adapter.sent[-1] == ("1@chatroom", "回复一")
    # 窗口内的普通消息照常写入群聊样本；窗口内回复不计入已回答的问答（只有最初那条 @ 提问算）
    assert db.count_answered_qa_since(0) == 1
    assert _statuses(db)[-1] == "conversation_answered"
    env.clock[0] = TEST_NOW + 20
    env.adapter.add(msg("贵吗", seq=3))
    assert env.runner.tick() == 1
    assert env.adapter.sent[-1] == ("1@chatroom", "回复二")
    # 窗口随最后一条回复（TEST_NOW+20）续期到 TEST_NOW+80：到 TEST_NOW+60 仍在窗口内，普通消息照常回复
    env.clock[0] = TEST_NOW + 60
    env.adapter.add(msg("那家贵吗", seq=4))
    assert env.runner.tick() == 1
    assert env.adapter.sent[-1] == ("1@chatroom", "回复三")
    # 回复后续到 TEST_NOW+120；静默满 listen_seconds 后恢复为只响应 @，普通消息只写入群聊样本
    env.clock[0] = TEST_NOW + 120
    env.adapter.add(msg("那走吧", seq=5), msg("没人理我", seq=6))
    assert env.runner.tick() == 2
    assert len(env.adapter.sent) == 4 and len(env.llm.calls) == 4
    assert db.count_chat_samples_since(0) == 5
    assert _statuses(db) == ["answered"] + ["conversation_answered"] * 3


def test_window_replies_have_no_cap_inside_the_window(tmp_path, db):
    # 对话窗口内不再限制最多回复几条：只要窗口还在（每条回复都会续期），就一直回复
    env = make_env(tmp_path, db, with_chatter=True,
                   llm=FakeLLM("回答", *(f"回复{i}" for i in range(6))),
                   limit={"min_interval_seconds": [0, 0], "per_group_hourly": 50})
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    env.runner.tick()
    for i in range(6):
        env.clock[0] = TEST_NOW + 10 + i * 5
        env.adapter.add(msg(f"追问{i + 1}", seq=2 + i))
        assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "回答")] + [("1@chatroom", f"回复{i}") for i in range(6)]
    assert len(env.llm.calls) == 7
    assert db.count_chat_samples_since(0) == 6


def test_quote_reply_to_a_sticker_inside_the_window_sees_the_sticker(tmp_path, db):
    # 线上复现：群里发了一张表情包 → 被 @ 回答（打开对话窗口）→ 引用这张表情包问「你看得到吗」（没有 @）
    # 引用消息应被当成一句话得到回复，并把那条表情包的截图随问题交给模型
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("在的", "看得到"),
                   stickers={"dir": str(tmp_path / "stickers"), "recognize_received": True})
    sticker_path = tmp_path / "sticker_1.png"
    sticker_path.write_bytes(png_bytes())
    env.adapter.captured_sticker = str(sticker_path)
    env.runner.startup()
    env.adapter.add(msg("", seq=1, msg_type="动画表情"), msg("@小助手 在干嘛", seq=2))
    assert env.runner.tick() == 2
    assert _statuses(db)[-1] == "answered"
    env.adapter.add(msg("你看得到奶龙表情包吗", seq=3, msg_type="文本", quoted_type="47"))
    assert env.runner.tick() == 1
    assert env.adapter.sent[-1] == ("1@chatroom", "看得到")
    assert _statuses(db)[-1] == "conversation_answered"
    content = env.llm.calls[1][1][-1]["content"]
    assert isinstance(content, list) and content[2]["type"] == "image_url"


def test_questions_keywords_and_media_keep_their_handling_inside_the_window(tmp_path, db):
    # 放宽每分钟上限：同一轮里问答与关键词回复先后各发一条；限流本身在 test_qa.py 里验证
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答", "回答", "回复"),
                   limit={"per_group_per_minute": 10})
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    assert env.runner.tick() == 1
    # 窗口内的 @ 提问走问答流程（记录为 answered）；关键词命中照常回复规则内容；
    # 图片只作为问答上下文：它们都不当作窗口内的消息来回复
    env.adapter.add(msg("@小助手 明天几号", seq=2), msg("服务器故障", seq=3), msg("", seq=4, msg_type="图片"),
                    msg("普通消息", seq=5))
    assert env.runner.tick() == 4
    assert env.adapter.sent == [("1@chatroom", "回答"), ("1@chatroom", "回答"),
                                ("1@chatroom", "正在处理"), ("1@chatroom", "回复")]
    assert _statuses(db) == ["answered", "answered", "conversation_answered"]
    # 群聊样本只有那条普通文字消息（两次提问、关键词命中与图片都不写样本）
    assert db.count_chat_samples_since(0) == 1


def test_window_followup_is_skipped_when_the_qa_hourly_quota_is_exhausted(tmp_path, db):
    # 窗口内回复计入问答额度：问答的每小时额度用尽后，跟进消息记 conversation_skipped_rate_limit，也不调用模型
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答", "不应被用到"),
                   limit={"min_interval_seconds": [0, 0], "per_group_hourly": 1, "per_group_per_minute": 10})
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("那明天呢", seq=2, msg_time=env.clock[0] - 10))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "回答")]
    assert _statuses(db) == ["answered", "conversation_skipped_rate_limit"]
    assert len(env.llm.calls) == 1


def test_window_does_nothing_when_disabled(tmp_path, db):
    # 关闭对话窗口后恢复为只响应 @、前缀与关键词：回答之后普通消息不再得到回复，只写入群聊样本
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答"), chatter={"enabled": False})
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("那明天呢", seq=2))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "回答")]
    assert env.chatter.in_window("1@chatroom", env.clock[0]) is False
    assert _statuses(db) == ["answered"]


def test_window_is_not_opened_during_quiet_hours(tmp_path, db):
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("不应被用到"))
    env.runner.startup()
    env.clock[0] = datetime(2026, 12, 21, 23, 30).timestamp()
    env.adapter.add(msg("@小助手 在吗", seq=1, msg_time=env.clock[0] - 10))
    assert env.runner.tick() == 1
    # 免打扰时段内不回答、也不留下对话窗口
    assert env.adapter.sent == [] and env.llm.calls == []
    assert env.chatter.in_window("1@chatroom", env.clock[0]) is False
    env.adapter.add(msg("有人吗", seq=2, msg_time=env.clock[0] - 5))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []


def test_backlogged_messages_are_samples_but_not_answered_in_the_window(tmp_path, db):
    # 停机期间积压的普通消息在重启后才处理：它们照常写入群聊样本（风格进化要用），
    # 但即使重启前留下的对话窗口还没结束，也不回复一条一小时前的消息
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("不应被用到"))
    db.set_setting("chatter_window_end_1@chatroom", str(TEST_NOW + 600))
    env.runner.startup()
    env.adapter.add(msg("一小时前的消息", seq=1, msg_time=TEST_NOW - 3600))
    assert env.runner.tick() == 1
    assert db.count_chat_samples_since(0) == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert _statuses(db) == []


def test_no_periodic_proactive_message_without_a_window(tmp_path, db):
    # 不再每 5 分钟主动找话题：群里有人说话只写样本，没有 @、不在窗口内就不调用模型
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("不应被用到"))
    env.runner.startup()
    for i in range(3):
        env.clock[0] = TEST_NOW + i * 5 * 60
        env.adapter.add(msg(f"第{i + 1}条", seq=i + 1, msg_time=env.clock[0] - 10))
        assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert db.count_chat_samples_since(0) == 3


# ---- 问答回复、关键词回复之后的对话窗口 ----

def test_answered_question_opens_a_conversation_window(tmp_path, db):
    # 提问者被回复后往往还会接着追问（「急急急」）：问答回复发出去之后打开对话窗口，
    # 一段时间内的普通消息不需要 @ 也会得到回复
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答", "回复"))
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "回答")]
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("那明天呢", seq=2, msg_time=env.clock[0] - 10))
    assert env.runner.tick() == 1
    assert env.adapter.sent[-1] == ("1@chatroom", "回复")
    assert _statuses(db) == ["answered", "conversation_answered"]
    # 窗口随最后一条回复（TEST_NOW+10）续期：持续到 TEST_NOW+70 才结束，之后恢复为只响应 @，普通消息只写入群聊样本
    env.clock[0] = TEST_NOW + 70
    env.adapter.add(msg("还在吗", seq=3, msg_time=env.clock[0] - 10))
    assert env.runner.tick() == 1
    assert len(env.adapter.sent) == 2 and len(env.llm.calls) == 2
    assert db.count_chat_samples_since(0) == 2


def test_keyword_reply_opens_a_conversation_window(tmp_path, db):
    # 关键词回复发出之后同样打开对话窗口：群里紧接着的追问不需要 @
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回复"))
    env.runner.startup()
    env.adapter.add(msg("服务器故障", seq=1))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "正在处理")]
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("什么时候恢复", seq=2, msg_time=env.clock[0] - 10))
    assert env.runner.tick() == 1
    assert env.adapter.sent[-1] == ("1@chatroom", "回复")
    assert _statuses(db) == ["conversation_answered"]


def test_no_window_is_opened_when_the_reply_is_not_sent(tmp_path, db):
    # 只有真正发出去的回复才打开对话窗口：发送失败、免打扰跳过的回复不留窗口
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答"))
    env.runner.startup()
    env.adapter.send_should_fail = True
    env.adapter.add(msg("@小助手 一", seq=1))
    env.runner.tick()
    assert _statuses(db) == ["send_failed"]
    assert env.chatter.in_window("1@chatroom", env.clock[0]) is False
    # 免打扰时段内不发送，也就不开窗口
    env.adapter.send_should_fail = False
    env.clock[0] = datetime(2026, 12, 21, 23, 30).timestamp()
    env.adapter.add(msg("@小助手 二", seq=2, msg_time=int(env.clock[0]) - 10))
    env.runner.tick()
    assert _statuses(db)[-1] == "skipped_quiet"
    assert db.get_setting("chatter_window_end_1@chatroom") is None


def test_no_window_is_opened_when_a_sticker_only_reply_sends_nothing(tmp_path, db):
    # 回复只有表情请求，而这张表情发不出去（编号不存在）：群里没有出现任何回复，
    # 记为 send_failed，也不打开对话窗口
    env = make_env(tmp_path, db, with_chatter=True, with_stickers=True, llm=FakeLLM("[表情: 99]"))
    index_stickers(tmp_path, db, "a.png")  # 库里有已建立索引的表情，模型才会收到清单、才会写出表情请求
    env.runner.startup()
    env.adapter.add(msg("@小助手 来个表情", seq=1))
    env.runner.tick()
    assert _statuses(db) == ["send_failed"]
    assert env.adapter.sent == [] and env.adapter.sent_images == []
    assert env.chatter.in_window("1@chatroom", env.clock[0]) is False


def test_answers_do_not_open_a_window_without_the_chatter_service(tmp_path, db):
    # 没有接入对话窗口服务时，问答回复之后不开对话窗口，随后的普通消息只写入群聊样本
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.adapter.add(msg("@小助手 你好", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("接着说", seq=2, msg_time=env.clock[0] - 10))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "回答")] and len(env.llm.calls) == 1
    assert db.get_setting("chatter_window_end_1@chatroom") is None
    assert db.count_chat_samples_since(0) == 1


def test_failing_conversation_does_not_block_the_loop(tmp_path, db, caplog):
    # 某个群的窗口内回复出错（如数据库故障）不能影响这条消息之后的处理，也不能让主循环退出：记录后继续下一轮
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答"))
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    env.runner.tick()

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    env.chatter.converse = boom
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("普通消息", seq=2))
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.runner"):
        assert env.runner.tick() == 1
    assert "[runner] handle_failed group_id=1@chatroom sort_seq=2" in caplog.text
    assert db.count_chat_samples_since(0) == 1


# ---- 表情包 ----

def test_runner_scans_the_sticker_directory(tmp_path, db):
    # 主循环每一轮都去检查表情包目录：启动后的第一轮就会扫描并建立索引，之后按扫描间隔进行
    env = make_env(tmp_path, db, with_stickers=True,
                   llm=FakeLLM('{"description": "一只猫", "tags": ["猫"]}'))
    sticker_dir = tmp_path / "stickers"
    sticker_dir.mkdir()
    (sticker_dir / "a.png").write_bytes(png_bytes())
    env.runner.startup()
    assert env.runner.tick() == 0
    assert [(r["file_name"], r["description"]) for r in db.list_stickers()] == [("a.png", "一只猫")]
    assert len(env.llm.calls) == 1
    # 间隔内放进来的新文件要等下一个扫描间隔
    (sticker_dir / "b.png").write_bytes(png_bytes())
    env.clock[0] += 60
    env.runner.tick()
    assert len(env.llm.calls) == 1 and [r["file_name"] for r in db.list_stickers()] == ["a.png"]
    env.llm.replies.append('{"description": "两只猫", "tags": ["猫"]}')
    env.clock[0] += 10 * 60
    env.runner.tick()
    assert [r["file_name"] for r in db.list_stickers()] == ["a.png", "b.png"]


def test_sticker_scan_errors_do_not_stop_the_main_loop(tmp_path, db, caplog):
    # 扫描表情包目录出错（如数据库故障）不能影响消息处理：记录完整堆栈后，下一轮照常运行
    env = make_env(tmp_path, db, with_stickers=True, llm=FakeLLM("回答", "回答"))
    env.runner.startup()
    env.adapter.add(msg("@小助手 你好", seq=1))

    def broken_scan(now):
        raise RuntimeError("数据库只读")

    env.stickers.scan = broken_scan
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.runner"):
        assert env.runner.tick() == 1
    assert "[runner] sticker_scan_failed" in caplog.text and "数据库只读" in caplog.text
    assert env.adapter.sent == [("1@chatroom", "回答")]
    env.adapter.add(msg("@小助手 再问", seq=2))
    env.clock[0] += 61
    assert env.runner.tick() == 1 and len(env.adapter.sent) == 2


# ---- 独立的监听线程 ----

class _FailingReadAdapter(FakeAdapter):
    """failing 为 True 时 messages_after 一律抛异常；第一次失败之后置位 failed_once，供测试等待。"""

    def __init__(self):
        super().__init__()
        self.failing = True
        self.failed_once = threading.Event()

    def messages_after(self, group_id, after_sort_seq, limit):
        if self.failing:
            self.failed_once.set()
            raise RuntimeError("数据库已关闭")
        return super().messages_after(group_id, after_sort_seq, limit)


def _drain(inbox):
    """取出队列里现有的全部消息，不等待。"""
    items = []
    while True:
        try:
            items.append(inbox.get_nowait())
        except queue.Empty:
            return items


def _live_listener_threads():
    return [t for t in threading.enumerate() if t.name == "message-listener" and t.is_alive()]


@pytest.fixture
def interrupt_on_hang():
    """常驻主循环的测试靠主循环内部抛出的 KeyboardInterrupt 结束；主循环没有按预期结束时，
    5 秒后由这里模拟一次 Ctrl+C，让测试以断言失败收场，而不是一直卡住。"""
    timer = threading.Timer(5, _thread.interrupt_main)
    timer.daemon = True
    timer.start()
    yield
    timer.cancel()


def test_listener_enqueues_new_messages_in_order_without_duplicates():
    # 监听线程只把「已见位置」之后的消息入队：位置之前的（启动时游标所在的及更早的消息）不再处理；
    # 之后的消息按先后顺序入队，同一条消息只入队一次
    adapter = FakeAdapter()
    inbox = queue.Queue(maxsize=200)
    listener = MessageListener(("1@chatroom",), adapter, inbox, batch_size=30, interval_seconds=60,
                               seen={"1@chatroom": 2})
    adapter.add(msg("新二", seq=4), msg("旧一", seq=1), msg("新一", seq=3), msg("旧二", seq=2))
    listener.poll_once()
    assert [m.sort_seq for m in _drain(inbox)] == [3, 4]
    listener.poll_once()
    assert _drain(inbox) == []
    adapter.add(msg("新三", seq=5))
    listener.poll_once()
    assert [m.sort_seq for m in _drain(inbox)] == [5]


def test_listener_reads_each_group_from_its_own_position_up_to_the_batch_size():
    # 每个群按自己的「已见位置」读取，每次最多读 batch_size 条：没读完的留到下一次检查，不会遗漏
    adapter = FakeAdapter()
    inbox = queue.Queue(maxsize=200)
    listener = MessageListener(("1@chatroom", "2@chatroom"), adapter, inbox, batch_size=2,
                               interval_seconds=60, seen={"1@chatroom": 0, "2@chatroom": 10})
    adapter.add(msg("一", seq=1), msg("二", seq=2), msg("三", seq=3),
                msg("甲", seq=11, group="2@chatroom"), msg("乙", seq=12, group="2@chatroom"))
    listener.poll_once()
    assert [(m.group_id, m.sort_seq) for m in _drain(inbox)] == [
        ("1@chatroom", 1), ("1@chatroom", 2), ("2@chatroom", 11), ("2@chatroom", 12)]
    listener.poll_once()
    assert [(m.group_id, m.sort_seq) for m in _drain(inbox)] == [("1@chatroom", 3)]


def test_listener_drops_the_oldest_message_when_the_queue_is_full(caplog):
    # 队列满说明主线程处理不过来（每条回复都要等模型和发送间隔）：丢弃最旧的消息给新消息腾位置，
    # 并记下丢弃的是哪一条。被丢弃的消息不会再入队——监听线程的「已见位置」已经越过它
    adapter = FakeAdapter()
    inbox = queue.Queue(maxsize=3)
    listener = MessageListener(("1@chatroom",), adapter, inbox, batch_size=30, interval_seconds=60,
                               seen={"1@chatroom": 0})
    adapter.add(*(msg(f"消息{seq}", seq=seq) for seq in range(1, 6)))
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.runner"):
        listener.poll_once()
    assert [m.sort_seq for m in _drain(inbox)] == [3, 4, 5]
    assert ("[listener] queue_overflow dropped_group_id=1@chatroom dropped_sort_seq=1 "
            "group_id=1@chatroom sort_seq=4") in caplog.text
    assert "dropped_sort_seq=2 group_id=1@chatroom sort_seq=5" in caplog.text
    listener.poll_once()
    assert _drain(inbox) == []


def test_listener_thread_survives_a_failing_read(caplog):
    # 读取新消息出错（如微信数据库暂时不可读）只记录这一轮，监听线程不退出：恢复后读到的消息照常入队
    adapter = _FailingReadAdapter()
    inbox = queue.Queue(maxsize=200)
    listener = MessageListener(("1@chatroom",), adapter, inbox, batch_size=30, interval_seconds=0.01,
                               seen={"1@chatroom": 0})
    listener.start()
    try:
        with caplog.at_level(logging.ERROR, logger="wechat_group_bot.runner"):
            assert adapter.failed_once.wait(timeout=5)
            adapter.failing = False
            adapter.add(msg("恢复之后读到的消息", seq=1))
            assert inbox.get(timeout=5).sort_seq == 1
    finally:
        listener.stop()
    assert "[listener] poll_failed group_id=1@chatroom" in caplog.text
    assert "数据库已关闭" in caplog.text


def test_stop_event_ends_the_listener_thread_without_waiting_for_the_next_poll():
    adapter = FakeAdapter()
    inbox = queue.Queue(maxsize=200)
    # 轮询间隔很长：停止要能立刻打断两轮检查之间的等待，而不是等下一次检查
    listener = MessageListener(("1@chatroom",), adapter, inbox, batch_size=30, interval_seconds=60,
                               seen={"1@chatroom": 0})
    listener.start()
    try:
        # 守护线程：主线程退出时不会被还没结束的监听线程卡住
        assert _live_listener_threads()[0].daemon
        assert listener.stop()
    finally:
        listener.stop()
    # 线程已经结束：之后来的消息不会再入队
    adapter.add(msg("停止之后才来的消息", seq=1))
    assert _drain(inbox) == []


# ---- 常驻模式：监听线程发现消息，主线程处理 ----

def _stop_at_periodic_check(env, count):
    """让常驻主循环在第 count 次周期性检查时结束（相当于此时按下 Ctrl+C）；返回记录每次检查时刻的列表。"""
    times = []

    def should_run(now):
        times.append(now)
        if len(times) == count:
            raise KeyboardInterrupt
        return False, ""

    env.evolver.should_run = should_run
    return times


def _answer_then_ctrl_c(env):
    """让问答服务照常回答，回答发出之后抛出 KeyboardInterrupt（相当于这时按下 Ctrl+C）。"""
    answer = env.qa.answer

    def answer_then_ctrl_c(*args, **kwargs):
        answer(*args, **kwargs)
        raise KeyboardInterrupt

    env.qa.answer = answer_then_ctrl_c


def test_run_forever_processes_enqueued_messages_and_stops_the_listener_on_keyboard_interrupt(
        tmp_path, db, interrupt_on_hang):
    # 常驻模式：监听线程以启动时的游标为起点，只把游标之后的新消息交给主线程，主线程处理之前先推进游标；
    # Ctrl+C（这里是回复刚发出时到来）让主循环退出时，监听线程随之停止
    env = make_env(tmp_path, db)
    db.set_cursor("1@chatroom", 2, TEST_NOW)  # 上次运行停在第 2 条
    env.adapter.add(msg("历史消息一", seq=1), msg("历史消息二", seq=2), msg("@小助手 你好", seq=3))
    _answer_then_ctrl_c(env)
    with pytest.raises(KeyboardInterrupt):
        env.runner.run_forever()
    assert env.adapter.sent == [("1@chatroom", "回答")]
    assert db.get_cursor("1@chatroom") == 3
    # 游标之前的历史消息没有被处理（连群聊样本也没有写）
    assert db.count_chat_samples_since(0) == 0
    assert _live_listener_threads() == []


def test_periodic_checks_are_not_postponed_while_a_reply_takes_longer_than_the_interval(
        tmp_path, db, interrupt_on_hang):
    # 主线程处理一条回复可能要几十秒（等模型、等发送间隔），期间风格进化、表情包扫描的检查
    # 不能一直被推迟：启动时检查一次，之后每处理完一条耗时超过一个轮询间隔的消息就再检查一次
    env = make_env(tmp_path, db, poll={"interval_seconds": 1})
    db.set_cursor("1@chatroom", 0, TEST_NOW)  # 重启后从第一条开始处理
    times = _stop_at_periodic_check(env, count=2)
    answer = env.qa.answer

    def slow_answer(*args, **kwargs):
        env.clock[0] += 30  # 生成并发送这条回复用了 30 秒
        return answer(*args, **kwargs)

    env.qa.answer = slow_answer
    env.adapter.add(msg("@小助手 你好", seq=1))
    with pytest.raises(KeyboardInterrupt):
        env.runner.run_forever()
    assert env.adapter.sent == [("1@chatroom", "回答")]
    assert times == [TEST_NOW, TEST_NOW + 30]


def test_periodic_checks_run_while_no_messages_arrive(tmp_path, db, interrupt_on_hang):
    # 群里一直没有新消息：主线程每等满一个轮询间隔（这里设为 1 秒）就做一次周期性检查
    env = make_env(tmp_path, db, poll={"interval_seconds": 1})
    times = _stop_at_periodic_check(env, count=2)
    with pytest.raises(KeyboardInterrupt):
        env.runner.run_forever()
    assert times == [TEST_NOW, TEST_NOW]


def test_a_failure_to_advance_the_cursor_does_not_stop_the_main_loop(tmp_path, db, caplog, interrupt_on_hang):
    # 游标写不进去（如本项目的数据库出故障）时，这一条消息不处理，记录完整堆栈后主循环继续，
    # 后面的消息照常处理
    env = make_env(tmp_path, db)
    db.set_cursor("1@chatroom", 0, TEST_NOW)
    env.adapter.add(msg("普通消息", seq=1), msg("@小助手 你好", seq=2))
    set_cursor = db.set_cursor

    def fail_for_the_first_message(group_id, sort_seq, now):
        if sort_seq == 1:
            raise RuntimeError("数据库只读")
        set_cursor(group_id, sort_seq, now)

    db.set_cursor = fail_for_the_first_message
    _answer_then_ctrl_c(env)
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.runner"):
        with pytest.raises(KeyboardInterrupt):
            env.runner.run_forever()
    assert "[runner] tick_failed" in caplog.text and "数据库只读" in caplog.text
    assert db.count_chat_samples_since(0) == 0  # 游标没能推进的那条消息没有被处理
    assert env.adapter.sent == [("1@chatroom", "回答")] and db.get_cursor("1@chatroom") == 2


# ---- 只 @ 没说话，以及 @ 之后补充的一句话 ----

def _qa_questions(db):
    """qa_log 里每条记录的 (question, status)，按写入顺序。"""
    return [(row[0], row[1]) for row in db._conn.execute("SELECT question, status FROM qa_log ORDER BY id")]


def test_bare_mention_is_answered_once_after_the_followup_window_expires(tmp_path, db, caplog):
    # 只 @ 没说话：先不回答，等同一发送者补充问题；等到期仍没人补充，就按「只 @ 没说话」回答一次。
    # 交给模型的「本次提问」与 qa_log.question 都是固定提示语
    env = make_env(tmp_path, db, llm=FakeLLM("在的，有什么可以帮你"))
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.runner"):
        assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert "[runner] mention_pending group_id=1@chatroom sender_id=wxid_a" in caplog.text
    assert db.count_chat_samples_since(0) == 0  # 只 @ 的触发消息不写群聊样本
    # 默认等 15 秒：差 1 秒时不回答，正好到截止时间时回答
    env.clock[0] = TEST_NOW + 14
    assert env.runner.tick() == 0
    assert env.adapter.sent == []
    env.clock[0] = TEST_NOW + 15
    assert env.runner.tick() == 0
    assert env.adapter.sent == [("1@chatroom", "在的，有什么可以帮你")]
    assert env.llm.calls[0][1][-1]["content"] == f"【本次提问】{EMPTY_QUESTION_TEXT}"
    assert _qa_questions(db) == [(EMPTY_QUESTION_TEXT, "answered")]
    # 只回答一次：待定 @ 已经清除，之后不会再回答
    env.clock[0] = TEST_NOW + 16
    assert env.runner.tick() == 0
    assert len(env.adapter.sent) == 1 and len(env.llm.calls) == 1


def test_followup_from_the_same_sender_is_merged_into_the_question(tmp_path, db, caplog):
    # @ 之后 10 秒同一发送者补了一句话：把这句话当作问题走普通问答流程，只回答一次，待定 @ 清除
    env = make_env(tmp_path, db, llm=FakeLLM("一起斗图"))
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    assert env.adapter.sent == []
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("和我们一起斗图", seq=2))
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.runner"):
        assert env.runner.tick() == 1
    assert "[runner] mention_followup_merged group_id=1@chatroom sender_id=wxid_a" in caplog.text
    assert env.adapter.sent == [("1@chatroom", "一起斗图")]
    # 问题就是补充的这句话；上下文取到这条消息为止（只 @ 的那条作为上一条群消息）
    assert env.llm.calls[0][1] == [{"role": "user", "content": "甲: @小助手"},
                                   {"role": "user", "content": "【本次提问】和我们一起斗图"}]
    assert _qa_questions(db) == [("和我们一起斗图", "answered")]
    assert db.count_chat_samples_since(0) == 0  # 合并后的消息按提问处理，不写群聊样本
    assert db.get_cursor("1@chatroom") == 2
    # 待定 @ 已清除：过了原来的截止时间也不会再单独回答一次
    env.clock[0] = TEST_NOW + 30
    assert env.runner.tick() == 0
    assert len(env.adapter.sent) == 1 and len(env.llm.calls) == 1


def test_text_after_the_deadline_is_not_merged(tmp_path, db):
    # 超过截止时间才补的文本不合并：待定 @ 先按「只 @ 没说话」回答一次，补的文本按普通消息写入群聊样本
    env = make_env(tmp_path, db, llm=FakeLLM("只 @ 的回答"))
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 15
    env.adapter.add(msg("超时之后才补充的话", seq=2))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "只 @ 的回答")]
    assert _qa_questions(db) == [(EMPTY_QUESTION_TEXT, "answered")]
    assert db.count_chat_samples_since(0) == 1
    # 待定 @ 已经清除了：之后再发文本也不会合并进问题
    env.clock[0] = TEST_NOW + 16
    env.adapter.add(msg("再说一句", seq=3))
    assert env.runner.tick() == 1
    assert len(env.adapter.sent) == 1 and len(env.llm.calls) == 1
    assert db.count_chat_samples_since(0) == 2


def test_mention_followup_zero_answers_the_bare_mention_immediately(tmp_path, db):
    # qa.mention_followup_seconds = 0：不等待补充，立即按「只 @ 没说话」回答
    env = make_env(tmp_path, db, llm=FakeLLM("在的"), qa={"mention_followup_seconds": 0})
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "在的")]
    assert env.llm.calls[0][1][-1]["content"] == f"【本次提问】{EMPTY_QUESTION_TEXT}"
    assert _qa_questions(db) == [(EMPTY_QUESTION_TEXT, "answered")]
    # 不会留下待定记录：之后同一人发的文本不会被合并
    env.clock[0] = TEST_NOW + 5
    env.adapter.add(msg("补充一句", seq=2))
    assert env.runner.tick() == 1
    assert len(env.adapter.sent) == 1 and len(env.llm.calls) == 1
    assert db.count_chat_samples_since(0) == 1


def test_followup_from_another_sender_is_not_merged(tmp_path, db):
    # 待定 @ 只认同一群里的同一发送者：别人说的话照常写样本，到期后仍回答只 @ 的那位
    env = make_env(tmp_path, db, llm=FakeLLM("只 @ 的回答"))
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 5
    env.adapter.add(msg("我是别人", seq=2, sender="wxid_b", name="乙"))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert db.count_chat_samples_since(0) == 1
    env.clock[0] = TEST_NOW + 15
    assert env.runner.tick() == 0
    assert env.adapter.sent == [("1@chatroom", "只 @ 的回答")]
    assert _qa_questions(db) == [(EMPTY_QUESTION_TEXT, "answered")]


def test_media_message_between_bare_mention_and_followup_does_not_break_the_merge(tmp_path, db):
    # 中间夹一条表情包（图片、文件也一样）不影响合并：它不是文本，不参与合并，也不会清除待定 @
    env = make_env(tmp_path, db, llm=FakeLLM("看到了"))
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 3
    env.adapter.add(msg("", seq=2, msg_type="动画表情"), msg("看看这个", seq=3))
    assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "看到了")]
    assert env.llm.calls[0][1][-1]["content"] == "【本次提问】看看这个"
    assert _qa_questions(db) == [("看看这个", "answered")]


def test_a_new_bare_mention_from_the_same_sender_overwrites_the_pending_one(tmp_path, db):
    # 同一 (群, 发送者) 再次只 @：覆盖原来的待定记录，截止时间从新的这条重新算，只回答一次
    env = make_env(tmp_path, db, llm=FakeLLM("回答"))
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("@小助手", seq=2, msg_time=TEST_NOW + 10))
    assert env.runner.tick() == 1
    # 原来那条的截止时间（TEST_NOW + 15）到了也不回答：已经被新的记录覆盖
    env.clock[0] = TEST_NOW + 15
    assert env.runner.tick() == 0
    assert env.adapter.sent == []
    env.clock[0] = TEST_NOW + 24
    assert env.runner.tick() == 0
    assert env.adapter.sent == []
    env.clock[0] = TEST_NOW + 25
    assert env.runner.tick() == 0
    assert env.adapter.sent == [("1@chatroom", "回答")]
    assert _qa_questions(db) == [(EMPTY_QUESTION_TEXT, "answered")]
    # 回答针对的是后一条 @：上下文里带着前一条只 @ 的消息
    assert env.llm.calls[0][1][-2] == {"role": "user", "content": "甲: @小助手"}


def test_merged_followup_takes_precedence_over_the_conversation_window(tmp_path, db):
    # 回答之后打开的对话窗口里，只 @ 再补一句话：合并后的提问走普通问答流程（状态 answered），
    # 不当作窗口内的普通消息去 converse
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回答", "窗口里合并后的回答"),
                   limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 10})
    env.runner.startup()
    env.adapter.add(msg("@小助手 今天几号", seq=1))
    assert env.runner.tick() == 1
    assert env.chatter.in_window("1@chatroom", TEST_NOW) is True
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("@小助手", seq=2))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 20
    env.adapter.add(msg("明天呢", seq=3))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "回答"), ("1@chatroom", "窗口里合并后的回答")]
    assert _qa_questions(db) == [("今天几号", "answered"), ("明天呢", "answered")]


def test_merged_followup_goes_through_the_qa_rate_limit(tmp_path, db):
    # 合并后的提问与普通提问一样受问答限流：限流未通过时记录 skipped_rate_limit，不调用模型、不发送
    env = make_env(tmp_path, db, llm=FakeLLM("不应被用到"),
                   limit={"min_interval_seconds": [0, 0], "per_group_hourly": 0})
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("补充的问题", seq=2))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert _qa_questions(db) == [("补充的问题", "skipped_rate_limit")]


def test_merged_followup_is_not_answered_when_stale(tmp_path, db):
    # 合并后的提问按补充的那条消息的发送时间判断时效：停机积压的旧消息同样不补答
    env = make_env(tmp_path, db, llm=FakeLLM("不应被用到"))
    env.runner.startup()
    env.adapter.add(msg("@小助手", seq=1))
    assert env.runner.tick() == 1
    env.clock[0] = TEST_NOW + 10
    env.adapter.add(msg("很久以前提的问题", seq=2, msg_time=TEST_NOW - 11 * 60))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert _qa_questions(db) == [("很久以前提的问题", "skipped_stale")]


# ---- group_reply_mode = all：白名单群里每条群成员消息都直接回复 ----

def test_all_mode_replies_to_every_group_message_without_mention(tmp_path, db):
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回复一", "回复二"),
                   group_reply_mode="all")
    env.runner.startup()
    env.adapter.add(msg("今天吃啥", seq=1))
    assert env.runner.tick() == 1
    env.adapter.add(msg("楼下那家", seq=2))
    assert env.runner.tick() == 1
    # 两条都没有 @、也没命中关键词、更没有对话窗口：all 模式下照样逐条回复
    assert env.adapter.sent == [("1@chatroom", "回复一"), ("1@chatroom", "回复二")]
    assert _statuses(db) == ["conversation_answered", "conversation_answered"]
    assert len(env.llm.calls) == 2
    assert db.count_chat_samples_since(0) == 2

def test_all_mode_skips_stale_messages_but_still_records_them(tmp_path, db):
    # 停机期间积压的旧消息不回复，但仍照常写进群聊样本
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("不应被用到"), group_reply_mode="all")
    env.runner.startup()
    env.adapter.add(msg("很久以前说的话", seq=1, msg_time=TEST_NOW - 11 * 60))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []
    assert db.count_chat_samples_since(0) == 1


def test_all_mode_replies_share_the_qa_hourly_quota(tmp_path, db):
    # all 模式的回复走问答的发送通道：计入 limit.per_group_hourly，额度用尽后记 conversation_skipped_rate_limit
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("回复"), group_reply_mode="all",
                   limit={"min_interval_seconds": [0, 0], "per_group_hourly": 1})
    env.runner.startup()
    env.adapter.add(msg("第一句", seq=1), msg("第二句", seq=2))
    assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "回复")]
    assert _statuses(db) == ["conversation_answered", "conversation_skipped_rate_limit"]

def test_all_mode_replies_to_a_direct_image_with_the_image_attached(tmp_path, db):
    # 群成员直接发一张图片（没有文字）：all 模式下也回复，并把这张图片本身作为附件交给模型
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("这图不错"), group_reply_mode="all")
    shot = tmp_path / "shot.png"
    shot.write_bytes(png_bytes())
    env.adapter.attachments[("1@chatroom", 1)] = str(shot)
    env.runner.startup()
    env.adapter.add(msg("", seq=1, msg_type="图片"))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "这图不错")]
    content = env.llm.calls[0][1][-1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": f"【本次提问】{IMAGE_ONLY_QUESTION}"}
    assert content[-1]["type"] == "image_url"


def test_all_mode_ignores_a_direct_sticker_when_recognition_is_disabled(tmp_path, db):
    # 表情包内容取不出来：没开识别时看不到表情，就不回复直接发来的表情包（否则只能答非所问）
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("不应被用到"), group_reply_mode="all")
    env.runner.startup()
    env.adapter.add(msg("", seq=1, msg_type="动画表情"))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [] and env.llm.calls == []


def test_all_mode_replies_to_a_direct_sticker_when_recognition_is_enabled(tmp_path, db):
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("笑死"), group_reply_mode="all",
                   stickers={"dir": str(tmp_path / "stickers"), "recognize_received": True})
    shot = tmp_path / "sticker.png"
    shot.write_bytes(png_bytes())
    env.adapter.captured_sticker = str(shot)
    env.runner.startup()
    env.adapter.add(msg("", seq=1, msg_type="动画表情"))
    assert env.runner.tick() == 1
    assert env.adapter.sent == [("1@chatroom", "笑死")]
    content = env.llm.calls[0][1][-1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": f"【本次提问】{STICKER_ONLY_QUESTION}"}
    assert content[-1]["type"] == "image_url"


def test_all_mode_keeps_mention_qa_keyword_and_welcome_handling(tmp_path, db):
    # @ 提问仍走问答流程（不重复回复），关键词仍按规则回复；all 只在普通消息上生效
    env = make_env(tmp_path, db, with_chatter=True, llm=FakeLLM("问答回复"), group_reply_mode="all",
                   limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 10})
    env.runner.startup()
    env.adapter.add(msg("@小助手 你好", seq=1), msg("服务器故障", seq=2))
    assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "问答回复"), ("1@chatroom", "正在处理")]
    assert _statuses(db) == ["answered"]
