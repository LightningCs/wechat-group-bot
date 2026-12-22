import logging
from types import SimpleNamespace

from tests.helpers import TEST_NOW, FakeLLM, msg, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.qa import AnswerService
from wechat_group_bot.agent.welcome import WelcomeService
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.runner import Runner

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


def make_env(tmp_path, db, keywords=KEYWORD_RULES, adapter=None, with_welcome=False, **overrides):
    cfg = write_config(tmp_path, keywords=keywords, **overrides)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = FakeLLM("回答")
    limiter = RateLimiter(cfg, randrange=lambda lo, hi: 0)
    qa = AnswerService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=lambda s: None)
    evolver = RecordingEvolver(db, llm, cfg)
    # 欢迎服务与问答服务共用同一个限流器：欢迎语和回答的发送额度才会计在一起
    welcome = (WelcomeService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=lambda s: None)
               if with_welcome else None)
    runner = Runner(cfg, db, adapter, qa, evolver, limiter, clock=lambda: clock[0], sleep=lambda s: None,
                    welcome=welcome)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, qa=qa, welcome=welcome,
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
