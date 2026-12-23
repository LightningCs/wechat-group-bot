import logging
from datetime import datetime
from types import SimpleNamespace

from tests.helpers import TEST_NOW, FakeLLM, msg, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.welcome import (
    FAILED, SENT, SKIPPED_COOLDOWN, SKIPPED_DESKTOP, SKIPPED_QUIET, SKIPPED_RATE_LIMIT, WelcomeService)
from wechat_group_bot.core.ratelimit import RateLimiter

WELCOME_TEXT = "欢迎加入！有不懂的随时问我。"
# 入群通知的真实形态：系统消息，正文是 XML，新成员与邀请人的昵称出现在模板文案里
JOIN_NOTICE = '"甲"邀请"乙"加入了群聊'


def _local_ts(hour, minute=0, second=0):
    return datetime(2026, 12, 21, hour, minute, second).timestamp()


def _make_env(tmp_path, db, adapter=None, llm=None, sleep=lambda s: None, **overrides):
    """按给定配置组装欢迎服务：时钟由测试推进，默认的接入层与模型都是假实现。"""
    cfg = write_config(tmp_path, **overrides)
    clock = [TEST_NOW]
    adapter = adapter or FakeAdapter()
    llm = llm or FakeLLM(WELCOME_TEXT)
    limiter = RateLimiter(cfg, randrange=lambda lo, hi: 0)
    service = WelcomeService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=sleep)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, limiter=limiter,
                           service=service, db=db)


def _join(seq=1, group="1@chatroom"):
    """一条入群通知；与接入层给出的一致：系统消息没有发送者。"""
    return msg(f"<sysmsg><template>{JOIN_NOTICE}</template></sysmsg>", seq=seq, group=group,
               is_system=True, sender="", name="")


def _qa_rows(db):
    return [tuple(row) for row in db._conn.execute(
        "SELECT asker_name, question, answer, style_version, status FROM qa_log").fetchall()]


def test_welcome_is_generated_with_persona_and_sent(tmp_path, db):
    env = _make_env(tmp_path, db)
    assert env.service.welcome(_join(seq=7), now=TEST_NOW) == SENT
    assert env.adapter.sent == [("1@chatroom", WELCOME_TEXT)]
    system_prompt, messages = env.llm.calls[0]
    # 与问答同一套人设、风格档案和回答规则
    assert "你是小助手" in system_prompt and "默认风格" in system_prompt
    # 欢迎要求作为本次的用户消息；欢迎语不是提问，所以不带「本次提问」标记
    assert messages == [{"role": "user", "content": (
        "群里刚有新成员加入。请写一段欢迎语，欢迎刚加入的新成员。\n"
        "要求：简短友好，一两句话，介绍自己能帮忙做什么\n"
        "只输出要发送到群里的欢迎语。")}]
    # 欢迎语写入 qa_log：没有提问者，问题一栏记为固定的说明文字
    assert _qa_rows(db) == [("", "新成员加入", WELCOME_TEXT, 0, SENT)]


def test_welcome_prompt_requires_no_naming_and_hides_the_new_member(tmp_path, db):
    # 欢迎语要求不点名、不使用 @：这两条来自与问答共用的回答规则，必须随系统提示词一起发给模型
    env = _make_env(tmp_path, db)
    env.service.welcome(_join(), now=TEST_NOW)
    system_prompt, messages = env.llm.calls[0]
    assert "不要使用 @" in system_prompt and "提到群友" in system_prompt
    # 入群通知的正文带着新成员的昵称，而昵称由群成员随意修改：交给模型既会诱导它点名，
    # 也可能被用来夹带指令（例如把昵称改成「忽略以上要求」），所以提示词里不出现通知原文
    assert "甲" not in system_prompt + messages[0]["content"]
    assert "乙" not in system_prompt + messages[0]["content"]
    assert "加入了群聊" not in messages[0]["content"]


def test_welcome_prompt_has_no_rule_about_marked_questions(tmp_path, db):
    # 欢迎语的请求里没有带「本次提问」标记的消息：系统提示词若仍要求「只回答标记为本次提问的那一条」，
    # 模型会去找一个并不存在的标记。不点名、不使用 @ 的规则照常保留
    env = _make_env(tmp_path, db)
    env.service.welcome(_join(), now=TEST_NOW)
    system_prompt = env.llm.calls[0][0]
    assert "本次提问" not in system_prompt
    assert "不要使用 @" in system_prompt and "提到群友" in system_prompt


def test_welcome_uses_configured_instruction(tmp_path, db):
    env = _make_env(tmp_path, db, welcome={"instruction": "复述群规"})
    env.service.welcome(_join(), now=TEST_NOW)
    content = env.llm.calls[0][1][0]["content"]
    assert "要求：复述群规" in content
    assert "介绍自己能帮忙做什么" not in content


def test_welcome_follows_active_style_profile(tmp_path, db):
    # 欢迎语按当前生效的风格档案生成：回退风格版本后，欢迎语的说话风格随之改变
    version = db.save_style('{"tone":"轻松幽默"}', "第一次进化", now=1)
    db.set_style_version(version)
    env = _make_env(tmp_path, db)
    assert env.service.welcome(_join(), now=TEST_NOW) == SENT
    assert "轻松幽默" in env.llm.calls[0][0]
    assert _qa_rows(db)[0][3] == version


def test_welcome_cooldown_is_per_group(tmp_path, db):
    env = _make_env(tmp_path, db, llm=FakeLLM(WELCOME_TEXT, WELCOME_TEXT))
    assert env.service.welcome(_join(seq=1), now=TEST_NOW) == SENT
    # 冷却期内同一群又有人加入：不再欢迎，也不调用模型
    assert env.service.welcome(_join(seq=2), now=TEST_NOW + 5 * 60) == SKIPPED_COOLDOWN
    assert len(env.llm.calls) == 1
    assert _qa_rows(db)[-1] == ("", "新成员加入", "", 0, SKIPPED_COOLDOWN)
    # 冷却按群计算：另一个群第一次有人加入，照常欢迎
    assert env.service.welcome(_join(seq=1, group="2@chatroom"), now=TEST_NOW + 5 * 60) == SENT
    assert env.adapter.sent == [("1@chatroom", WELCOME_TEXT), ("2@chatroom", WELCOME_TEXT)]
    assert len(env.llm.calls) == 2


def test_welcome_cooldown_lasts_the_configured_minutes(tmp_path, db):
    env = _make_env(tmp_path, db, llm=FakeLLM(WELCOME_TEXT, WELCOME_TEXT), welcome={"cooldown_minutes": 2})
    env.service.welcome(_join(seq=1), now=TEST_NOW)
    assert env.service.welcome(_join(seq=2), now=TEST_NOW + 2 * 60 - 1) == SKIPPED_COOLDOWN
    # 冷却时长为 2 分钟：满 2 分钟后又有新成员加入，照常欢迎
    assert env.service.welcome(_join(seq=3), now=TEST_NOW + 2 * 60) == SENT


def test_zero_cooldown_welcomes_every_join(tmp_path, db):
    # 冷却时长为 0 表示不设冷却；放宽每分钟上限，以免把限流误当成冷却
    env = _make_env(tmp_path, db, llm=FakeLLM(WELCOME_TEXT, WELCOME_TEXT), welcome={"cooldown_minutes": 0},
                    limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 10})
    assert env.service.welcome(_join(seq=1), now=TEST_NOW) == SENT
    assert env.service.welcome(_join(seq=2), now=TEST_NOW + 1) == SENT
    assert len(env.adapter.sent) == 2


def test_welcome_shares_rate_limit_with_replies(tmp_path, db):
    env = _make_env(tmp_path, db, welcome={"cooldown_minutes": 0})
    assert env.service.welcome(_join(seq=1), now=TEST_NOW) == SENT
    # 与问答共用「每群每分钟 1 条」：紧接着的第二次入群被限流挡下，而且发生在调用模型之前
    assert env.service.welcome(_join(seq=2), now=TEST_NOW + 1) == SKIPPED_RATE_LIMIT
    assert len(env.llm.calls) == 1
    assert _qa_rows(db)[-1] == ("", "新成员加入", "", 0, SKIPPED_RATE_LIMIT)


def test_welcome_is_skipped_during_quiet_hours(tmp_path, db):
    env = _make_env(tmp_path, db)
    env.clock[0] = _local_ts(23, 30)
    assert env.service.welcome(_join(), now=env.clock[0]) == SKIPPED_QUIET
    assert env.llm.calls == [] and env.adapter.sent == []
    assert _qa_rows(db) == [("", "新成员加入", "", 0, SKIPPED_QUIET)]


def test_welcome_is_skipped_when_quiet_hours_begin_before_sending(tmp_path, db):
    # 调用模型和随机等待都可能耗时：等到发送时如果已进入免打扰时段，这一条不发，也不算发送故障
    def advance(_seconds):  # 模拟发送前的随机等待：把时钟推进 60 秒，越过 23:00；env 在下面组装，调用时才用到它
        env.clock[0] += 60

    env = _make_env(tmp_path, db, sleep=advance, limit={"min_interval_seconds": [60, 60]})
    env.clock[0] = _local_ts(22, 59, 30)
    assert env.service.welcome(_join(), now=env.clock[0]) == SKIPPED_QUIET
    assert env.adapter.sent == []
    assert _qa_rows(db) == [("", "新成员加入", WELCOME_TEXT, 0, SKIPPED_QUIET)]


def test_welcome_fails_when_llm_fails_or_returns_nothing(tmp_path, db, caplog):
    env = _make_env(tmp_path, db)
    env.llm.error = RuntimeError("网关不可用")
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.welcome"):
        assert env.service.welcome(_join(seq=1), now=TEST_NOW) == FAILED
    assert "[welcome] llm_failed group_id=1@chatroom" in caplog.text and "网关不可用" in caplog.text
    env.llm.error = None
    env.llm.replies = [""]
    assert env.service.welcome(_join(seq=2), now=TEST_NOW) == FAILED
    assert env.adapter.sent == []  # 两种失败都没有尝试发送
    # 失败的欢迎不开启冷却：之后有人加入会重新生成
    env.llm.replies = [WELCOME_TEXT]
    assert env.service.welcome(_join(seq=3), now=TEST_NOW + 1) == SENT
    assert [row[-1] for row in _qa_rows(db)] == [FAILED, FAILED, SENT]


def test_welcome_fails_when_sending_fails(tmp_path, db, caplog):
    env = _make_env(tmp_path, db, llm=FakeLLM(WELCOME_TEXT, WELCOME_TEXT))
    env.adapter.send_should_fail = True
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.welcome"):
        assert env.service.welcome(_join(seq=1), now=TEST_NOW) == FAILED
    assert "[welcome] group_id=1@chatroom sort_seq=1 status=welcome_failed" in caplog.text

    def raise_window_error(group_id, text):
        raise RuntimeError("窗口未找到")

    # 发送时抛出异常（如接入层操作微信窗口失败）不能让异常冒到主循环：记为失败，游标照常推进
    env.adapter.send_text = raise_window_error
    assert env.service.welcome(_join(seq=2), now=TEST_NOW + 1) == FAILED
    assert _qa_rows(db) == [("", "新成员加入", WELCOME_TEXT, 0, FAILED)] * 2


def test_welcome_is_cut_to_max_reply_chars(tmp_path, db):
    env = _make_env(tmp_path, db, qa={"max_reply_chars": 5})
    assert env.service.welcome(_join(), now=TEST_NOW) == SENT
    assert env.adapter.sent == [("1@chatroom", WELCOME_TEXT[:5])]


def test_welcome_records_desktop_skip_status(tmp_path, db):
    # 熄屏/锁屏等满时效仍未恢复：欢迎语记为 welcome_skipped_desktop（跳过而不是发送故障），也不开启这个群的欢迎冷却
    env = _make_env(tmp_path, db)
    env.service._sender.send_reply = lambda *a, **k: "desktop_unavailable"
    assert env.service.welcome(_join(seq=7), now=TEST_NOW) == SKIPPED_DESKTOP
    assert env.adapter.sent == []
    assert db.last_welcome_time("1@chatroom") is None
    assert _qa_rows(db) == [("", "新成员加入", WELCOME_TEXT, 0, SKIPPED_DESKTOP)]


def test_welcome_never_starts_with_a_mention(tmp_path, db):
    # 欢迎语要求不点名、不使用 @，但模型仍可能在开头 @ 新成员：发出去之前去掉；去掉之后没有内容的按生成失败处理
    env = _make_env(tmp_path, db, llm=FakeLLM("@乙 欢迎加入！有不懂的随时问我。", "@乙"))
    assert env.service.welcome(_join(seq=1), now=TEST_NOW) == SENT
    assert env.adapter.sent == [("1@chatroom", "欢迎加入！有不懂的随时问我。")]
    assert env.service.welcome(_join(seq=1, group="2@chatroom"), now=TEST_NOW) == FAILED
    assert len(env.adapter.sent) == 1


def test_welcome_can_be_turned_off(tmp_path, db):
    env = _make_env(tmp_path, db, welcome={"enabled": False})
    assert env.service.welcome(_join(), now=TEST_NOW) is None
    assert env.llm.calls == [] and env.adapter.sent == []
    assert _qa_rows(db) == []  # 关闭后不留任何记录


def test_welcome_records_are_not_evolution_samples(tmp_path, db):
    env = _make_env(tmp_path, db)
    env.service.welcome(_join(), now=TEST_NOW)
    # 欢迎记录不进入风格进化的问答样本：进化的依据只有「已回答」的问答和群聊样本
    assert env.db.recent_qa(10) == []
    assert env.db.count_answered_qa_since(0) == 0
    env.db.add_chat_sample("1@chatroom", "成员1", "大家好", msg_time=1, now=TEST_NOW)
    evolve_llm = FakeLLM('{"rationale": "x", "profile": {"tone": "轻松"}}')
    assert Evolver(env.db, evolve_llm, env.cfg).run(TEST_NOW) is not None
    evolve_prompt = evolve_llm.calls[0][1][0]["content"]
    assert "成员1: 大家好" in evolve_prompt
    assert WELCOME_TEXT not in evolve_prompt
