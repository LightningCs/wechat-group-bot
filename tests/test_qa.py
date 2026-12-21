import logging
from datetime import datetime
from types import SimpleNamespace

import pytest

from tests.helpers import TEST_NOW, FakeLLM, msg, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.qa import (ANSWERED, LLM_FAILED, SEND_FAILED, SKIPPED_QUIET,
                                       SKIPPED_RATE_LIMIT, SKIPPED_STALE, AnswerService)
from wechat_group_bot.config import KeywordRule
from wechat_group_bot.core.ratelimit import RateLimiter


def _local_ts(hour, minute=0, second=0):
    return datetime(2026, 12, 21, hour, minute, second).timestamp()


@pytest.fixture
def env(tmp_path, db):
    cfg = write_config(tmp_path)
    clock = [TEST_NOW]
    adapter = FakeAdapter()
    llm = FakeLLM("这是回答")
    limiter = RateLimiter(cfg, randrange=lambda lo, hi: 0)
    service = AnswerService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=lambda s: None)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, service=service,
                           limiter=limiter, db=db)


def test_answer_is_sent_and_logged(env):
    question = msg("@小助手 你好", seq=2)
    context = [msg("大家好", seq=1)]
    assert env.service.answer(question, "你好", context, now=TEST_NOW) == ANSWERED
    assert env.adapter.sent == [("1@chatroom", "这是回答")]
    system_prompt, messages = env.llm.calls[0]
    assert "你是小助手" in system_prompt and "默认风格" in system_prompt
    assert messages == [{"role": "user", "content": "甲: 大家好"},
                        {"role": "user", "content": "【本次提问】你好"}]
    assert env.db.count_answered_qa_since(0) == 1


def test_mention_asker_prefix_only_when_enabled(tmp_path, db):
    # 默认不在回复开头 @ 提问者；只有显式打开 qa.mention_asker 时才加
    cfg = write_config(tmp_path, qa={"mention_asker": True})
    adapter, llm = FakeAdapter(), FakeLLM("这是回答")
    service = AnswerService(db, adapter, llm, cfg, RateLimiter(cfg, randrange=lambda lo, hi: 0),
                            clock=lambda: TEST_NOW, sleep=lambda s: None)
    service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW)
    assert adapter.sent == [("1@chatroom", "@甲 这是回答")]


def test_stale_question_is_not_answered(env):
    stale = msg("@小助手 你好", msg_time=TEST_NOW - 900)
    assert env.service.answer(stale, "你好", [], now=TEST_NOW) == SKIPPED_STALE
    assert env.adapter.sent == [] and env.llm.calls == []


def test_rate_limit_and_quiet_hours_skip(env):
    env.clock[0] = _local_ts(23, 30)
    question = msg("@小助手 你好", msg_time=int(env.clock[0]) - 10)
    assert env.service.answer(question, "你好", [], now=env.clock[0]) == SKIPPED_QUIET
    env.clock[0] = TEST_NOW
    env.service.answer(msg("@小助手 一"), "一", [], now=TEST_NOW)
    assert env.service.answer(msg("@小助手 二", seq=3), "二", [], now=TEST_NOW + 1) == SKIPPED_RATE_LIMIT
    assert len(env.adapter.sent) == 1


def test_llm_failure_and_send_failure_are_recorded(env):
    env.llm.error = RuntimeError("网关不可用")
    assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == LLM_FAILED
    env.llm.error = None
    env.adapter.send_should_fail = True
    assert env.service.answer(msg("@小助手 再问", seq=3), "再问", [], now=TEST_NOW) == SEND_FAILED
    assert env.db.count_answered_qa_since(0) == 0


def test_send_exception_is_recorded_as_send_failed(env, caplog):
    # 发送时抛出异常（如接入层操作微信窗口失败）不能让异常冒到主循环：
    # 要记为 send_failed 并留下 qa_log 记录，游标照常推进，同一条消息不会被反复重发
    def raise_window_error(group_id, text):
        raise RuntimeError("窗口未找到")

    env.adapter.send_text = raise_window_error
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.qa"):
        assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == SEND_FAILED
    assert "[qa] send_failed group_id=1@chatroom" in caplog.text and "窗口未找到" in caplog.text
    assert [row["status"] for row in env.db._conn.execute("SELECT status FROM qa_log")] == ["send_failed"]


def test_long_reply_is_split_into_segments(env):
    env.llm.replies = ["答" * 1200]
    env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW)
    # 回答先按 max_reply_chars 截断到 800 字，分成 500 + 300 两段
    assert [len(text) for _, text in env.adapter.sent] == [500, 300]
    assert env.adapter.sent[0][1].startswith("答")


def test_partial_segment_failure_counts_once(env):
    # 第一段已经发到群里，这条回复就占了一次限流额度；第二段失败只把状态记为 send_failed，不再补记
    env.llm.replies = ["答" * 1200]
    env.adapter.fail_after_sends = 1
    assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == SEND_FAILED
    assert [len(text) for _, text in env.adapter.sent] == [500, 300]
    assert len(env.limiter._recent("1@chatroom", TEST_NOW)) == 1


def test_quiet_hours_rechecked_right_before_send(tmp_path, db):
    # 模型调用和随机等待都可能耗时：发送前要再检查一次免打扰时段
    cfg = write_config(tmp_path, limit={"min_interval_seconds": [60, 60]})
    clock = [_local_ts(22, 59, 30)]
    adapter, llm = FakeAdapter(), FakeLLM("这是回答")

    def advance(seconds):  # 模拟发送前的随机等待把时间推进了 60 秒
        clock[0] += seconds

    service = AnswerService(db, adapter, llm, cfg, RateLimiter(cfg),
                            clock=lambda: clock[0], sleep=advance)
    question = msg("@小助手 你好", msg_time=int(clock[0]) - 10)
    assert service.answer(question, "你好", [], now=clock[0]) == SKIPPED_QUIET
    assert adapter.sent == []


def test_keyword_llm_reply_uses_persona(env):
    rule = KeywordRule(id="r1", match_type="contains", pattern="故障", groups=("all",),
                       reply_type="llm", reply_instruction="安抚大家并说明正在处理")
    env.llm.replies = ["别着急，正在处理。"]
    reply = env.service.generate_keyword_reply(msg("服务器故障"), rule, now=TEST_NOW)
    assert reply == "别着急，正在处理。"
    system_prompt, messages = env.llm.calls[0]
    assert "你是小助手" in system_prompt and "安抚大家" in messages[0]["content"]
