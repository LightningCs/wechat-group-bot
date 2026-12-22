from datetime import datetime

from tests.helpers import write_config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.utils.text import split_text, strip_code_fence


def _ts(hour, minute=0):
    return datetime(2026, 12, 21, hour, minute).timestamp()


def test_quiet_hours_wrap_midnight(tmp_path):
    rl = RateLimiter(write_config(tmp_path))
    assert rl.in_quiet_hours(_ts(23, 30))
    assert rl.in_quiet_hours(_ts(2))
    assert rl.in_quiet_hours(_ts(7, 59))
    assert not rl.in_quiet_hours(_ts(22, 59))
    assert not rl.in_quiet_hours(_ts(8))


def test_per_minute_and_hourly_limits(tmp_path):
    rl = RateLimiter(write_config(tmp_path))
    now = _ts(12)
    assert rl.check("g", now) == (True, "")
    rl.record("g", now)
    assert rl.check("g", now + 30) == (False, "per_minute")
    assert rl.check("g", now + 61) == (True, "")
    for i in range(4):
        rl.record("g", now + 62 + i)
    assert rl.check("g", now + 100) == (False, "hourly")
    assert rl.check("other", now + 100) == (True, "")
    assert rl.check("g", _ts(23, 30)) == (False, "quiet")


def test_restore_rebuilds_hourly_limit_from_send_history(db, tmp_path):
    # 限流计数只存在内存里：重启后若不从发送记录恢复，每重启一次就凭空多出一轮发送额度
    rl = RateLimiter(write_config(tmp_path))
    now = _ts(12)
    for offset in (1800, 1700, 1600, 1500, 1400):  # 都在最近一小时内，但都已超过一分钟
        db.add_qa("1@chatroom", "甲", "问", "答", 0, "answered", now=now - offset)
    assert rl.check("1@chatroom", now) == (True, "")
    rl.restore(db, now)
    assert rl.check("1@chatroom", now) == (False, "hourly")
    assert rl.check("2@chatroom", now) == (True, "")


def test_restore_rebuilds_per_minute_limit_and_skips_expired(db, tmp_path):
    rl = RateLimiter(write_config(tmp_path))
    now = _ts(12)
    db.add_qa("1@chatroom", "甲", "问", "", 0, "skipped_rate_limit", now=now - 10)  # 没有发出去
    replied = db.add_keyword_hit("2@chatroom", "r1", sort_seq=1, now=now - 10)
    db.mark_keyword_replied(replied, now=now - 5)
    expired = db.add_keyword_hit("3@chatroom", "r1", sort_seq=2, now=now - 7200)
    db.mark_keyword_replied(expired, now=now - 7100)
    rl.restore(db, now)
    assert rl.check("1@chatroom", now) == (True, "")
    assert rl.check("2@chatroom", now) == (False, "per_minute")
    assert rl.check("3@chatroom", now) == (True, "")


def test_wait_seconds_in_range(tmp_path):
    rl = RateLimiter(write_config(tmp_path, limit={"min_interval_seconds": [20, 60]}),
                     randrange=lambda lo, hi: hi)
    assert rl.wait_seconds() == 60


def test_split_text_and_strip_code_fence():
    assert split_text("a" * 1200, 500) == ["a" * 500, "a" * 500, "a" * 200]
    assert split_text("   ") == []
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('{"a": 1}') == '{"a": 1}'
