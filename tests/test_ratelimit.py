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


def test_wait_seconds_in_range(tmp_path):
    rl = RateLimiter(write_config(tmp_path, limit={"min_interval_seconds": [20, 60]}),
                     randrange=lambda lo, hi: hi)
    assert rl.wait_seconds() == 60


def test_split_text_and_strip_code_fence():
    assert split_text("a" * 1200, 500) == ["a" * 500, "a" * 500, "a" * 200]
    assert split_text("   ") == []
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('{"a": 1}') == '{"a": 1}'
