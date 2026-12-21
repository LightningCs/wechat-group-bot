"""发送频率限制与免打扰时段。

限流次数按「一条逻辑回复」计算、全局生效：调用方在一条回复的所有分段都发送完后
调用一次 record()，同一条回复的各段不重复计数。发送前的随机等待由调用方执行。
"""
from __future__ import annotations

import random
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Callable

from wechat_group_bot.config import Config


class RateLimiter:
    def __init__(self, cfg: Config, clock: Callable[[], float] = time.time,
                 randrange: Callable[[int, int], int] = random.randint):
        self._cfg = cfg
        self._clock = clock
        self._randrange = randrange
        self._sent: dict[str, deque[float]] = defaultdict(deque)

    def in_quiet_hours(self, now: float) -> bool:
        minute = self._minute_of_day(now)
        start, end = self._cfg.quiet_start_minute, self._cfg.quiet_end_minute
        if start < end:
            return start <= minute < end
        return minute >= start or minute < end  # 跨午夜的时段，例如 23:00-08:00

    def check(self, group_id: str, now: float) -> tuple[bool, str]:
        """返回 (是否允许发送, 原因)。原因用于写日志和 qa_log.status。"""
        if self.in_quiet_hours(now):
            return False, "quiet"
        recent = self._recent(group_id, now)
        if len(recent) >= self._cfg.per_group_hourly:
            return False, "hourly"
        if sum(1 for t in recent if t > now - 60) >= self._cfg.per_group_per_minute:
            return False, "per_minute"
        return True, ""

    def record(self, group_id: str, now: float) -> None:
        self._recent(group_id, now).append(now)

    def wait_seconds(self) -> int:
        return self._randrange(*self._cfg.min_interval_seconds)

    def _recent(self, group_id: str, now: float) -> deque[float]:
        queue = self._sent[group_id]
        while queue and queue[0] <= now - 3600:
            queue.popleft()
        return queue

    @staticmethod
    def _minute_of_day(now: float) -> int:
        local = datetime.fromtimestamp(now)
        return local.hour * 60 + local.minute
