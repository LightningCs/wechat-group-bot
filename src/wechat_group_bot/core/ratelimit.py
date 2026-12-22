"""发送频率限制与免打扰时段。

限流次数按「一条逻辑回复」计算、全局生效：调用方在一条回复的第一段发送成功后
调用一次 record()，同一条回复的各段不重复计数。发送前的随机等待由调用方执行。
"""
from __future__ import annotations

import logging
import random
from collections import defaultdict, deque
from datetime import datetime
from typing import Callable

from wechat_group_bot.config import Config
from wechat_group_bot.storage.db import Database

log = logging.getLogger("wechat_group_bot.ratelimit")


class RateLimiter:
    """所有时间都由调用方显式传入（便于用假时钟测试），本类不自行读取系统时间。"""

    def __init__(self, cfg: Config, randrange: Callable[[int, int], int] = random.randint):
        self._cfg = cfg
        self._randrange = randrange
        self._sent: dict[str, deque[float]] = defaultdict(deque)

    def in_quiet_hours(self, now: float) -> bool:
        minute = self._minute_of_day(now)
        start, end = self._cfg.quiet_start_minute, self._cfg.quiet_end_minute
        if start < end:
            return start <= minute < end
        return minute >= start or minute < end  # 跨午夜的时段，例如 23:00-08:00

    def check(self, group_id: str, now: float, *, per_minute: bool = True) -> tuple[bool, str]:
        """返回 (是否允许发送, 原因)。原因用于写日志和 qa_log.status。

        per_minute=False 时不看每分钟上限，只检查免打扰与每小时上限：对话窗口内的回复与问答共用每小时额度，
        但每分钟 1 条的上限会让窗口里的连续回复全部被挡住，它的条数由 chatter.max_replies_per_window 限制。
        """
        if self.in_quiet_hours(now):
            return False, "quiet"
        recent = self._recent(group_id, now)
        if len(recent) >= self._cfg.per_group_hourly:
            return False, "hourly"
        if per_minute and sum(1 for t in recent if t > now - 60) >= self._cfg.per_group_per_minute:
            return False, "per_minute"
        return True, ""

    def record(self, group_id: str, now: float) -> None:
        self._recent(group_id, now).append(now)

    def restore(self, db: Database, now: float) -> None:
        """用数据库里最近一小时的发送记录重建各群的限流计数（进程启动时调用一次）。

        限流计数只保存在内存里，不恢复的话每次重启都会清零，等于重启一次就多出一轮发送额度。
        """
        records = db.recent_send_times(now - 3600)
        for group_id, sent_at in records:
            self._sent[group_id].append(sent_at)
        log.info("[ratelimit] restored groups=%s records=%s", len(self._sent), len(records))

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
