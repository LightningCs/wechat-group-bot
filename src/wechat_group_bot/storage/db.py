"""SQLite 访问层。

记录游标、问答、关键词命中、风格档案版本、群聊样本、表情包索引与设置；所有时间字段都是 epoch 秒。
风格档案的「当前生效版本」保存在 settings 表里，每次组装提示词时都会读取，
因此回退风格后不需要重启进程。
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS message_cursor (
    group_id     TEXT PRIMARY KEY,
    last_sort_seq INTEGER NOT NULL,
    updated_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS qa_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id      TEXT NOT NULL,
    asker_name    TEXT NOT NULL,
    question      TEXT NOT NULL,
    answer        TEXT NOT NULL DEFAULT '',
    style_version INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL,
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS keyword_hit (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id   TEXT NOT NULL,
    rule_id    TEXT NOT NULL,
    sort_seq   INTEGER NOT NULL,
    replied    INTEGER NOT NULL DEFAULT 0,
    replied_at REAL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS style_profile (
    version      INTEGER PRIMARY KEY,
    profile_json TEXT NOT NULL,
    rationale    TEXT NOT NULL DEFAULT '',
    created_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_sample (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id     TEXT NOT NULL,
    sender_alias TEXT NOT NULL,
    text         TEXT NOT NULL,
    msg_time     REAL NOT NULL,
    created_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sticker (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name    TEXT UNIQUE NOT NULL,
    description  TEXT NOT NULL DEFAULT '',
    tags         TEXT NOT NULL DEFAULT '[]',
    width        INTEGER NOT NULL,
    height       INTEGER NOT NULL,
    is_animated  INTEGER NOT NULL DEFAULT 0,
    created_at   REAL NOT NULL
);
"""


class Database:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---- 游标 ----
    def get_cursor(self, group_id: str) -> int | None:
        row = self._conn.execute(
            "SELECT last_sort_seq FROM message_cursor WHERE group_id = ?", (group_id,)
        ).fetchone()
        return int(row[0]) if row else None

    def set_cursor(self, group_id: str, sort_seq: int, now: float) -> None:
        self._conn.execute(
            """
            INSERT INTO message_cursor (group_id, last_sort_seq, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(group_id) DO UPDATE SET last_sort_seq = excluded.last_sort_seq,
                                                updated_at = excluded.updated_at
            """,
            (group_id, sort_seq, now),
        )
        self._conn.commit()

    # ---- 问答 ----
    def add_qa(self, group_id: str, asker_name: str, question: str, answer: str,
               style_version: int, status: str, now: float) -> int:
        cur = self._conn.execute(
            "INSERT INTO qa_log (group_id, asker_name, question, answer, style_version, status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (group_id, asker_name, question, answer, style_version, status, now),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def recent_qa(self, limit: int) -> list[dict]:
        """最近若干条已回答的问答，按时间先后排列（旧的在前）。"""
        rows = self._conn.execute(
            "SELECT id, group_id, question, answer, created_at FROM qa_log"
            " WHERE status = 'answered' ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def count_answered_qa_since(self, since: float) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM qa_log WHERE status = 'answered' AND created_at >= ?", (since,)
        ).fetchone()
        return int(row[0])

    # ---- 关键词命中 ----
    def add_keyword_hit(self, group_id: str, rule_id: str, sort_seq: int, now: float) -> int:
        cur = self._conn.execute(
            "INSERT INTO keyword_hit (group_id, rule_id, sort_seq, created_at) VALUES (?, ?, ?, ?)",
            (group_id, rule_id, sort_seq, now),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def mark_keyword_replied(self, hit_id: int, now: float) -> None:
        self._conn.execute(
            "UPDATE keyword_hit SET replied = 1, replied_at = ? WHERE id = ?", (now, hit_id)
        )
        self._conn.commit()

    def last_keyword_reply_time(self, group_id: str, rule_id: str) -> float | None:
        """冷却按「规则 + 群」计算，并且只统计实际回复过的命中。"""
        row = self._conn.execute(
            "SELECT MAX(replied_at) FROM keyword_hit"
            " WHERE group_id = ? AND rule_id = ? AND replied = 1",
            (group_id, rule_id),
        ).fetchone()
        return float(row[0]) if row and row[0] is not None else None

    # ---- 新成员欢迎 ----
    def last_welcome_time(self, group_id: str) -> float | None:
        """这个群最近一次实际发出欢迎语的时间，从没发过时返回 None；用于按群计算欢迎冷却。

        只统计 welcome_sent：冷却由「发出过欢迎」开启，被跳过或发送失败的记录不算，
        否则一次失败会让冷却期内来的新成员都得不到欢迎。
        """
        row = self._conn.execute(
            "SELECT MAX(created_at) FROM qa_log WHERE group_id = ? AND status = 'welcome_sent'",
            (group_id,),
        ).fetchone()
        return float(row[0]) if row and row[0] is not None else None

    # ---- 限流状态恢复 ----
    def recent_send_times(self, since: float) -> list[tuple[str, float]]:
        """自 since 起每个群实际发出回复的时间 (group_id, 时间)，按时间升序；用于重启后恢复问答限流计数。

        问答取 status='answered' 的记录，欢迎语取 status='welcome_sent' 的记录，关键词取已回复（replied=1）的命中，
        对话窗口内的回复取 status='conversation_answered' 的记录：它计入问答的每小时额度，重启后仍要占额度。
        主动发言（chatter_sent）占的是独立的活跃额度，由 recent_qa_send_times 恢复，不在此列。
        以上都只在发送成功后才写入。
        写入时间比限流器记下的发送时刻略晚（相差一次发送的耗时），恢复出的限流窗口因此最多短几秒。
        """
        rows = self._conn.execute(
            """
            SELECT group_id, created_at AS sent_at FROM qa_log
             WHERE status = 'answered' AND created_at >= ?
            UNION ALL
            SELECT group_id, created_at FROM qa_log
             WHERE status = 'welcome_sent' AND created_at >= ?
            UNION ALL
            SELECT group_id, created_at FROM qa_log
             WHERE status = 'conversation_answered' AND created_at >= ?
            UNION ALL
            SELECT group_id, replied_at FROM keyword_hit
             WHERE replied = 1 AND replied_at >= ?
             ORDER BY sent_at
            """,
            (since, since, since, since),
        ).fetchall()
        return [(str(row[0]), float(row[1])) for row in rows]

    def recent_qa_send_times(self, statuses: tuple[str, ...], since: float) -> list[tuple[str, float]]:
        """自 since 起、状态在 statuses 里的问答记录的 (group_id, 时间)，按时间升序。

        调用方只应传入「发送成功后才写入」的状态：主动发言的活跃限流计数在重启后靠它恢复
        （chatter_sent），没发出去的记录不占额度。
        """
        rows = self._conn.execute(
            "SELECT group_id, created_at AS sent_at FROM qa_log"
            f" WHERE status IN ({', '.join('?' for _ in statuses)}) AND created_at >= ? ORDER BY sent_at",
            (*statuses, since),
        ).fetchall()
        return [(str(row[0]), float(row[1])) for row in rows]

    # ---- 风格档案 ----
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )
        self._conn.commit()

    def active_style_version(self) -> int:
        return int(self.get_setting("active_style_version", "0") or 0)

    def set_style_version(self, version: int) -> None:
        self.set_setting("active_style_version", version)

    def save_style(self, profile_json: str, rationale: str, now: float) -> int:
        row = self._conn.execute("SELECT MAX(version) FROM style_profile").fetchone()
        version = int(row[0] or 0) + 1
        self._conn.execute(
            "INSERT INTO style_profile (version, profile_json, rationale, created_at) VALUES (?, ?, ?, ?)",
            (version, profile_json, rationale, now),
        )
        self._conn.commit()
        return version

    def get_style(self, version: int) -> tuple[str, str] | None:
        row = self._conn.execute(
            "SELECT profile_json, rationale FROM style_profile WHERE version = ?", (version,)
        ).fetchone()
        return (row[0], row[1]) if row else None

    def list_styles(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT version, rationale, created_at FROM style_profile ORDER BY version DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def prune_styles(self, keep: int) -> None:
        """只保留最近 keep 个版本；当前生效的版本即使在范围之外也保留，避免回退后被删。"""
        self._conn.execute(
            "DELETE FROM style_profile WHERE version NOT IN ("
            " SELECT version FROM style_profile ORDER BY version DESC LIMIT ?)"
            " AND version != ?",
            (keep, self.active_style_version()),
        )
        self._conn.commit()

    # ---- 群聊样本 ----
    def add_chat_sample(self, group_id: str, sender_alias: str, text: str,
                        msg_time: float, now: float) -> None:
        self._conn.execute(
            "INSERT INTO chat_sample (group_id, sender_alias, text, msg_time, created_at) VALUES (?, ?, ?, ?, ?)",
            (group_id, sender_alias, text, msg_time, now),
        )
        self._conn.commit()

    def recent_chat_samples(self, limit: int) -> list[dict]:
        rows = self._conn.execute(
            "SELECT group_id, sender_alias, text, msg_time FROM chat_sample ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def chat_samples_since(self, group_id: str, since: float, limit: int) -> list[dict]:
        """某个群自 since 以来发出的群聊样本，按写入先后排列（旧的在前），最多 limit 条（取最近的）。

        主动活跃以这段时间的群聊为场景。不能先取全库最近 limit 条再按群过滤：
        其他群的消息一多，就会把这个群的样本挤出结果，让这个群看起来「没有新消息」。
        筛选用的是消息的发送时间 msg_time，而不是写入时间 created_at：停机期间积压的消息在重启后才处理，
        写入时间是「现在」，按它筛选会把一小时前的聊天当成群里正在聊的话题。
        """
        if limit <= 0:
            return []
        rows = self._conn.execute(
            "SELECT group_id, sender_alias, text, msg_time FROM chat_sample"
            " WHERE group_id = ? AND msg_time >= ? ORDER BY id DESC LIMIT ?",
            (group_id, since, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def count_chat_samples_since(self, since: float) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM chat_sample WHERE created_at >= ?", (since,)
        ).fetchone()
        return int(row[0])

    # ---- 表情包库 ----
    # description 为空表示这张图还没得到描述（看图模型调用失败或返回的内容不合法），等待下次扫描重试
    def add_sticker(self, file_name: str, description: str, tags: Iterable[str], width: int, height: int,
                    is_animated: int, now: float) -> int:
        """登记一张表情图，返回编号。file_name 在表里唯一：同一个文件只对应一条记录。"""
        cur = self._conn.execute(
            "INSERT INTO sticker (file_name, description, tags, width, height, is_animated, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (file_name, description, json.dumps(list(tags), ensure_ascii=False), width, height, is_animated, now),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_sticker(self, sticker_id: int) -> dict | None:
        """按编号取一条表情记录；没有这个编号时返回 None。"""
        row = self._conn.execute("SELECT * FROM sticker WHERE id = ?", (sticker_id,)).fetchone()
        return self._sticker_row(row) if row else None

    def list_stickers(self) -> list[dict]:
        """全部表情记录（含还没得到描述的），按编号升序。"""
        rows = self._conn.execute("SELECT * FROM sticker ORDER BY id").fetchall()
        return [self._sticker_row(row) for row in rows]

    def sticker_file_names(self) -> set[str]:
        """已经建立索引（有描述）的文件名：扫描目录时用它们判断哪些文件不必再处理。"""
        rows = self._conn.execute("SELECT file_name FROM sticker WHERE description != ''").fetchall()
        return {row[0] for row in rows}

    def update_sticker(self, sticker_id: int, description: str, tags: Iterable[str]) -> None:
        """写入一张表情的描述与标签；文件名、尺寸与登记时间不变。"""
        self._conn.execute(
            "UPDATE sticker SET description = ?, tags = ? WHERE id = ?",
            (description, json.dumps(list(tags), ensure_ascii=False), sticker_id),
        )
        self._conn.commit()

    def delete_sticker(self, sticker_id: int) -> bool:
        """删除一条表情记录；编号不存在时什么也不做，返回 False。"""
        cur = self._conn.execute("DELETE FROM sticker WHERE id = ?", (sticker_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def prune_stickers(self, present: Iterable[str]) -> int:
        """删除文件已经不在目录里的表情记录（present 是目录里现有的文件名），返回删除的条数。

        文件被删后记录若还留着，模型仍会在清单里看到这张表情，发送时却找不到文件。
        """
        present = set(present)
        if present:
            cur = self._conn.execute(
                f"DELETE FROM sticker WHERE file_name NOT IN ({', '.join('?' for _ in present)})", tuple(present))
        else:
            # 目录里一个文件都没有：SQL 的 NOT IN () 不合法，直接清空
            cur = self._conn.execute("DELETE FROM sticker")
        self._conn.commit()
        return cur.rowcount

    @staticmethod
    def _sticker_row(row: sqlite3.Row) -> dict:
        """把一行记录转成字典，标签从 JSON 文本还原成列表。"""
        data = dict(row)
        data["tags"] = json.loads(data["tags"] or "[]")
        return data

    def prune(self, chat_days: int, hit_days: int, qa_days: int, now: float) -> None:
        """删除超过各自保留期的群聊样本、关键词命中与问答记录；保留天数为 0 表示全部删除。"""
        self._conn.execute("DELETE FROM chat_sample WHERE created_at < ?", (now - chat_days * 86400,))
        self._conn.execute("DELETE FROM keyword_hit WHERE created_at < ?", (now - hit_days * 86400,))
        self._conn.execute("DELETE FROM qa_log WHERE created_at < ?", (now - qa_days * 86400,))
        self._conn.commit()
