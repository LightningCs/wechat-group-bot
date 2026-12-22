def test_cursor_roundtrip(db):
    assert db.get_cursor("1@chatroom") is None
    db.set_cursor("1@chatroom", 10, now=1.0)
    assert db.get_cursor("1@chatroom") == 10
    db.set_cursor("1@chatroom", 11, now=2.0)
    assert db.get_cursor("1@chatroom") == 11


def test_qa_log_counts_only_answered(db):
    db.add_qa("1@chatroom", "甲", "问题1", "回答1", 1, "answered", now=100)
    db.add_qa("1@chatroom", "甲", "问题2", "", 1, "skipped_rate_limit", now=101)
    assert db.count_answered_qa_since(0) == 1
    assert db.count_answered_qa_since(101) == 0
    rows = db.recent_qa(10)
    assert [r["question"] for r in rows] == ["问题1"]


def test_keyword_cooldown_uses_replied_hits_per_group(db):
    hit = db.add_keyword_hit("1@chatroom", "r1", sort_seq=5, now=100)
    assert db.last_keyword_reply_time("1@chatroom", "r1") is None
    db.mark_keyword_replied(hit, now=120)
    assert db.last_keyword_reply_time("1@chatroom", "r1") == 120
    assert db.last_keyword_reply_time("2@chatroom", "r1") is None


def test_recent_send_times_unions_qa_and_keyword_replies(db):
    # 只统计真正发出去的回复：问答取 answered 记录、关键词取已回复的命中；没发出去的和窗口之外的不算
    db.add_qa("1@chatroom", "甲", "问", "答", 0, "answered", now=100)
    db.add_qa("1@chatroom", "甲", "问", "", 0, "send_failed", now=101)
    db.add_qa("1@chatroom", "甲", "问", "", 0, "skipped_rate_limit", now=102)
    db.add_qa("2@chatroom", "甲", "旧问", "旧答", 0, "answered", now=50)
    replied = db.add_keyword_hit("2@chatroom", "r1", sort_seq=5, now=103)
    db.mark_keyword_replied(replied, now=104)
    old_replied = db.add_keyword_hit("2@chatroom", "r1", sort_seq=6, now=40)
    db.mark_keyword_replied(old_replied, now=45)
    db.add_keyword_hit("2@chatroom", "r1", sort_seq=7, now=105)  # 命中但未回复
    assert db.recent_send_times(60) == [("1@chatroom", 100.0), ("2@chatroom", 104.0)]


def test_last_welcome_time_only_counts_sent_welcomes_per_group(db):
    # 欢迎冷却只统计真正发出去的欢迎语（welcome_sent）：被冷却或限流跳过、发送失败的记录都不开启冷却，
    # 否则一次失败会让这个群在冷却期内来的新成员都得不到欢迎
    assert db.last_welcome_time("1@chatroom") is None
    db.add_qa("1@chatroom", "", "新成员加入", "", 0, "welcome_failed", now=100)
    db.add_qa("1@chatroom", "", "新成员加入", "", 0, "welcome_skipped_cooldown", now=101)
    assert db.last_welcome_time("1@chatroom") is None
    db.add_qa("1@chatroom", "", "新成员加入", "欢迎", 0, "welcome_sent", now=102)
    db.add_qa("1@chatroom", "", "新成员加入", "欢迎", 0, "welcome_sent", now=103)
    db.add_qa("2@chatroom", "", "新成员加入", "欢迎", 0, "welcome_sent", now=50)
    # 冷却按群计算，取这个群最近一次发出欢迎语的时间
    assert db.last_welcome_time("1@chatroom") == 103.0
    assert db.last_welcome_time("2@chatroom") == 50.0
    assert db.last_welcome_time("3@chatroom") is None


def test_recent_send_times_counts_sent_welcomes_and_window_replies(db):
    # 欢迎语、窗口内回复与问答共用限流：重启后恢复限流计数时，发出去的欢迎语与窗口内回复同样占发送额度；
    # 没发出去的、主动发言（占的是活跃额度）以及窗口之外的不算
    db.add_qa("1@chatroom", "", "新成员加入", "欢迎", 0, "welcome_sent", now=100)
    db.add_qa("1@chatroom", "", "新成员加入", "", 0, "welcome_failed", now=101)
    db.add_qa("2@chatroom", "", "新成员加入", "欢迎", 0, "welcome_sent", now=40)
    db.add_qa("3@chatroom", "甲", "消息", "回复", 0, "conversation_answered", now=120)
    db.add_qa("3@chatroom", "甲", "消息", "", 0, "conversation_skipped_rate_limit", now=121)
    db.add_qa("4@chatroom", "", "主动活跃", "消息", 0, "chatter_sent", now=130)
    assert db.recent_send_times(60) == [("1@chatroom", 100.0), ("3@chatroom", 120.0)]


def test_recent_qa_send_times_filters_by_status(db):
    # 活跃限流在重启后恢复时，只统计真正发出去的活跃消息与窗口内回复：
    # 没发出去的（生成失败）、问答的发送记录和一小时之前的记录都不占活跃额度
    db.add_qa("1@chatroom", "", "主动活跃", "一", 0, "chatter_sent", now=100)
    db.add_qa("1@chatroom", "甲", "消息", "回复", 0, "conversation_answered", now=103)
    db.add_qa("1@chatroom", "", "主动活跃", "", 0, "chatter_failed", now=104)
    db.add_qa("2@chatroom", "甲", "问", "答", 0, "answered", now=105)
    db.add_qa("1@chatroom", "", "主动活跃", "旧的", 0, "chatter_sent", now=50)
    assert db.recent_qa_send_times(("chatter_sent", "conversation_answered"), 60) == [
        ("1@chatroom", 100.0), ("1@chatroom", 103.0)]


def test_chat_samples_since_returns_one_group_within_the_window(db):
    # 主动活跃的场景只取「这个群」「这段时间内」的群聊样本，按时间先后排列；
    # 其他群的消息再多，也不会把这个群的样本挤出结果
    db.add_chat_sample("1@chatroom", "成员1", "窗口之前的消息", msg_time=100, now=100)
    db.add_chat_sample("1@chatroom", "成员2", "刚才的消息", msg_time=950, now=951)
    db.add_chat_sample("1@chatroom", "成员3", "最新的一条", msg_time=990, now=990)
    for i in range(20):
        db.add_chat_sample("2@chatroom", f"成员{i}", f"别的群的消息{i}", msg_time=995, now=995)
    rows = db.chat_samples_since("1@chatroom", since=900, limit=10)
    assert [r["text"] for r in rows] == ["刚才的消息", "最新的一条"]
    assert db.chat_samples_since("1@chatroom", since=900, limit=1)[0]["text"] == "最新的一条"
    assert db.chat_samples_since("2@chatroom", since=1000, limit=10) == []


def test_chat_samples_since_filters_by_message_time_not_processing_time(db):
    # 停机期间积压的消息在重启后才处理：样本的 created_at 是「现在」，msg_time 才是消息实际发出的时间。
    # 场景要的是「这段时间群里正在聊的」，必须按 msg_time 筛选，否则积压的旧消息会被当成正在进行的聊天
    db.add_chat_sample("1@chatroom", "成员1", "一小时前的消息", msg_time=100, now=3600)
    db.add_chat_sample("1@chatroom", "成员2", "刚才的消息", msg_time=3500, now=3501)
    assert [r["text"] for r in db.chat_samples_since("1@chatroom", since=3000, limit=10)] == ["刚才的消息"]


def test_style_versions_and_rollback(db):
    assert db.active_style_version() == 0
    assert db.get_style(0) is None
    v1 = db.save_style('{"tone":"a"}', "原因1", now=1)
    v2 = db.save_style('{"tone":"b"}', "原因2", now=2)
    assert (v1, v2) == (1, 2)
    db.set_style_version(1)
    assert db.active_style_version() == 1
    assert db.get_style(1) == ('{"tone":"a"}', "原因1")
    db.prune_styles(1)
    assert sorted(r["version"] for r in db.list_styles()) == [1, 2]


def test_settings_chat_samples_and_prune(db):
    db.set_setting("k", "v")
    assert db.get_setting("k") == "v"
    assert db.get_setting("missing", "默认") == "默认"
    db.add_chat_sample("1@chatroom", "成员1", "旧消息", msg_time=1, now=1)
    db.add_chat_sample("1@chatroom", "成员2", "新消息", msg_time=100, now=100)
    assert [r["text"] for r in db.recent_chat_samples(10)] == ["旧消息", "新消息"]
    assert db.count_chat_samples_since(50) == 1
    db.prune(chat_days=0, hit_days=0, qa_days=0, now=1000)
    assert db.count_chat_samples_since(0) == 0


def test_prune_deletes_expired_qa_logs_regardless_of_status(db):
    # 问答记录按保留天数清理，不看状态：所有状态都是同一种数据，越积越多
    db.add_qa("1@chatroom", "甲", "过期的问", "", 0, "skipped_rate_limit", now=99)
    db.add_qa("1@chatroom", "甲", "保留期边界上的问", "答", 0, "answered", now=100)
    db.add_qa("1@chatroom", "甲", "新问", "答", 0, "send_failed", now=101)
    db.prune(chat_days=0, hit_days=0, qa_days=1, now=100 + 86400)
    rows = db._conn.execute("SELECT question FROM qa_log ORDER BY id").fetchall()
    assert [row[0] for row in rows] == ["保留期边界上的问", "新问"]


# ---- 表情包库 ----

def test_sticker_rows_roundtrip_and_are_listed_in_id_order(db):
    first = db.add_sticker("a.png", "一只猫", ["猫", "开心"], width=200, height=100, is_animated=0, now=100)
    second = db.add_sticker("b.gif", "跳舞的狗", ["狗"], width=120, height=80, is_animated=1, now=101)
    assert (first, second) == (1, 2)
    row = db.get_sticker(second)
    assert (row["file_name"], row["description"], row["tags"]) == ("b.gif", "跳舞的狗", ["狗"])
    assert (row["width"], row["height"], row["is_animated"], row["created_at"]) == (120, 80, 1, 101.0)
    assert db.get_sticker(999) is None
    assert [r["id"] for r in db.list_stickers()] == [1, 2]
    # 标签以列表的形式读写；没有标签时是空列表
    assert db.get_sticker(first)["tags"] == ["猫", "开心"]
    assert db.add_sticker("c.png", "没有标签", [], 10, 10, 0, 102) == 3
    assert db.get_sticker(3)["tags"] == []


def test_sticker_file_names_only_cover_indexed_stickers(db):
    # description 为空表示这张图还没得到描述（等待重试）：它不算已建立索引，也不出现在已索引的文件名里
    db.add_sticker("a.png", "一只猫", ["猫"], 10, 10, 0, 100)
    db.add_sticker("b.gif", "", [], 10, 10, 1, 101)
    assert db.sticker_file_names() == {"a.png"}


def test_update_and_delete_sticker(db):
    sticker_id = db.add_sticker("a.gif", "", [], 10, 10, 1, 100)
    db.update_sticker(sticker_id, "跳舞的猫", ["猫", "跳舞"])
    row = db.get_sticker(sticker_id)
    assert (row["description"], row["tags"]) == ("跳舞的猫", ["猫", "跳舞"])
    # 更新只改描述与标签；文件名、尺寸与建立时间保持不变
    assert (row["file_name"], row["created_at"]) == ("a.gif", 100.0)
    assert db.delete_sticker(sticker_id) is True
    assert db.get_sticker(sticker_id) is None and db.list_stickers() == []
    assert db.delete_sticker(sticker_id) is False  # 已经删过的编号再删一次：什么也没发生


def test_prune_stickers_removes_rows_whose_file_is_gone(db):
    # 表情文件被人从目录里删掉后，索引也要跟着清掉：否则模型仍会在清单里看到它，发送时却找不到文件
    db.add_sticker("a.gif", "猫", ["猫"], 10, 10, 1, 100)
    db.add_sticker("b.png", "狗", ["狗"], 10, 10, 0, 101)
    db.add_sticker("c.png", "兔", ["兔"], 10, 10, 0, 102)
    assert db.prune_stickers({"b.png", "c.png", "说明.txt"}) == 1
    assert [r["file_name"] for r in db.list_stickers()] == ["b.png", "c.png"]
    # 目录里一个文件都没有时（全被删了），索引全部清空
    assert db.prune_stickers(set()) == 2
    assert db.list_stickers() == []
