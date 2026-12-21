import json
from datetime import datetime

from tests.helpers import FakeLLM, write_config
from wechat_group_bot.agent.evolve import Evolver, build_evolve_prompt, parse_evolve_output


def _ts(hour, minute=0):
    return datetime(2026, 12, 21, hour, minute).timestamp()


def _valid_output(tone="轻松"):
    return json.dumps({"rationale": "更口语化", "profile": {"tone": tone, "expressions": ["哈哈"]}},
                      ensure_ascii=False)


def test_should_run_three_triggers(db, tmp_path):
    cfg = write_config(tmp_path, evolve={"time": "03:00", "min_new_qa": 2})
    evolver = Evolver(db, FakeLLM(), cfg)
    assert evolver.should_run(_ts(1)) == (False, "")
    assert evolver.should_run(_ts(4)) == (True, "daily")
    db.set_setting("last_evolve_at", _ts(3, 30))
    assert evolver.should_run(_ts(4)) == (False, "")
    evolver.request_run(_ts(5))
    assert evolver.should_run(_ts(5)) == (True, "manual")
    db.set_setting("evolve_force_at", "0")
    db.add_qa("1@chatroom", "甲", "问", "答", 0, "answered", now=_ts(6))
    db.add_qa("1@chatroom", "甲", "问", "答", 0, "answered", now=_ts(6))
    assert evolver.should_run(_ts(6)) == (True, "qa_count")


def test_run_saves_new_version_and_prunes(db, tmp_path):
    cfg = write_config(tmp_path, evolve={"min_new_qa": 1, "keep_versions": 2})
    llm = FakeLLM(_valid_output("轻松"))
    evolver = Evolver(db, llm, cfg)
    db.add_chat_sample("1@chatroom", "成员1", "大家好", msg_time=1, now=_ts(4))
    assert evolver.run(_ts(4)) == 1
    assert db.active_style_version() == 1
    assert db.list_styles()[0]["rationale"] == "更口语化"
    assert "成员1: 大家好" in llm.calls[0][1][0]["content"]

    # 模型输出不是合法 JSON：放弃本次进化，当前版本不变
    llm.replies = ["随便写的一段话"]
    db.add_chat_sample("1@chatroom", "成员2", "又来", msg_time=1, now=_ts(5))
    assert evolver.run(_ts(5)) is None
    assert db.active_style_version() == 1
    # 失败也记为「已尝试」，不会在下一轮轮询里反复调用模型
    assert evolver.should_run(_ts(5)) == (False, "")

    # 每次进化前都有新样本才会执行；再生成两个版本后，只保留最近 2 个
    llm.replies = [_valid_output("活泼"), _valid_output("沉稳")]
    db.add_chat_sample("1@chatroom", "成员1", "第三条", msg_time=1, now=_ts(6))
    evolver.run(_ts(6))
    db.add_chat_sample("1@chatroom", "成员1", "第四条", msg_time=1, now=_ts(7))
    evolver.run(_ts(7))
    assert [s["version"] for s in db.list_styles()] == [3, 2]


def test_run_skips_when_nothing_new(db, tmp_path):
    llm = FakeLLM(_valid_output())
    evolver = Evolver(db, llm, write_config(tmp_path))
    assert evolver.run(_ts(4)) is None
    assert llm.calls == []
    assert db.get_setting("last_evolve_at") is not None


def test_parse_evolve_output_accepts_code_fence():
    rationale, profile = parse_evolve_output(f"```json\n{_valid_output()}\n```")
    assert rationale == "更口语化" and profile.tone == "轻松"
    assert "【群聊样本】" in build_evolve_prompt(
        [{"sender_alias": "成员1", "text": "你好"}], [{"question": "问", "answer": "答"}])
