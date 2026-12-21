import pytest
import yaml

from wechat_group_bot.config import ConfigError, load_config


def _write(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def _base():
    return {
        "bot": {"nickname": "小助手"},
        "groups": ["123@chatroom"],
        "llm": {"model": "m1"},
        "persona": {"system_prompt_base": "你是小助手"},
    }


def test_load_minimal_config_fills_defaults(tmp_path):
    cfg = load_config(_write(tmp_path, _base()))
    assert cfg.nickname == "小助手"
    assert cfg.groups == ("123@chatroom",)
    assert cfg.llm_base_url == "http://127.0.0.1:3425/v1"
    assert cfg.quiet_start_minute == 23 * 60
    assert cfg.quiet_end_minute == 8 * 60
    assert cfg.min_interval_seconds == (20, 60)


def test_nickname_can_be_overridden_per_group(tmp_path):
    data = _base()
    data["bot"]["nicknames_by_group"] = {"123@chatroom": "群里的名字"}
    cfg = load_config(_write(tmp_path, data))
    assert cfg.nickname_for("123@chatroom") == "群里的名字"
    assert cfg.nickname_for("9@chatroom") == "小助手"


@pytest.mark.parametrize("mutate, field", [
    (lambda d: d.pop("groups"), "groups"),
    (lambda d: d["groups"].append("bad"), "groups"),
    (lambda d: d["bot"].pop("nickname"), "bot.nickname"),
    (lambda d: d["bot"].__setitem__("nickname", " "), "bot.nickname"),
    (lambda d: d["llm"].pop("model"), "llm.model"),
])
def test_invalid_config_reports_field(tmp_path, mutate, field):
    data = _base()
    mutate(data)
    with pytest.raises(ConfigError) as ei:
        load_config(_write(tmp_path, data))
    assert field in str(ei.value)


def test_keyword_rules_are_validated(tmp_path):
    data = _base()
    data["keywords"] = [
        {"id": "r1", "match": {"type": "regex", "pattern": "("}, "groups": ["all"],
         "reply": {"type": "text", "text": "x"}},
    ]
    with pytest.raises(ConfigError, match="正则无法编译"):
        load_config(_write(tmp_path, data))
    data["keywords"] = [
        {"id": "r1", "match": {"type": "contains", "pattern": "a"}, "groups": ["all"],
         "reply": {"type": "text", "text": "x"}},
        {"id": "r1", "match": {"type": "contains", "pattern": "b"}, "groups": ["all"],
         "reply": {"type": "text", "text": "y"}},
    ]
    with pytest.raises(ConfigError, match="重复"):
        load_config(_write(tmp_path, data))


def test_interval_bounds_and_keep_versions(tmp_path):
    data = _base()
    data["limit"] = {"min_interval_seconds": [60, 20]}
    with pytest.raises(ConfigError, match="下界"):
        load_config(_write(tmp_path, data))
    data["limit"] = {}
    data["evolve"] = {"keep_versions": 0}
    with pytest.raises(ConfigError, match="keep_versions"):
        load_config(_write(tmp_path, data))
