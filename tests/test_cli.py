import yaml

from tests.helpers import BASE_CONFIG
from wechat_group_bot.cli import main
from wechat_group_bot.storage.db import Database


def _config_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(BASE_CONFIG, allow_unicode=True), encoding="utf-8")
    return path


def test_style_commands(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # storage.path 是相对路径，数据库落在临时目录
    config = str(_config_path(tmp_path))
    assert main(["style", "list", "--config", config]) == 0
    assert "暂无风格版本" in capsys.readouterr().out

    database = Database("data/bot.db")
    database.save_style('{"tone":"轻松"}', "第一次进化", now=1)
    database.save_style('{"tone":"沉稳"}', "第二次进化", now=2)
    database.set_style_version(2)
    database.close()

    assert main(["style", "list", "--config", config]) == 0
    assert "第二次进化" in capsys.readouterr().out
    assert main(["style", "show", "--version", "1", "--config", config]) == 0
    assert "第一次进化" in capsys.readouterr().out
    assert main(["style", "rollback", "--to", "1", "--config", config]) == 0
    database = Database("data/bot.db")
    assert database.active_style_version() == 1
    assert main(["style", "evolve", "--now", "--config", config]) == 0
    assert float(database.get_setting("evolve_force_at")) > 0
    database.close()


def test_invalid_config_exits_with_2(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"groups": ["bad"]}, allow_unicode=True), encoding="utf-8")
    assert main(["check", "--config", str(path)]) == 2
    assert "配置错误" in capsys.readouterr().err
