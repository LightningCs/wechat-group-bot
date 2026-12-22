import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace

import yaml
from PIL import Image

from tests.helpers import BASE_CONFIG, FakeLLM, install_fake_gateway, png_bytes
from wechat_group_bot import cli
from wechat_group_bot.agent.chatter import ChatterService
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.agent.welcome import WelcomeService
from wechat_group_bot.cli import main, setup_logging
from wechat_group_bot.config import load_config
from wechat_group_bot.storage.db import Database


def _config_path(tmp_path, **overrides):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**BASE_CONFIG, **overrides}, allow_unicode=True), encoding="utf-8")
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


def test_check_hints_when_images_will_be_sent_to_the_main_model(tmp_path, capsys, monkeypatch):
    # 没有单独配置视觉模型时，带图片的提问会发给 llm.model：check 命令要提示这个模型必须支持图片输入，
    # 否则用户要到带图提问失败（并退回纯文字）时才发现
    monkeypatch.setattr(cli, "_adapter_for", lambda cfg: SimpleNamespace(check=lambda: (True, "ok")))
    monkeypatch.setattr(cli, "_llm_for", lambda cfg: _fake_llm())
    monkeypatch.setattr(cli, "list_detected_accounts", lambda: [])
    config = str(_config_path(tmp_path))
    assert main(["check", "--config", config]) == 0
    out = capsys.readouterr().out
    assert "llm.vision_model" in out and "m1" in out and "支持图片输入" in out
    # 配置了视觉模型：带图的请求发给它，不再提示
    config = str(_config_path(tmp_path, llm={"model": "m1", "vision_model": "v1"}))
    assert main(["check", "--config", config]) == 0
    assert "支持图片输入" not in capsys.readouterr().out


def _fake_llm(vision_ok=True, reason=""):
    """不依赖外部环境的替身模型网关：网关检查通过；视觉探测按参数返回通过或失败。"""
    return SimpleNamespace(check=lambda: (True, "ok"),
                           check_vision=lambda: (vision_ok, "ok" if vision_ok else reason))


def test_check_probes_whether_the_vision_model_can_see_images(tmp_path, capsys, monkeypatch):
    # check 命令除了检查微信数据库与模型网关，还实际发一张测试图片给视觉模型：网关正常、视觉模型却看不了图
    # （模型不存在、不支持图片输入）的情况，要到带图提问时才会暴露，检查环境时就该发现
    monkeypatch.setattr(cli, "_adapter_for", lambda cfg: SimpleNamespace(check=lambda: (True, "账号 wxid_me")))
    monkeypatch.setattr(cli, "_llm_for", lambda cfg: _fake_llm(vision_ok=False, reason="RuntimeError: model v1 not found"))
    monkeypatch.setattr(cli, "list_detected_accounts", lambda: [])
    config = str(_config_path(tmp_path, llm={"model": "m1", "vision_model": "v1"}))
    assert main(["check", "--config", config]) == 1
    out = capsys.readouterr().out
    assert "[通过] 微信数据库：账号 wxid_me" in out and "[通过] 模型网关：ok" in out
    assert "[失败] 视觉模型：RuntimeError: model v1 not found" in out

    # 视觉探测通过时三项都通过，退出码为 0
    monkeypatch.setattr(cli, "_llm_for", lambda cfg: _fake_llm())
    assert main(["check", "--config", config]) == 0
    assert "[通过] 视觉模型：" in capsys.readouterr().out


def test_check_keeps_going_when_a_check_raises(tmp_path, capsys, monkeypatch):
    # 某一项检查自己抛出了异常（不应发生，但也不能因此看不到其他项的结果）：记为失败并继续
    def broken_vision_probe():
        raise RuntimeError("探测出错")

    monkeypatch.setattr(cli, "_adapter_for", lambda cfg: SimpleNamespace(check=lambda: (True, "ok")))
    monkeypatch.setattr(cli, "_llm_for",
                        lambda cfg: SimpleNamespace(check=lambda: (True, "ok"), check_vision=broken_vision_probe))
    monkeypatch.setattr(cli, "list_detected_accounts", lambda: [])
    assert main(["check", "--config", str(_config_path(tmp_path))]) == 1
    out = capsys.readouterr().out
    assert "[通过] 微信数据库：ok" in out and "[失败] 视觉模型：RuntimeError: 探测出错" in out


def _run_with_setup_logging(tmp_path, action) -> list[str]:
    """执行 setup_logging 后运行 action，返回日志目录里的文件名（已排序）。

    setup_logging 改动的是进程级的日志配置，action 里也可能改动根记录器：
    测完把涉及的记录器精确还原，并关闭本次打开的日志文件（Windows 上文件不关闭，临时目录无法清理）。
    """
    log_dir = tmp_path / "logs"
    saved = [(lg, lg.handlers[:], lg.level, lg.propagate) for lg in (logging.getLogger(), logging.getLogger("wechat_group_bot"))]
    try:
        setup_logging(str(log_dir / "bot.log"))
        action()
    finally:
        for logger, handlers, level, propagate in saved:
            for handler in logger.handlers[:]:
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
            logger.handlers[:] = handlers
            logger.setLevel(level)
            logger.propagate = propagate
    return sorted(p.name for p in log_dir.iterdir())


def test_log_file_is_rotated_by_size(tmp_path):
    # 日志按大小轮转（单个 5 MB，保留 3 份备份）：常驻进程若只往一个文件追加，日志会一直增长直到占满磁盘
    limits = {}

    def write_oversized_line():
        logger = logging.getLogger("wechat_group_bot.rotation")
        # 先写一行普通日志：标准库不会轮转空文件（Python 3.12 起），只有非空文件超过上限才轮转
        logger.info("first line")
        logger.info("x" * (5 * 1024 * 1024 + 100))
        rotating = next(h for h in logging.getLogger("wechat_group_bot").handlers
                        if isinstance(h, RotatingFileHandler))
        limits["size, backups"] = (rotating.maxBytes, rotating.backupCount)

    # 轮转参数在 action 里记下来：helper 返回时已经关闭并移除了日志处理器
    assert _run_with_setup_logging(tmp_path, write_oversized_line) == ["bot.log", "bot.log.1"]
    log_dir = tmp_path / "logs"
    # 轮转前的内容进了备份文件，超长的那一行写在新文件里
    assert "first line" in (log_dir / "bot.log.1").read_text(encoding="utf-8")
    assert "first line" not in (log_dir / "bot.log").read_text(encoding="utf-8")
    assert limits["size, backups"] == (5 * 1024 * 1024, 3)


def test_log_handlers_survive_root_logger_being_cleared(tmp_path, capsys):
    # 接入层延迟导入的 wechatauto 在首次导入时会清空根记录器上的全部处理器、换成它自己的。
    # 本程序的日志处理器如果挂在根记录器上会随之丢失，logs/bot.log 永远是空的。
    # 这里直接模拟「根记录器被清空」，不在单元测试里导入真实库
    def clear_root_handlers():
        root = logging.getLogger()
        for handler in root.handlers[:]:
            root.removeHandler(handler)
        root.addHandler(logging.NullHandler())
        root.setLevel(logging.DEBUG)
        logging.getLogger("wechat_group_bot.runner").info("[runner] after_root_cleared")

    assert _run_with_setup_logging(tmp_path, clear_root_handlers) == ["bot.log"]
    log_text = (tmp_path / "logs" / "bot.log").read_text(encoding="utf-8")
    assert "[runner] after_root_cleared" in log_text
    # 控制台输出且只输出一次：本程序的日志不再转发到根记录器
    assert capsys.readouterr().err.count("[runner] after_root_cleared") == 1


def test_attachment_settings_reach_adapter_and_llm(tmp_path, monkeypatch):
    # 这两项配置只在命令行入口处传递：漏传不会报错，但附件会下载到库的默认目录、带图片的请求会发错模型
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(
        {**BASE_CONFIG, "llm": {"model": "m1", "vision_model": "v1"}, "storage": {"media_dir": "tmp_media"}},
        allow_unicode=True), encoding="utf-8")
    cfg = load_config(path)
    assert cli._adapter_for(cfg)._media_dir == "tmp_media"
    calls = install_fake_gateway(monkeypatch)
    cli._llm_for(cfg).chat("人设", [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])
    assert [call["model"] for call in calls] == ["v1"]


def test_run_passes_a_welcome_service_to_the_runner(tmp_path, monkeypatch):
    # 欢迎服务只在命令行入口处组装：漏传不会报错，但新成员入群后永远收不到欢迎语。
    # 微信接入层用不依赖外部环境的替身，主循环一启动就停止
    created = {}

    class RecordingRunner:
        def __init__(self, *args, **kwargs):
            created.update(args=args, kwargs=kwargs)

        def run_forever(self):
            raise KeyboardInterrupt  # 相当于启动后立刻按下 Ctrl+C

    monkeypatch.setattr(cli, "setup_logging", lambda log_path: None)
    monkeypatch.setattr(cli, "_adapter_for", lambda cfg: SimpleNamespace(check=lambda: (True, "ok")))
    monkeypatch.setattr(cli, "_open_db", lambda cfg: Database(str(tmp_path / "bot.db")))
    monkeypatch.setattr(cli, "Runner", RecordingRunner)
    assert main(["run", "--config", str(_config_path(tmp_path))]) == 0
    welcome = created["kwargs"].get("welcome")
    assert isinstance(welcome, WelcomeService)
    # 欢迎语与问答共用限流：欢迎服务拿到的限流器，必须就是传给主循环（第 6 个位置参数）、问答服务在用的那一个
    assert welcome._limiter is created["args"][5]


def test_run_passes_a_chatter_service_with_its_own_rate_limiter_to_the_runner(tmp_path, monkeypatch):
    # 活跃服务只在命令行入口处组装：漏传不会报错，但群里永远不会有主动发言
    created = {}

    class RecordingRunner:
        def __init__(self, *args, **kwargs):
            created.update(args=args, kwargs=kwargs)

        def run_forever(self):
            raise KeyboardInterrupt  # 相当于启动后立刻按下 Ctrl+C

    config = str(_config_path(tmp_path, chatter={"max_per_hour": 4, "burst_gap_seconds": 9}))
    monkeypatch.setattr(cli, "setup_logging", lambda log_path: None)
    monkeypatch.setattr(cli, "_adapter_for", lambda cfg: SimpleNamespace(check=lambda: (True, "ok")))
    monkeypatch.setattr(cli, "_open_db", lambda cfg: Database(str(tmp_path / "bot.db")))
    monkeypatch.setattr(cli, "Runner", RecordingRunner)
    assert main(["run", "--config", config]) == 0
    chatter = created["kwargs"].get("chatter")
    assert isinstance(chatter, ChatterService)
    # 主动发言不占问答额度：活跃服务的限流器必须独立于问答限流器（传给主循环的第 6 个位置参数），
    # 每小时上限取 chatter.max_per_hour，发送间隔取 chatter.burst_gap_seconds
    answer_limiter, chatter_limiter = created["args"][5], chatter._limiter
    assert chatter_limiter is not answer_limiter
    assert chatter_limiter.wait_seconds() == 9
    # 窗口内回复计入问答的每小时额度：converse 用的发送器建在与问答共用的那个限流器上
    assert chatter._reply_sender._limiter is answer_limiter
    for _ in range(4):
        chatter_limiter.record("1@chatroom", 1.0)
    assert chatter_limiter.check("1@chatroom", 2.0) == (False, "hourly")
    assert answer_limiter.check("1@chatroom", 2.0) == (True, "")


# ---- 表情包 ----

def test_sticker_commands(tmp_path, capsys, monkeypatch):
    # stickers list / add / remove 三个子命令：--config 写在叶子命令上（与现有结构一致）
    monkeypatch.chdir(tmp_path)
    config = str(_config_path(tmp_path, stickers={"dir": "stickers"}))
    assert main(["stickers", "list", "--config", config]) == 0
    assert "表情包库是空的" in capsys.readouterr().out

    source = tmp_path / "downloads"
    source.mkdir()
    (source / "cat.png").write_bytes(png_bytes())
    Image.new("RGB", (4, 4)).save(source / "dog.gif", format="GIF")
    (source / "notes.txt").write_text("hello", encoding="utf-8")
    # 建立索引要用看图模型：换成按顺序返回描述的假模型
    monkeypatch.setattr(cli, "_llm_for", lambda cfg: FakeLLM(
        '{"description": "一只猫", "tags": ["猫"]}', '{"description": "跳舞的狗", "tags": ["狗", "跳舞"]}'))
    added = [str(source / name) for name in ("cat.png", "dog.gif", "notes.txt")]
    assert main(["stickers", "add", "--config", config, *added]) == 0
    out = capsys.readouterr().out
    assert "已复制 2 个文件" in out and "2 个已建立索引" in out
    assert "notes.txt" in out  # 不支持的格式被跳过，并点名是哪个文件

    assert main(["stickers", "list", "--config", config]) == 0
    out = capsys.readouterr().out
    assert "1  一只猫（猫）" in out and "cat.png" in out
    assert "2  跳舞的狗（狗、跳舞）" in out and "dog.gif" in out
    # 每一项还列出图片的尺寸，动图加以标明
    assert "4×3" in out and "4×4 动图" in out

    # remove 删除索引，同时删除目录里的图片文件（文件留着的话，下次扫描又会被加回库里）
    assert main(["stickers", "remove", "--config", config, "1"]) == 0
    assert "已删除编号 1" in capsys.readouterr().out
    assert (tmp_path / "stickers" / "cat.png").exists() is False
    assert main(["stickers", "list", "--config", config]) == 0
    out = capsys.readouterr().out
    assert "跳舞的狗" in out and "一只猫" not in out
    # 再删一次：没有这个编号了
    assert main(["stickers", "remove", "--config", config, "1"]) == 1
    assert "没有编号 1" in capsys.readouterr().out


def test_sticker_remove_keeps_the_record_when_the_file_cannot_be_deleted(tmp_path, capsys, monkeypatch):
    # 先删图片文件、再删索引记录：文件删不掉（被占用、没有权限）时记录也要保留——
    # 否则文件还在目录里，下一次扫描又把它加回库里，用户会以为删除没有生效
    monkeypatch.chdir(tmp_path)
    config = str(_config_path(tmp_path, stickers={"dir": "stickers"}))
    library_dir = tmp_path / "stickers"
    library_dir.mkdir()
    (library_dir / "cat.png").write_bytes(png_bytes())
    database = Database("data/bot.db")
    database.add_sticker("cat.png", "一只猫", ["猫"], 4, 3, 0, 1)  # 库里已有一张表情
    assert [row["file_name"] for row in database.list_stickers()] == ["cat.png"]
    database.close()

    original_unlink = Path.unlink

    def unlink(path, *args, **kwargs):
        if path.name == "cat.png":
            raise PermissionError(13, "另一个程序正在使用此文件")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert main(["stickers", "remove", "--config", config, "1"]) == 1
    out = capsys.readouterr().out
    assert "未能删除" in out and "cat.png" in out
    database = Database("data/bot.db")
    assert [row["file_name"] for row in database.list_stickers()] == ["cat.png"]
    database.close()
    # 文件能删掉时：先删文件、再删记录
    monkeypatch.setattr(Path, "unlink", original_unlink)
    assert main(["stickers", "remove", "--config", config, "1"]) == 0
    assert not (library_dir / "cat.png").exists()
    database = Database("data/bot.db")
    assert database.list_stickers() == []
    database.close()

def test_recognize_received_setting_reaches_the_adapter(tmp_path):
    # 这项配置只在命令行入口处传递：漏传的话，打开了开关也不会去截图表情包
    cfg = load_config(_config_path(tmp_path, stickers={"recognize_received": True}))
    assert cli._adapter_for(cfg)._recognize_received is True
    assert cli._adapter_for(load_config(_config_path(tmp_path)))._recognize_received is False


def test_run_shares_one_sticker_library_between_qa_and_chatter(tmp_path, monkeypatch):
    # 表情包库只在命令行入口处组装：问答与活跃服务必须共用同一个库（同一份索引与清单），主循环靠它定期扫描
    created = {}

    class RecordingRunner:
        def __init__(self, *args, **kwargs):
            created.update(args=args, kwargs=kwargs)

        def run_forever(self):
            raise KeyboardInterrupt  # 相当于启动后立刻按下 Ctrl+C

    monkeypatch.setattr(cli, "setup_logging", lambda log_path: None)
    monkeypatch.setattr(cli, "_adapter_for", lambda cfg: SimpleNamespace(check=lambda: (True, "ok")))
    monkeypatch.setattr(cli, "_open_db", lambda cfg: Database(str(tmp_path / "bot.db")))
    monkeypatch.setattr(cli, "Runner", RecordingRunner)
    assert main(["run", "--config", str(_config_path(tmp_path))]) == 0
    library = created["kwargs"].get("stickers")
    assert isinstance(library, StickerLibrary)
    assert library._dir == Path("data/stickers")
    # 问答服务是传给主循环的第 4 个位置参数；活跃服务内部用问答服务的发送流程
    assert created["args"][3]._stickers is library
    assert created["kwargs"]["chatter"]._sender._stickers is library
