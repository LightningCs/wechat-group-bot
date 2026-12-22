"""命令行入口：run / check / groups list / style list|show|rollback|evolve。"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from wechat_group_bot.agent.chatter import ChatterService
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.qa import AnswerService
from wechat_group_bot.agent.welcome import WelcomeService
from wechat_group_bot.adapter.wechatauto_replica import (
    WechatautoReplicaAdapter,
    list_detected_accounts,
)
from wechat_group_bot.config import ConfigError, load_config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.runner import Runner
from wechat_group_bot.storage.db import Database

log = logging.getLogger("wechat_group_bot.cli")

# 日志文件按大小轮转：常驻进程若只往一个文件追加，日志会一直增长直到占满磁盘
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3


def setup_logging(log_path: str) -> None:
    """让本程序的日志同时输出到控制台和按大小轮转的日志文件。

    处理器挂在 wechat_group_bot 自己的记录器上，而不是用 basicConfig 挂在根记录器上：
    接入层延迟导入的 wechatauto 在首次导入时会清空根记录器的全部处理器并换成它自己的，
    挂在根记录器上的文件处理器会随之丢失，日志文件就永远是空的。
    """
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    handlers = (
        logging.StreamHandler(),
        RotatingFileHandler(log_path, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT, encoding="utf-8"),
    )
    bot_logger = logging.getLogger("wechat_group_bot")
    bot_logger.setLevel(logging.INFO)
    # 本程序的日志只由上面的处理器输出，不再转发到根记录器：根记录器上可能还有别的控制台处理器，转发会在控制台重复输出
    bot_logger.propagate = False
    for handler in handlers:
        handler.setFormatter(formatter)
        bot_logger.addHandler(handler)


def _open_db(cfg) -> Database:
    return Database(cfg.storage_path)


def _adapter_for(cfg) -> WechatautoReplicaAdapter:
    # 配置了 bot.account 就只读写该账号的数据目录；留空时交给库自动识别
    return WechatautoReplicaAdapter(account=cfg.account or None, media_dir=cfg.media_dir)


def _llm_for(cfg) -> LLMClient:
    return LLMClient(cfg.llm_base_url, cfg.llm_model, cfg.llm_timeout_seconds, cfg.llm_api_key,
                     cfg.llm_vision_model)


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    setup_logging(cfg.log_path)
    adapter = _adapter_for(cfg)
    ok, detail = adapter.check()
    if not ok:
        # 微信未登录或数据库不可读时直接提示，而不是在后台循环里反复报错
        print(f"无法连接微信数据库：{detail}。请确认微信已登录后再启动。", file=sys.stderr)
        log.error("[cli] adapter_check_failed error=%s", detail)
        return 1
    db = _open_db(cfg)
    llm = _llm_for(cfg)
    limiter = RateLimiter(cfg)
    qa = AnswerService(db, adapter, llm, cfg, limiter)
    evolver = Evolver(db, llm, cfg)
    welcome = WelcomeService(db, adapter, llm, cfg, limiter)
    # 活跃服务自带独立的限流器（每小时上限取 chatter.max_per_hour）：主动发言不占用问答的发送额度
    chatter = ChatterService(db, adapter, llm, cfg)
    try:
        # 限流器与 AnswerService、WelcomeService 共用同一个实例：启动时恢复的限流计数才会作用到实际发送上，
        # 欢迎语也才会和问答共用每分钟、每小时的发送额度
        Runner(cfg, db, adapter, qa, evolver, limiter, welcome=welcome, chatter=chatter).run_forever()
    except KeyboardInterrupt:
        log.info("[cli] stopped")
    finally:
        db.close()
    return 0


def cmd_check(args) -> int:
    cfg = load_config(args.config)
    adapter = _adapter_for(cfg)
    llm = _llm_for(cfg)
    results = [("微信数据库", *adapter.check()), ("模型网关", *llm.check())]
    for name, ok, detail in results:
        print(f"[{'通过' if ok else '失败'}] {name}：{detail}")
    if not cfg.llm_vision_model:
        # 没有单独配置视觉模型时，带图片的请求会发给 llm.model；它若不支持图片输入，带图的提问只能退回纯文字回答。
        # 这一点要到带图提问时才暴露，检查环境时先提示出来
        print(f"提示：未配置 llm.vision_model，提问附带的图片将发送给模型 {cfg.llm_model}，请确认它支持图片输入。")
    _print_detected_accounts(cfg)
    return 0 if all(ok for _, ok, _ in results) else 1


def _print_detected_accounts(cfg) -> None:
    """展示本机的微信账号目录；多个账号且未显式指定时给出提示，避免程序绑定到错误的账号。"""
    try:
        accounts = list_detected_accounts()
    except Exception as exc:
        log.warning("[cli] list_accounts_failed error=%s: %s", type(exc).__name__, exc)
        return
    print(f"本机的微信账号目录（{len(accounts)} 个）：")
    for item in accounts:
        print(f"  {item.get('account', '')}  wxid={item.get('wxid', '')}")
    if not cfg.account and len(accounts) > 1:
        print("提示：本机有多个账号，建议在 config.yaml 的 bot.account 中填入作为智能体的账号目录名。")
    elif cfg.account:
        print(f"当前指定 bot.account={cfg.account}")


def cmd_groups(args) -> int:
    cfg = load_config(args.config)
    adapter = _adapter_for(cfg)
    print(f"{'群 ID':<24} 群名")
    for group in adapter.list_groups():
        print(f"{group.group_id:<24} {group.name}")
    print(f"\n当前白名单：{', '.join(cfg.groups)}")
    return 0


def cmd_style(args) -> int:
    cfg = load_config(args.config)
    db = _open_db(cfg)
    try:
        if args.action == "list":
            styles = db.list_styles()
            if not styles:
                print("暂无风格版本")
            active = db.active_style_version()
            for style in styles:
                print(f"版本 {style['version']}{'（当前生效）' if style['version'] == active else ''}：{style['rationale']}")
        elif args.action == "show":
            saved = db.get_style(args.version)
            if saved is None:
                print(f"没有版本 {args.version}")
                return 1
            print(f"版本 {args.version}\n改动原因：{saved[1]}\n{saved[0]}")
        elif args.action == "rollback":
            if db.get_style(args.to) is None:
                print(f"没有版本 {args.to}")
                return 1
            db.set_style_version(args.to)
            print(f"已切换到版本 {args.to}，下一次回答立即生效")
        elif args.action == "evolve":
            Evolver(db, None, cfg).request_run(time.time())
            print("已登记一次手动进化：若程序正在运行，下一轮轮询就会执行；否则在下次启动时执行")
    finally:
        db.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wechat_group_bot", description="微信群智能体")
    sub = parser.add_subparsers(dest="command", required=True)
    # --config 只加在叶子命令上：argparse 不允许把父命令的参数写在子命令之后，
    # 而「groups list --config x」这种写法要求由叶子解析器识别它
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="config.yaml")
    run = sub.add_parser("run", help="启动常驻服务", parents=[common])
    check = sub.add_parser("check", help="检查微信与模型网关", parents=[common])
    groups = sub.add_parser("groups", help="群相关命令")
    style = sub.add_parser("style", help="风格版本管理")
    group_sub = groups.add_subparsers(dest="action", required=True)
    group_sub.add_parser("list", help="列出群名与群 ID", parents=[common])
    style_sub = style.add_subparsers(dest="action", required=True)
    style_sub.add_parser("list", help="列出风格版本", parents=[common])
    show = style_sub.add_parser("show", help="查看某个版本", parents=[common])
    show.add_argument("--version", type=int, required=True)
    rollback = style_sub.add_parser("rollback", help="回退到某个版本", parents=[common])
    rollback.add_argument("--to", type=int, required=True)
    evolve = style_sub.add_parser("evolve", help="登记一次手动进化", parents=[common])
    evolve.add_argument("--now", action="store_true", required=True)

    run.set_defaults(func=cmd_run)
    check.set_defaults(func=cmd_check)
    groups.set_defaults(func=cmd_groups, action="list")
    style.set_defaults(func=cmd_style)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
