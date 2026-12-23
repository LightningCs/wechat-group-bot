"""命令行入口：run / check / groups list / style list|show|rollback|evolve / stickers list|add|remove。"""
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
from wechat_group_bot.agent.stickers import StickerLibrary
from wechat_group_bot.agent.welcome import WelcomeService
from wechat_group_bot.adapter.wechatauto_replica import (
    WechatautoReplicaAdapter,
    list_detected_accounts,
)
from wechat_group_bot.config import ConfigError, load_config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.runner import Runner
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.desktop import desktop_ready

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
    # 配置了 bot.account 就只读写该账号的数据目录；留空时交给库自动识别。
    # 识别收到的表情包（实验性）要操作微信窗口截图，由 stickers.recognize_received 决定是否开启
    return WechatautoReplicaAdapter(account=cfg.account or None, media_dir=cfg.media_dir,
                                    recognize_received=cfg.stickers_recognize_received)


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
    # 表情包库由问答与对话窗口服务共用（同一份索引与清单）；主循环靠它定期扫描表情包目录
    stickers = StickerLibrary(db, llm, cfg)
    # 发送前检查桌面是否可用（未熄屏、未锁屏）：不可用时等桌面恢复后再发，而不是当成发送失败丢掉回复
    qa = AnswerService(db, adapter, llm, cfg, limiter, stickers=stickers, desktop_ready=desktop_ready)
    evolver = Evolver(db, llm, cfg)
    welcome = WelcomeService(db, adapter, llm, cfg, limiter, desktop_ready=desktop_ready)
    # 对话窗口内的回复计入问答的每小时额度，传入问答与欢迎语共用的那个限流器
    chatter = ChatterService(db, adapter, llm, cfg, stickers=stickers, reply_limiter=limiter,
                             desktop_ready=desktop_ready)
    try:
        # 限流器与 AnswerService、WelcomeService 共用同一个实例：启动时恢复的限流计数才会作用到实际发送上，
        # 欢迎语也才会和问答共用每分钟、每小时的发送额度
        Runner(cfg, db, adapter, qa, evolver, limiter, welcome=welcome, chatter=chatter,
               stickers=stickers).run_forever()
    except KeyboardInterrupt:
        # run_forever 收到 Ctrl+C 后已经先停止了监听线程；监听线程不访问数据库，所以这里关闭数据库是安全的
        log.info("[cli] stopped")
    finally:
        db.close()
    return 0


def cmd_check(args) -> int:
    cfg = load_config(args.config)
    adapter = _adapter_for(cfg)
    llm = _llm_for(cfg)
    # 视觉探测实际发一张测试图片给视觉模型：网关正常、模型却看不了图的情况，要到带图提问时才会暴露
    checks = [("微信数据库", adapter.check), ("模型网关", llm.check), ("视觉模型", llm.check_vision)]
    results = []
    for name, check in checks:
        try:
            ok, detail = check()
        except Exception as exc:
            # 某一项检查自己出了错也不能让后面的检查结果看不到：记为失败，带着原因继续
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append((name, ok, detail))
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


def cmd_stickers(args) -> int:
    """表情包库管理：列出库中的表情、把图片复制进库并建立索引、按编号删除。"""
    cfg = load_config(args.config)
    db = _open_db(cfg)
    try:
        if args.action == "list":
            rows = db.list_stickers()
            if not rows:
                print(f"表情包库是空的（目录 {cfg.stickers_dir}）：把 GIF、PNG 等图片放进这个目录，"
                      "程序会在下一次扫描时建立索引；也可以用 stickers add <图片路径...> 添加。")
            for row in rows:
                # 描述为空表示这张图还没得到描述（看图模型调用失败或返回的内容不合法），下次扫描会重试
                description = (f"{row['description']}（{'、'.join(row['tags'])}）" if row["description"]
                               else "（等待建立索引）")
                # 尺寸与是否动图取自索引（扫描时从图片本身读出），方便核对库里的图片是否正常
                size = f"{row['width']}×{row['height']}" + (" 动图" if row["is_animated"] else "")
                print(f"{row['id']:>4}  {description}  {row['file_name']}  {size}")
        elif args.action == "add":
            copied, indexed = StickerLibrary(db, _llm_for(cfg), cfg).add(args.paths, time.time())
            print(f"已复制 {len(copied)} 个文件到 {cfg.stickers_dir}，其中 {indexed} 个已建立索引。")
            skipped = [Path(path).name for path in args.paths if Path(path).name not in copied]
            if skipped:
                # 每个被跳过的文件及原因记录在日志里（add_unsupported_format / add_name_conflict / add_copy_failed）
                print(f"跳过 {len(skipped)} 个：{', '.join(skipped)}"
                      "（不是支持的图片格式、库里已有同名文件，或文件无法读取）")
        elif args.action == "remove":
            row = db.get_sticker(args.sticker_id)
            if row is None:
                print(f"没有编号 {args.sticker_id}")
                return 1
            # 先删图片文件、再删索引记录：文件删不掉时记录也要保留，否则文件还在目录里，
            # 下一次扫描又会把它加回库里，用户会以为删除没有生效
            try:
                (Path(cfg.stickers_dir) / row["file_name"]).unlink(missing_ok=True)
            except OSError as exc:
                log.error("[cli] sticker_file_not_removed sticker_id=%s file=%s error=%s: %s",
                          row["id"], row["file_name"], type(exc).__name__, exc)
                print(f"图片文件 {row['file_name']} 未能删除，编号 {row['id']} 没有删除："
                      "请先关闭正在使用这个文件的程序，再重试。")
                return 1
            db.delete_sticker(row["id"])
            print(f"已删除编号 {row['id']}（{row['file_name']}）")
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
    stickers = sub.add_parser("stickers", help="表情包库管理")
    sticker_sub = stickers.add_subparsers(dest="action", required=True)
    sticker_sub.add_parser("list", help="列出库中的表情与描述", parents=[common])
    sticker_add = sticker_sub.add_parser("add", help="把图片复制进表情包库并立即建立索引", parents=[common])
    sticker_add.add_argument("paths", nargs="+", metavar="图片路径")
    sticker_remove = sticker_sub.add_parser("remove", help="删除一个表情（同时删除目录里的图片文件）",
                                            parents=[common])
    sticker_remove.add_argument("sticker_id", type=int, metavar="编号")

    run.set_defaults(func=cmd_run)
    check.set_defaults(func=cmd_check)
    groups.set_defaults(func=cmd_groups, action="list")
    style.set_defaults(func=cmd_style)
    stickers.set_defaults(func=cmd_stickers)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
