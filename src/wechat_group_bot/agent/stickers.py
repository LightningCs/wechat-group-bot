"""表情包库：扫描目录里的图片、用看图模型为每张图生成描述与标签，并给模型提供可以选用的表情清单。

微信 4.x 把表情包内容加密存放，无法从消息里取出表情文件，所以表情包库由需求方维护：
把 GIF、PNG 等图片放进 stickers.dir。这里为新文件建立索引（一句描述 + 若干标签），
回复流程（问答、对话窗口回复、主动发言）再把清单交给模型，由模型决定发哪一张。
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from PIL import Image

from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.config import Config
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.images import encode_image, jpeg_data_url
from wechat_group_bot.utils.text import strip_code_fence

log = logging.getLogger("wechat_group_bot.stickers")

# 微信发送图片与看图模型都支持的格式；GIF 以动图发送，其余按静态图片处理
SUPPORTED_SUFFIXES = frozenset({".gif", ".png", ".jpg", ".jpeg", ".webp"})

DESCRIBE_PROMPT = (
    "你是一个表情包整理助手。请看这张表情图，用一句简短的中文描述它表达的内容或情绪（不超过 30 个字），"
    "并给出 3 到 6 个便于检索的中文标签（如情绪、动作、角色、适用的聊天场合）。"
    '只输出一个 JSON 对象，格式：{"description": "……", "tags": ["……"]}，不要输出其他文字。'
)
DESCRIBE_REQUEST = "描述这张表情图。"

# 描述失败的文件按指数退避重试：连续失败的次数越多，间隔越长（10 分钟 → 20 分钟 → 40 分钟 …，最长 6 小时）。
# 看图模型持续故障（网关不可用、模型不支持看图）时，每个扫描间隔都把同一批文件重新交给模型只会白白消耗额度
DESCRIBE_RETRY_BASE_SECONDS = 10 * 60
DESCRIBE_RETRY_MAX_SECONDS = 6 * 3600

# 系统提示词里表情包清单的说明。格式必须与 utils/text.parse_sticker_requests 认可的写法一致
_CATALOG_HEADER = (
    "【表情包】\n"
    "下面是可以发给群里的表情包，每行是「编号：描述（标签）」。想发哪一张，就在回复里单独写一行「[表情: 编号]」，"
    "例如「[表情: 3]」；也可以只写这一行、不写文字。每条回复最多附带 {0} 张，要贴合聊天的情绪，没有合适的就不发。"
)


def _parse_description(reply: str) -> tuple[str, list[str]]:
    """解析看图模型的回复，返回 (描述, 标签)；内容不是要求的 JSON 时抛出 ValueError。

    模型偶尔会在 JSON 外面包一层 ``` 围栏，所以先去掉围栏再解析。
    """
    data = json.loads(strip_code_fence(reply))
    if (not isinstance(data, dict) or not isinstance(data.get("description"), str)
            or not isinstance(data.get("tags"), list) or not all(isinstance(tag, str) for tag in data["tags"])):
        raise ValueError('描述必须是 {"description": "…", "tags": ["…"]} 形式的 JSON 对象')
    description = data["description"].strip()
    tags = [tag.strip() for tag in data["tags"] if tag.strip()]
    if not description:
        raise ValueError("description 不能为空")
    return description, tags


def _image_size(path: Path) -> tuple[int, int]:
    """打开一张图片、解码第一帧并返回它的尺寸；图片损坏或不是图片时抛出异常，由调用方记录原因。

    只读文件头的话，被截断的图片要到交给模型时才暴露，所以在这里真正解码；动图也只看第一帧。
    """
    with Image.open(path) as image:
        size = image.size
        image.load()
    return size


class StickerLibrary:
    """扫描间隔按调用方传入的 now 计算；扫描耗时（时间预算）用注入的 clock 计算（默认是单调时钟，
    只用来比较先后与长短）。两者都可以替换成假时钟，便于测试。

    「上次扫描的时刻」与各文件的失败退避状态都只保存在内存里：程序每次启动后的第一次扫描不受间隔限制
    （相当于启动时扫描一次），启动前描述失败的文件也会在启动后的第一次扫描里重试。
    """

    def __init__(self, db: Database, llm: LLMClient, cfg: Config, clock: Callable[[], float] = time.monotonic):
        self._db = db
        self._llm = llm
        self._cfg = cfg
        self._dir = Path(cfg.stickers_dir)
        self._clock = clock
        self._last_scan: float | None = None
        # 描述失败的文件：{文件名: (连续失败次数, 下次重试时刻)}，见 _defer
        self._failures: dict[str, tuple[int, float]] = {}

    def scan(self, now: float, force: bool = False) -> int:
        """扫描表情包目录，为还没建立索引的文件生成描述与标签，返回本次成功建立索引的文件数。

        表情包库关闭（stickers.enabled 为 false）时不扫描：不为目录里的文件调用模型。
        距上次扫描不足 stickers.scan_interval_minutes 时不扫描，force 为 True 时不看间隔。
        目录不存在时返回 0：还没有放入任何表情时，目录本来就不存在。
        单次扫描为新文件建立索引的时间不超过 stickers.scan_budget_seconds（但至少处理一个文件）：
        没处理完的文件留给下一次扫描。
        单个文件出错（图片损坏、模型调用失败、返回的内容不合法）只影响这个文件，不影响其他文件；
        描述失败的文件按指数退避重试（见 _defer）。
        """
        if not self._cfg.stickers_enabled:
            return 0
        return self._scan(now, force)

    def catalog(self) -> list[dict]:
        """可以交给模型挑选的表情（已建立索引的），每项含 id、description、tags；按编号升序，最多 stickers.max_candidates 个。

        表情包库关闭时返回空清单：模型拿不到清单就不会请求表情，行为与没有表情包库时一致。
        """
        if not self._cfg.stickers_enabled:
            return []
        rows = [row for row in self._db.list_stickers() if row["description"]]
        return [{"id": row["id"], "description": row["description"], "tags": row["tags"]}
                for row in rows[: self._cfg.stickers_max_candidates]]

    def path_of(self, sticker_id: int) -> str | None:
        """某个编号的表情图片的文件路径；编号不存在，或文件已经不在目录里时返回 None。"""
        row = self._db.get_sticker(sticker_id)
        if row is None:
            return None
        path = self._dir / row["file_name"]
        return str(path) if path.is_file() else None

    def render_catalog(self, catalog: list[dict]) -> str:
        """把清单渲染成系统提示词里的一段文字：用法说明，加上每行「编号：描述（标签）」；空清单返回空串。"""
        if not catalog:
            return ""
        lines = [f"{item['id']}：{item['description']}" + (f"（{'、'.join(item['tags'])}）" if item["tags"] else "")
                 for item in catalog]
        return "\n".join([_CATALOG_HEADER.format(self._cfg.stickers_max_per_reply), *lines])

    def add(self, sources: list[str], now: float) -> tuple[list[str], int]:
        """把图片文件复制进表情包库目录并立即建立索引，返回 (复制进来的文件名（按传入顺序）, 本次建立索引的文件数)。

        这是管理命令（stickers add）用的：不看扫描间隔，也不受 stickers.enabled 影响——
        用户可能先把表情整理进库、之后再打开开关。
        只复制受支持的图片格式；目录里已经有同名文件时不覆盖（同名文件可能已被索引并在使用，
        覆盖会让已有的描述与图片对不上）；源文件不存在或复制失败时跳过，并记录日志（复制中途失败留下的
        不完整文件会删掉）。复制进来的文件先确认能解码：读不出内容的文件不留在库里，也不算「已复制」。
        建立索引的是整个目录（包括之前描述失败、已到重试时间的文件），所以建立索引的文件数可能多于复制的个数；
        复制的文件较多、超出单次扫描的时间预算时，其余文件在之后的扫描里继续建立索引。
        """
        self._dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for source in map(Path, sources):
            if source.suffix.lower() not in SUPPORTED_SUFFIXES:
                log.warning("[stickers] add_unsupported_format file=%s", source.name)
                continue
            target = self._dir / source.name
            if target.exists():
                log.warning("[stickers] add_name_conflict file=%s", source.name)
                continue
            try:
                shutil.copy2(source, target)
            except OSError as exc:
                # 源文件不存在、没有读权限、磁盘已满等：只跳过这一个文件，其余的照常复制。
                # 复制中途失败会留下写了一半的目标文件：删掉它，否则下一次扫描会把它当成一张损坏的图片，每次都记一条告警
                self._discard(target, "add_copy_failed", exc, logging.ERROR)
                continue
            try:
                # 复制进来的文件先确认能解码：后缀是图片、内容却不完整的文件（下载中断的 GIF 等）不留在库里，
                # 否则用户以为添加成功了，群里却永远发不出这张表情
                _image_size(target)
            except Exception as exc:
                self._discard(target, "add_unreadable_image", exc, logging.WARNING)
                continue
            copied.append(source.name)
        return copied, self._scan(now, force=True)

    @staticmethod
    def _discard(target: Path, event: str, exc: Exception, level: int) -> None:
        """记录一次添加失败（带文件名与原因），并删掉库里那个不能用的目标文件。"""
        log.log(level, "[stickers] %s file=%s error=%s: %s", event, target.name, type(exc).__name__, exc)
        try:
            target.unlink(missing_ok=True)
        except OSError as cleanup_error:
            # 目标文件删不掉时库里会留下一个坏文件：记下原因，排查「为什么每次扫描都有损坏图片的告警」时能找到它
            log.error("[stickers] add_cleanup_failed file=%s error=%s: %s",
                      target.name, type(cleanup_error).__name__, cleanup_error)

    # ---- 内部 ----
    def _scan(self, now: float, force: bool) -> int:
        if not force and self._last_scan is not None \
                and now - self._last_scan < self._cfg.stickers_scan_interval_minutes * 60:
            return 0
        started = self._clock()
        try:
            return self._scan_files(now, started)
        finally:
            # 「上次扫描时刻」记为这次扫描结束的时刻，而不是开始的时刻：扫描可能持续很久（时间预算），
            # 从开始时刻起算间隔的话，扫描刚结束就可能又到了下一次扫描。
            # 扫描途中出错时同样记录：否则主循环每一轮都会重新扫描、重复出错
            self._last_scan = now + max(0.0, self._clock() - started)

    def _scan_files(self, now: float, started: float) -> int:
        """列出目录并逐个为还没建立索引的文件生成描述，返回本次成功建立索引的文件数。

        started 是这次扫描开始的时刻（按注入的 clock）：每处理完一个文件，处理下一个之前检查时间预算。
        """
        if not self._dir.is_dir():
            return 0
        try:
            entries = [entry for entry in self._dir.iterdir() if entry.is_file()]
        except OSError as exc:
            log.error("[stickers] scan_failed dir=%s error=%s: %s", self._dir, type(exc).__name__, exc)
            return 0
        removed = self._db.prune_stickers(entry.name for entry in entries)
        indexed = self._db.sticker_file_names()
        # 上次没得到描述的文件沿用原来的记录重试，不重复登记
        pending = {row["file_name"]: row for row in self._db.list_stickers() if not row["description"]}
        # 文件已经不在目录里了，它的失败记录也就没有意义（否则只会一直占着内存）
        self._failures = {name: failures for name, failures in self._failures.items()
                          if name in {entry.name for entry in entries}}
        # 还需要处理的文件：受支持的图片格式、没有建立索引、也不在失败退避期内
        waiting = [path for path in sorted(entries, key=lambda entry: entry.name)
                   if path.suffix.lower() in SUPPORTED_SUFFIXES and path.name not in indexed
                   and not self._in_backoff(path.name, now)]
        created = 0
        budget = self._cfg.stickers_scan_budget_seconds
        for done, path in enumerate(waiting):
            if done and self._clock() - started >= budget:
                # 时间预算用完：剩下的文件留给下一次扫描。至少处理一个文件，否则预算再小也永远建立不了索引
                log.info("[stickers] scan_budget_exhausted dir=%s seconds=%s remaining=%s",
                         self._dir, budget, len(waiting) - done)
                break
            try:
                created += self._index(path, pending.get(path.name), now)
            except Exception as exc:
                # 单个文件处理途中抛出的异常（如数据库故障）不能让整次扫描中断：记录后继续处理下一个文件
                log.error("[stickers] index_failed file=%s error=%s: %s", path.name, type(exc).__name__, exc)
        log.info("[stickers] scanned dir=%s files=%s indexed=%s removed=%s",
                 self._dir, len(entries), created, removed)
        return created

    def _in_backoff(self, file_name: str, now: float) -> bool:
        """这个文件的描述上次失败后，是否还没到重试的时间。"""
        failures = self._failures.get(file_name)
        return failures is not None and now < failures[1]

    def _defer(self, file_name: str, now: float) -> None:
        """记下一次描述失败，并算出下次重试的时刻：连续失败的次数越多，间隔越长（指数退避，有上限）。"""
        failures = self._failures.get(file_name, (0, 0.0))[0] + 1
        delay = min(DESCRIBE_RETRY_BASE_SECONDS * 2 ** (failures - 1), DESCRIBE_RETRY_MAX_SECONDS)
        retry_at = now + delay
        self._failures[file_name] = (failures, retry_at)
        log.info("[stickers] describe_deferred file=%s failures=%s retry_after=%s",
                 file_name, failures, datetime.fromtimestamp(retry_at).strftime("%Y-%m-%d %H:%M:%S"))

    def _index(self, path: Path, pending: dict | None, now: float) -> int:
        """为一张还没建立索引的图片生成描述与标签；成功返回 1，失败返回 0（原因已经记录）。

        图片先登记、再交给模型描述：描述失败时留下一条描述为空的记录，之后按退避间隔重试
        （记录见 _scan_files 里的 pending，重试时间见 _defer）。
        损坏的图片无法交给模型，不登记；每次扫描都会记一条日志，直到文件被替换或删除。
        """
        try:
            width, height = _image_size(path)
        except Exception as exc:
            log.warning("[stickers] unreadable_image file=%s error=%s: %s", path.name, type(exc).__name__, exc)
            return 0
        if pending is None:
            sticker_id = self._db.add_sticker(path.name, "", [], width, height, int(path.suffix.lower() == ".gif"), now)
        else:
            sticker_id = pending["id"]
        described = self._describe(path)
        if described is None:
            # 这次没得到描述：按指数退避安排重试（见 _defer），不在紧接着的扫描里立刻重试
            self._defer(path.name, now)
            return 0
        self._failures.pop(path.name, None)
        self._db.update_sticker(sticker_id, *described)
        return 1

    def _describe(self, path: Path) -> tuple[str, list[str]] | None:
        """调用看图模型得到一张表情的 (描述, 标签)；失败时返回 None，原因记录在日志里。"""
        # 与提问附带的图片一样，先压缩并转成 JPEG 再交给模型
        data = encode_image(str(path))
        if data is None:
            log.warning("[stickers] image_too_large file=%s", path.name)
            return None
        image_url = jpeg_data_url(data)
        try:
            reply = self._llm.chat(DESCRIBE_PROMPT, [{"role": "user", "content": [
                {"type": "text", "text": DESCRIBE_REQUEST},
                {"type": "image_url", "image_url": {"url": image_url}}]}])
            return _parse_description(reply)
        except Exception as exc:
            # 模型调用出错，或返回的内容不是要求的 JSON：都按「这次没得到描述」处理，记录保留，下次扫描重试
            log.warning("[stickers] describe_failed file=%s error=%s: %s", path.name, type(exc).__name__, exc)
            return None
