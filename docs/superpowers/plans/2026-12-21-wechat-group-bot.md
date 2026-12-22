# 微信群智能体（wechat-group-bot）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现一个常驻的 Python 服务，用闲置微信账号在白名单群里提供「被 @ 问答」和「关键词监控回复」，并让说话风格随聊天自动进化。

**Architecture:** 单进程轮询：微信接入层（封装 `wechatauto-replica`）读取群新消息 → 分发模块判断触发、关键词或仅作样本 → 问答/关键词模块经 magpie 网关调用大模型 → 接入层发送回复；SQLite 记录游标、问答、命中、风格版本与群聊样本；风格进化模块按计划复盘并改写风格档案。设计依据：`docs/superpowers/specs/2026-12-21-wechat-group-agent-design.md`。

**Tech Stack:** Python 3.12、uv、`wechatauto-replica>=1.3.0.12`、`openai`、`pyyaml`、`pytest`；微信 4.1.12+ Windows 客户端。

---

## 约定

- 所有命令在项目根目录 `D:\python_projects\wechat-group-bot` 执行。
- 时间一律用 epoch 秒；需要当前时间的地方都通过可注入的 `clock: Callable[[], float]` 获取，测试里用假时钟。
- 日志用标准库 `logging`，日志内容带模块前缀和业务键（`group_id`、`rule_id`、`style_version`），便于检索。
- 每个任务结束都要 `git commit`。

## 文件结构

| 文件 | 职责 |
|---|---|
| `pyproject.toml` | 依赖与 src 布局构建配置 |
| `config.example.yaml` | 配置示例 |
| `src/wechat_group_bot/models.py` | 接入层数据结构：`NewMessage`、`SendResult`、`GroupInfo` |
| `src/wechat_group_bot/config.py` | 配置加载、默认值与校验 |
| `src/wechat_group_bot/storage/db.py` | SQLite 访问（游标、问答、命中、风格版本、样本、设置） |
| `src/wechat_group_bot/utils/text.py` | 文本分段、去掉代码围栏 |
| `src/wechat_group_bot/core/ratelimit.py` | 免打扰、每分钟/每小时上限、随机间隔 |
| `src/wechat_group_bot/core/trigger.py` | @ 与前缀触发判断、提问时效 |
| `src/wechat_group_bot/core/keyword.py` | 关键词规则匹配与冷却 |
| `src/wechat_group_bot/core/dispatcher.py` | 单条消息的路由判断 |
| `src/wechat_group_bot/agent/llm_client.py` | OpenAI 兼容客户端（magpie 网关） |
| `src/wechat_group_bot/agent/persona.py` | 风格档案的校验与渲染、系统提示词与上下文组装 |
| `src/wechat_group_bot/agent/qa.py` | 问答流程、关键词回复生成、统一的发送流程 |
| `src/wechat_group_bot/agent/evolve.py` | 风格进化 |
| `src/wechat_group_bot/adapter/base.py` | 接入层接口 |
| `src/wechat_group_bot/adapter/fake.py` | 测试用假接入层 |
| `src/wechat_group_bot/adapter/wechatauto_replica.py` | 真实接入层 |
| `src/wechat_group_bot/runner.py` | 主循环 |
| `src/wechat_group_bot/cli.py`、`src/wechat_group_bot/__main__.py` | 命令行 |
| `tests/` | 单元测试 |

---

### Task 1: 项目骨架

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `config.example.yaml`, `src/wechat_group_bot/__init__.py`, `tests/__init__.py`
- Generate: `.python-version`（由 `uv python pin 3.12` 生成）

- [ ] **Step 1: 创建 `pyproject.toml`**

```toml
[project]
name = "wechat-group-bot"
version = "0.1.0"
description = "微信群智能体：被 @ 问答、关键词监控回复、说话风格自动进化"
requires-python = ">=3.12"
dependencies = [
  "wechatauto-replica>=1.3.0.12",
  "openai>=1.0",
  "pyyaml>=6.0",
]

[dependency-groups]
dev = ["pytest>=8.0"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/wechat_group_bot"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 2: 创建 `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
data/
logs/
config.yaml
```

- [ ] **Step 3: 创建 `config.example.yaml`**

```yaml
# 复制为 config.yaml 后按实际情况修改；config.yaml 不提交到 git
bot:
  nickname: "小助手"            # 智能体在群里显示的名称（@ 时使用）
  nicknames_by_group: {}       # 按群 ID 覆盖昵称，例如 {"123@chatroom": "群里的名字"}
qa:
  prefixes: ["问 ", "/ai"]     # 除 @ 以外的触发前缀
  mention_asker: true
  context_messages: 10
  anonymize_context: false
  max_question_age_minutes: 10
  max_reply_chars: 800
groups: ["12345@chatroom"]     # 白名单群 ID，用 `groups list` 查询
keywords: []                   # 规则格式见设计文档第 10 节
llm:
  base_url: "http://127.0.0.1:3425/v1"
  model: "auto/deepseek-v4.1-flash-1214"
  timeout_seconds: 60
  api_key: ""
evolve:
  time: "03:00"
  min_new_qa: 20
  chat_samples: 200
  qa_samples: 50
  keep_versions: 10
persona:
  system_prompt_base: |
    你是「小助手」，一个友好、可靠的群聊助手。
    只回答与群主题相关或日常能回答的问题；涉及隐私、违法违规的内容一律拒绝。
limit:
  per_group_hourly: 5
  per_group_per_minute: 1
  min_interval_seconds: [20, 60]
  quiet_hours: "23:00-08:00"
storage:
  path: "data/bot.db"
  chat_sample_retention_days: 30
  keyword_hit_retention_days: 30
log:
  path: "logs/bot.log"
```

- [ ] **Step 4: 创建包文件**

`src/wechat_group_bot/__init__.py` 与 `tests/__init__.py` 内容为空。

- [ ] **Step 5: 初始化环境并验证**

Run: `uv python pin 3.12`
Expected: 生成 `.python-version`。依赖库 `wechatauto-replica` 只在 Python 3.12 上做过验证，固定解释器版本可避免 uv 自动选用更新的 Python。
Run: `uv sync`
Expected: 生成 `.venv` 并安装依赖，无报错。
Run: `uv run python -c "import wechat_group_bot, wechatauto; print('ok')"`
Expected: 输出 `ok`。

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock .python-version .gitignore config.example.yaml src tests
git commit -m "chore: 项目骨架与依赖"
```

`uv sync` 生成的 `uv.lock` 一并提交，保证别处安装得到相同版本的依赖。

---

### Task 2: 数据模型与配置

**Files:**
- Create: `src/wechat_group_bot/models.py`, `src/wechat_group_bot/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_config.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.config'`。

- [ ] **Step 3: 实现 `models.py`**

```python
# src/wechat_group_bot/models.py
"""接入层与核心模块之间传递的数据结构。核心逻辑只认识这些类型，不接触第三方库。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NewMessage:
    """一条群消息。sort_seq 在同一群内单调递增，用作游标。"""
    group_id: str
    sort_seq: int
    sender_id: str
    sender_name: str
    is_self: bool
    is_system: bool
    text: str
    msg_time: int  # epoch 秒


@dataclass(frozen=True)
class SendResult:
    ok: bool
    error: str = ""


@dataclass(frozen=True)
class GroupInfo:
    group_id: str
    name: str
```

- [ ] **Step 4: 实现 `config.py`**

```python
# src/wechat_group_bot/config.py
"""配置加载与校验。

配置来自 YAML。这里负责补默认值，并在启动时把非法配置拦下来；
错误信息带字段名，便于直接定位到配置文件里的那一行。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

GROUP_ID_RE = re.compile(r"^\d+@chatroom$")
DEFAULT_LLM_BASE_URL = "http://127.0.0.1:3425/v1"


class ConfigError(ValueError):
    """配置非法。消息形如「字段名: 原因」。"""


@dataclass(frozen=True)
class KeywordRule:
    id: str
    match_type: str            # contains | regex
    pattern: str
    groups: tuple[str, ...]    # ("all",) 表示所有白名单群
    reply_type: str            # text | llm
    reply_text: str = ""
    reply_instruction: str = ""
    cooldown_minutes: int = 10
    regex: re.Pattern | None = field(default=None, compare=False, repr=False)

    def applies_to(self, group_id: str) -> bool:
        return "all" in self.groups or group_id in self.groups

    def matches(self, text: str) -> bool:
        if self.match_type == "contains":
            return self.pattern in text
        return self.regex is not None and self.regex.search(text) is not None


@dataclass(frozen=True)
class Config:
    nickname: str
    nicknames_by_group: dict[str, str]
    prefixes: tuple[str, ...]
    mention_asker: bool
    context_messages: int
    anonymize_context: bool
    max_question_age_minutes: int
    max_reply_chars: int
    groups: tuple[str, ...]
    keywords: tuple[KeywordRule, ...]
    llm_base_url: str
    llm_model: str
    llm_timeout_seconds: int
    llm_api_key: str
    evolve_time: str
    evolve_min_new_qa: int
    evolve_chat_samples: int
    evolve_qa_samples: int
    evolve_keep_versions: int
    system_prompt_base: str
    per_group_hourly: int
    per_group_per_minute: int
    min_interval_seconds: tuple[int, int]
    quiet_start_minute: int
    quiet_end_minute: int
    poll_interval_seconds: int
    poll_batch_size: int
    storage_path: str
    chat_sample_retention_days: int
    keyword_hit_retention_days: int
    log_path: str

    def nickname_for(self, group_id: str) -> str:
        return self.nicknames_by_group.get(group_id, self.nickname)


def _get(data: Any, *keys: str) -> Any:
    """按路径取必填项，缺失时抛出带字段名的错误。"""
    cur = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            raise ConfigError(f"{'.'.join(keys)}: 必填项缺失")
        cur = cur[k]
    return cur


def _get_opt(data: Any, keys: tuple[str, ...], default: Any) -> Any:
    cur = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _parse_quiet_hours(text: str) -> tuple[int, int]:
    m = re.match(r"^(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})$", str(text))
    if not m:
        raise ConfigError("limit.quiet_hours: 格式应为 HH:MM-HH:MM")
    start = int(m[1]) * 60 + int(m[2])
    end = int(m[3]) * 60 + int(m[4])
    if start == end:
        raise ConfigError("limit.quiet_hours: 起止时间不能相同")
    return start, end


def _load_rules(raw: Any) -> tuple[KeywordRule, ...]:
    rules: list[KeywordRule] = []
    seen: set[str] = set()
    for i, item in enumerate(raw or []):
        rid = str(_get(item, "id"))
        if rid in seen:
            raise ConfigError(f"keywords[{i}].id: 重复的规则 id「{rid}」")
        seen.add(rid)
        match_type = str(_get(item, "match", "type"))
        pattern = str(_get(item, "match", "pattern"))
        regex = None
        if match_type == "regex":
            try:
                regex = re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"keywords[{i}].match.pattern: 正则无法编译（{exc}）") from exc
        elif match_type != "contains":
            raise ConfigError(f"keywords[{i}].match.type: 只能是 contains 或 regex")
        reply_type = str(_get(item, "reply", "type"))
        if reply_type not in ("text", "llm"):
            raise ConfigError(f"keywords[{i}].reply.type: 只能是 text 或 llm")
        rule = KeywordRule(
            id=rid,
            match_type=match_type,
            pattern=pattern,
            groups=tuple(str(g) for g in (_get_opt(item, ("groups",), ["all"]) or ["all"])),
            reply_type=reply_type,
            reply_text=str(_get_opt(item, ("reply", "text"), "")),
            reply_instruction=str(_get_opt(item, ("reply", "instruction"), "")),
            cooldown_minutes=int(_get_opt(item, ("cooldown_minutes",), 10)),
            regex=regex,
        )
        if rule.reply_type == "text" and not rule.reply_text:
            raise ConfigError(f"keywords[{i}].reply.text: text 类型规则必须填写回复内容")
        if rule.reply_type == "llm" and not rule.reply_instruction:
            raise ConfigError(f"keywords[{i}].reply.instruction: llm 类型规则必须填写生成要求")
        rules.append(rule)
    return tuple(rules)


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    nickname = str(_get(raw, "bot", "nickname")).strip()
    if not nickname:
        # 空昵称会让触发词退化成单独的「@」，任何带 @ 的消息都会被当成提问
        raise ConfigError("bot.nickname: 不能为空")
    groups_raw = _get(raw, "groups")
    if not isinstance(groups_raw, list) or not groups_raw:
        raise ConfigError("groups: 不能为空")
    for g in groups_raw:
        if not GROUP_ID_RE.match(str(g)):
            raise ConfigError(f"groups: 「{g}」不是 xxxx@chatroom 格式")
    interval_raw = _get_opt(raw, ("limit", "min_interval_seconds"), [20, 60])
    lo, hi = int(interval_raw[0]), int(interval_raw[1])
    if lo > hi:
        raise ConfigError("limit.min_interval_seconds: 下界不能大于上界")
    keep = int(_get_opt(raw, ("evolve", "keep_versions"), 10))
    if keep < 1:
        raise ConfigError("evolve.keep_versions: 必须 ≥ 1")
    start, end = _parse_quiet_hours(_get_opt(raw, ("limit", "quiet_hours"), "23:00-08:00"))
    return Config(
        nickname=nickname,
        nicknames_by_group={str(k): str(v) for k, v in (_get_opt(raw, ("bot", "nicknames_by_group"), {}) or {}).items()},
        prefixes=tuple(str(p) for p in _get_opt(raw, ("qa", "prefixes"), [])),
        mention_asker=bool(_get_opt(raw, ("qa", "mention_asker"), True)),
        context_messages=int(_get_opt(raw, ("qa", "context_messages"), 10)),
        anonymize_context=bool(_get_opt(raw, ("qa", "anonymize_context"), False)),
        max_question_age_minutes=int(_get_opt(raw, ("qa", "max_question_age_minutes"), 10)),
        max_reply_chars=int(_get_opt(raw, ("qa", "max_reply_chars"), 800)),
        groups=tuple(str(g) for g in groups_raw),
        keywords=_load_rules(_get_opt(raw, ("keywords",), [])),
        llm_base_url=str(_get_opt(raw, ("llm", "base_url"), DEFAULT_LLM_BASE_URL)),
        llm_model=str(_get(raw, "llm", "model")),
        llm_timeout_seconds=int(_get_opt(raw, ("llm", "timeout_seconds"), 60)),
        llm_api_key=str(_get_opt(raw, ("llm", "api_key"), "")),
        evolve_time=str(_get_opt(raw, ("evolve", "time"), "03:00")),
        evolve_min_new_qa=int(_get_opt(raw, ("evolve", "min_new_qa"), 20)),
        evolve_chat_samples=int(_get_opt(raw, ("evolve", "chat_samples"), 200)),
        evolve_qa_samples=int(_get_opt(raw, ("evolve", "qa_samples"), 50)),
        evolve_keep_versions=keep,
        system_prompt_base=str(_get(raw, "persona", "system_prompt_base")),
        per_group_hourly=int(_get_opt(raw, ("limit", "per_group_hourly"), 5)),
        per_group_per_minute=int(_get_opt(raw, ("limit", "per_group_per_minute"), 1)),
        min_interval_seconds=(lo, hi),
        quiet_start_minute=start,
        quiet_end_minute=end,
        poll_interval_seconds=int(_get_opt(raw, ("poll", "interval_seconds"), 3)),
        poll_batch_size=int(_get_opt(raw, ("poll", "batch_size"), 30)),
        storage_path=str(_get_opt(raw, ("storage", "path"), "data/bot.db")),
        chat_sample_retention_days=int(_get_opt(raw, ("storage", "chat_sample_retention_days"), 30)),
        keyword_hit_retention_days=int(_get_opt(raw, ("storage", "keyword_hit_retention_days"), 30)),
        log_path=str(_get_opt(raw, ("log", "path"), "logs/bot.log")),
    )
```

- [ ] **Step 5: 运行测试确认通过**

Run: `uv run pytest tests/test_config.py -v`
Expected: 9 个测试全部 PASS。

- [ ] **Step 6: Commit**

```bash
git add src/wechat_group_bot/models.py src/wechat_group_bot/config.py tests/test_config.py
git commit -m "feat: 数据模型与配置加载校验"
```

---

### Task 3: 存储层

**Files:**
- Create: `src/wechat_group_bot/storage/__init__.py`（空文件）, `src/wechat_group_bot/storage/db.py`
- Test: `tests/test_db.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_db.py
import pytest

from wechat_group_bot.storage.db import Database


@pytest.fixture
def db(tmp_path):
    database = Database(str(tmp_path / "bot.db"))
    yield database
    database.close()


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
    db.prune(chat_days=0, hit_days=0, now=1000)
    assert db.count_chat_samples_since(0) == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_db.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.storage'`。

- [ ] **Step 3: 实现 `db.py`**

```python
# src/wechat_group_bot/storage/db.py
"""SQLite 访问层。

记录游标、问答、关键词命中、风格档案版本、群聊样本与设置；所有时间字段都是 epoch 秒。
风格档案的「当前生效版本」保存在 settings 表里，每次组装提示词时都会读取，
因此回退风格后不需要重启进程。
"""
from __future__ import annotations

import sqlite3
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

    def count_chat_samples_since(self, since: float) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM chat_sample WHERE created_at >= ?", (since,)
        ).fetchone()
        return int(row[0])

    def prune(self, chat_days: int, hit_days: int, now: float) -> None:
        self._conn.execute("DELETE FROM chat_sample WHERE created_at < ?", (now - chat_days * 86400,))
        self._conn.execute("DELETE FROM keyword_hit WHERE created_at < ?", (now - hit_days * 86400,))
        self._conn.commit()
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_db.py -v`
Expected: 5 个测试全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add src/wechat_group_bot/storage tests/test_db.py
git commit -m "feat: SQLite 存储层"
```

---

### Task 4: 文本工具与发送限流

**Files:**
- Create: `src/wechat_group_bot/utils/__init__.py`（空文件）, `src/wechat_group_bot/utils/text.py`, `src/wechat_group_bot/core/__init__.py`（空文件）, `src/wechat_group_bot/core/ratelimit.py`
- Test: `tests/test_ratelimit.py`

- [ ] **Step 1: 写失败测试与测试辅助模块**

```python
# tests/helpers.py
"""测试共用的配置与消息构造函数。"""
from datetime import datetime

import yaml

from wechat_group_bot.config import load_config
from wechat_group_bot.models import NewMessage

# 固定日期的本地正午：在任何时区都不落在免打扰时段内，测试不依赖运行机器的时区
TEST_NOW = datetime(2026, 12, 21, 12, 0).timestamp()

BASE_CONFIG = {
    "bot": {"nickname": "小助手"},
    "groups": ["1@chatroom"],
    "llm": {"model": "m1"},
    "persona": {"system_prompt_base": "你是小助手"},
    # 测试里把发送间隔设为 0，避免假时钟之外的等待
    "limit": {"min_interval_seconds": [0, 0]},
}


def write_config(tmp_path, **overrides):
    data = {**BASE_CONFIG, **overrides}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return load_config(path)


def msg(text, seq=1, sender="wxid_a", name="甲", group="1@chatroom",
        is_self=False, is_system=False, msg_time=TEST_NOW - 10):
    return NewMessage(group, seq, sender, name, is_self, is_system, text, msg_time)
```

```python
# tests/test_ratelimit.py
from datetime import datetime

from tests.helpers import write_config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.utils.text import split_text, strip_code_fence


def _ts(hour, minute=0):
    return datetime(2026, 12, 21, hour, minute).timestamp()


def test_quiet_hours_wrap_midnight(tmp_path):
    rl = RateLimiter(write_config(tmp_path))
    assert rl.in_quiet_hours(_ts(23, 30))
    assert rl.in_quiet_hours(_ts(2))
    assert rl.in_quiet_hours(_ts(7, 59))
    assert not rl.in_quiet_hours(_ts(22, 59))
    assert not rl.in_quiet_hours(_ts(8))


def test_per_minute_and_hourly_limits(tmp_path):
    rl = RateLimiter(write_config(tmp_path))
    now = _ts(12)
    assert rl.check("g", now) == (True, "")
    rl.record("g", now)
    assert rl.check("g", now + 30) == (False, "per_minute")
    assert rl.check("g", now + 61) == (True, "")
    for i in range(4):
        rl.record("g", now + 62 + i)
    assert rl.check("g", now + 100) == (False, "hourly")
    assert rl.check("other", now + 100) == (True, "")
    assert rl.check("g", _ts(23, 30)) == (False, "quiet")


def test_wait_seconds_in_range(tmp_path):
    rl = RateLimiter(write_config(tmp_path, limit={"min_interval_seconds": [20, 60]}),
                     randrange=lambda lo, hi: hi)
    assert rl.wait_seconds() == 60


def test_split_text_and_strip_code_fence():
    assert split_text("a" * 1200, 500) == ["a" * 500, "a" * 500, "a" * 200]
    assert split_text("   ") == []
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('{"a": 1}') == '{"a": 1}'
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_ratelimit.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.core'`。

- [ ] **Step 3: 实现 `utils/text.py`**

```python
# src/wechat_group_bot/utils/text.py
"""文本处理小工具。"""
from __future__ import annotations


def split_text(text: str, max_chars: int = 500) -> list[str]:
    """按固定长度分段。微信单条文本有长度上限，超长回复需要分段发送。"""
    text = text.strip()
    if not text:
        return []
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def strip_code_fence(text: str) -> str:
    """去掉模型输出外面包着的 ```json ... ``` 围栏。"""
    result = text.strip()
    if result.startswith("```"):
        lines = result.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        result = "\n".join(lines)
    return result.strip()
```

- [ ] **Step 4: 实现 `core/ratelimit.py`**

```python
# src/wechat_group_bot/core/ratelimit.py
"""发送频率限制与免打扰时段。

限流次数按「一条逻辑回复」计算、全局生效：调用方在一条回复的所有分段都发送完后
调用一次 record()，同一条回复的各段不重复计数。发送前的随机等待由调用方执行。
"""
from __future__ import annotations

import random
from collections import defaultdict, deque
from datetime import datetime
from typing import Callable

from wechat_group_bot.config import Config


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

    def check(self, group_id: str, now: float) -> tuple[bool, str]:
        """返回 (是否允许发送, 原因)。原因用于写日志和 qa_log.status。"""
        if self.in_quiet_hours(now):
            return False, "quiet"
        recent = self._recent(group_id, now)
        if len(recent) >= self._cfg.per_group_hourly:
            return False, "hourly"
        if sum(1 for t in recent if t > now - 60) >= self._cfg.per_group_per_minute:
            return False, "per_minute"
        return True, ""

    def record(self, group_id: str, now: float) -> None:
        self._recent(group_id, now).append(now)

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
```

- [ ] **Step 5: 运行测试确认通过**

Run: `uv run pytest tests/test_ratelimit.py -v`
Expected: 4 个测试全部 PASS。

- [ ] **Step 6: Commit**

```bash
git add src/wechat_group_bot/utils src/wechat_group_bot/core tests/test_ratelimit.py tests/helpers.py
git commit -m "feat: 文本工具与发送限流"
```

---

### Task 5: 触发判断、关键词匹配与消息路由

**Files:**
- Create: `src/wechat_group_bot/core/trigger.py`, `src/wechat_group_bot/core/keyword.py`, `src/wechat_group_bot/core/dispatcher.py`, `tests/conftest.py`
- Modify: `tests/test_db.py`（删除其中的 `db` fixture，改由 `conftest.py` 提供；不再使用的 `import pytest` 一并删除）
- Test: `tests/test_core.py`

- [ ] **Step 1: 把 `db` fixture 移到 `tests/conftest.py`**

```python
# tests/conftest.py
import pytest

from wechat_group_bot.storage.db import Database


@pytest.fixture
def db(tmp_path):
    database = Database(str(tmp_path / "bot.db"))
    yield database
    database.close()
```

- [ ] **Step 2: 写失败测试**

```python
# tests/test_core.py
from tests.helpers import msg, write_config
from wechat_group_bot.config import KeywordRule
from wechat_group_bot.core.dispatcher import route
from wechat_group_bot.core.keyword import in_cooldown, match_rule
from wechat_group_bot.core.trigger import extract_question, is_stale

RULES = [
    {"id": "r1", "match": {"type": "contains", "pattern": "加班"}, "groups": ["2@chatroom"],
     "reply": {"type": "text", "text": "A"}},
    {"id": "r2", "match": {"type": "regex", "pattern": "紧急|故障"}, "groups": ["all"],
     "reply": {"type": "text", "text": "B"}},
]


def test_extract_question_by_mention_and_prefix():
    assert extract_question(msg("@小助手 你是谁"), "小助手", ()) == "你是谁"
    assert extract_question(msg("问 今天几号"), "小助手", ("问 ",)) == "今天几号"
    assert extract_question(msg("@小助手"), "小助手", ()) is None
    assert extract_question(msg("@小助手\u2005你好"), "小助手", ()) == "你好"


def test_extract_question_ignores_self_and_system():
    assert extract_question(msg("@小助手 你好", is_self=True), "小助手", ()) is None
    assert extract_question(msg("@小助手 你好", is_system=True), "小助手", ()) is None
    assert extract_question(msg("随便聊聊"), "小助手", ()) is None


def test_is_stale():
    assert not is_stale(msg("x", msg_time=950), now=1000, max_age_minutes=10)
    assert is_stale(msg("x", msg_time=300), now=1000, max_age_minutes=10)


def test_match_rule_first_hit_and_group_scope(tmp_path):
    cfg = write_config(tmp_path, keywords=RULES)
    assert match_rule(msg("今晚加班吗"), cfg.keywords, "1@chatroom") is None
    assert match_rule(msg("服务器故障"), cfg.keywords, "1@chatroom").id == "r2"
    assert match_rule(msg("加班 服务器故障"), cfg.keywords, "1@chatroom").id == "r2"
    assert match_rule(msg("加班", group="2@chatroom"), cfg.keywords, "2@chatroom").id == "r1"
    assert match_rule(msg("服务器故障", is_self=True), cfg.keywords, "1@chatroom") is None


def test_route(tmp_path):
    cfg = write_config(tmp_path, keywords=RULES)
    assert route(msg("@小助手 你好"), cfg).kind == "qa"
    assert route(msg("@小助手 你好"), cfg).question == "你好"
    assert route(msg("服务器故障"), cfg).kind == "keyword"
    assert route(msg("服务器故障"), cfg).rule.id == "r2"
    assert route(msg("吃了吗"), cfg).kind == "sample"
    assert route(msg("吃了吗", is_self=True), cfg).kind == "ignore"


def test_in_cooldown_counts_replied_hits_per_group(db):
    rule = KeywordRule(id="r1", match_type="contains", pattern="x", groups=("all",),
                       reply_type="text", reply_text="A", cooldown_minutes=10)
    hit = db.add_keyword_hit("1@chatroom", "r1", sort_seq=5, now=100)
    assert not in_cooldown(db, "1@chatroom", rule, now=200)
    db.mark_keyword_replied(hit, now=120)
    assert in_cooldown(db, "1@chatroom", rule, now=700)
    assert not in_cooldown(db, "1@chatroom", rule, now=721)
    assert not in_cooldown(db, "2@chatroom", rule, now=200)
```

- [ ] **Step 3: 运行测试确认失败**

Run: `uv run pytest tests/test_core.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.core.dispatcher'`（测试文件第一个还不存在的导入）。

- [ ] **Step 4: 实现 `core/trigger.py`**

```python
# src/wechat_group_bot/core/trigger.py
"""@ 与前缀触发判断、提问时效。"""
from __future__ import annotations

from wechat_group_bot.models import NewMessage

# 微信在「@昵称」之后会跟一个特殊空格，这里连同常见分隔符一并去掉
_SEPARATORS = " \u2005\u00a0:：,，"


def extract_question(msg: NewMessage, nickname: str, prefixes: tuple[str, ...]) -> str | None:
    """返回去掉触发词后的问题；没有触发或问题为空时返回 None。"""
    if msg.is_self or msg.is_system:
        return None
    text = msg.text.strip()
    question = None
    token = f"@{nickname}"
    if token in text:
        question = text.replace(token, "", 1)
    else:
        for prefix in prefixes:
            if text.startswith(prefix):
                question = text[len(prefix):]
                break
    if question is None:
        return None
    question = question.strip(_SEPARATORS).strip()
    return question or None


def is_stale(msg: NewMessage, now: float, max_age_minutes: int) -> bool:
    """提问是否太旧：停机期间积累的旧问题不再补答。"""
    return now - msg.msg_time > max_age_minutes * 60
```

- [ ] **Step 5: 实现 `core/keyword.py`**

```python
# src/wechat_group_bot/core/keyword.py
"""关键词规则匹配与冷却。"""
from __future__ import annotations

from wechat_group_bot.config import KeywordRule
from wechat_group_bot.models import NewMessage
from wechat_group_bot.storage.db import Database


def match_rule(msg: NewMessage, rules: tuple[KeywordRule, ...], group_id: str) -> KeywordRule | None:
    """返回第一条命中的规则；一条消息只回复一次。"""
    if msg.is_self or msg.is_system:
        return None
    for rule in rules:
        if rule.applies_to(group_id) and rule.matches(msg.text):
            return rule
    return None


def in_cooldown(db: Database, group_id: str, rule: KeywordRule, now: float) -> bool:
    """冷却按「规则 + 群」计算，只统计实际回复过的命中。"""
    last = db.last_keyword_reply_time(group_id, rule.id)
    return last is not None and now - last < rule.cooldown_minutes * 60
```

- [ ] **Step 6: 实现 `core/dispatcher.py`**

```python
# src/wechat_group_bot/core/dispatcher.py
"""单条消息的路由判断。纯函数，便于测试。"""
from __future__ import annotations

from dataclasses import dataclass

from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.keyword import match_rule
from wechat_group_bot.core.trigger import extract_question
from wechat_group_bot.models import NewMessage


@dataclass(frozen=True)
class Route:
    kind: str  # ignore | qa | keyword | sample
    question: str = ""
    rule: KeywordRule | None = None


def route(msg: NewMessage, cfg: Config) -> Route:
    if msg.is_self or msg.is_system:
        return Route("ignore")
    question = extract_question(msg, cfg.nickname_for(msg.group_id), cfg.prefixes)
    if question is not None:
        return Route("qa", question=question)
    rule = match_rule(msg, cfg.keywords, msg.group_id)
    if rule is not None:
        return Route("keyword", rule=rule)
    return Route("sample")
```

- [ ] **Step 7: 运行测试确认通过**

Run: `uv run pytest tests/test_core.py tests/test_db.py -v`
Expected: 全部 PASS（`test_core.py` 6 个，`test_db.py` 5 个）。

- [ ] **Step 8: Commit**

```bash
git add src/wechat_group_bot/core tests/test_core.py tests/conftest.py tests/test_db.py
git commit -m "feat: 触发判断、关键词匹配与消息路由"
```

---

### Task 6: 接入层接口、假接入层与风格档案

**Files:**
- Create: `src/wechat_group_bot/adapter/__init__.py`（空文件）, `src/wechat_group_bot/adapter/base.py`, `src/wechat_group_bot/adapter/fake.py`, `src/wechat_group_bot/agent/__init__.py`（空文件）, `src/wechat_group_bot/agent/persona.py`
- Test: `tests/test_persona.py`, `tests/test_fake_adapter.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_persona.py
import json

import pytest

from tests.helpers import msg
from wechat_group_bot.agent.persona import StyleProfile, build_context_messages, render_system_prompt


def test_profile_json_roundtrip_and_validation():
    profile = StyleProfile(tone="轻松", expressions=("哈哈",), example_dialogs=(("你好", "嗨~"),))
    assert StyleProfile.from_json(profile.to_json()) == profile
    with pytest.raises(ValueError, match="未知字段"):
        StyleProfile.from_json('{"name": "改名"}')
    with pytest.raises(ValueError, match="超过"):
        StyleProfile.from_json(json.dumps({"tone": "长" * 501}))
    with pytest.raises(ValueError):
        StyleProfile.from_json(json.dumps({"example_dialogs": [{"q": "a", "a": "b"}] * 6}))
    with pytest.raises(ValueError):
        StyleProfile.from_json("[]")


def test_render_empty_and_full_profile():
    assert "默认风格" in StyleProfile().render()
    profile = StyleProfile(tone="轻松", expressions=("哈哈",), emoji_habit="偶尔用 😄",
                           answer_length="两三句话", avoid=("废话",), example_dialogs=(("你好", "嗨~"),))
    text = profile.render()
    for part in ("轻松", "哈哈", "偶尔用 😄", "两三句话", "废话", "嗨~"):
        assert part in text
    assert "严格遵守以上人设" in render_system_prompt("你是小助手", profile)


def test_context_roles_and_anonymization():
    context = build_context_messages(
        [msg("大家好"), msg("我是机器人", is_self=True), msg("[图片]", is_system=True),
         msg("我是乙", sender="wxid_b", name="乙")],
        anonymize=False,
    )
    assert context == [
        {"role": "user", "content": "甲: 大家好"},
        {"role": "assistant", "content": "我是机器人"},
        {"role": "user", "content": "乙: 我是乙"},
    ]
    anonymized = build_context_messages(
        [msg("大家好"), msg("我", sender="wxid_b", name="乙"), msg("又是我")], anonymize=True
    )
    assert [c["content"] for c in anonymized] == ["成员1: 大家好", "成员2: 我", "成员1: 又是我"]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_persona.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.agent'`。

- [ ] **Step 3: 实现 `adapter/base.py` 与 `adapter/fake.py`**

```python
# src/wechat_group_bot/adapter/base.py
"""微信接入层接口。

核心逻辑只依赖这个协议：单元测试用假实现，真实环境用 wechatauto-replica 的封装；
以后迁移运行环境时也只需要提供一个新的实现。
"""
from __future__ import annotations

from typing import Protocol

from wechat_group_bot.models import GroupInfo, NewMessage, SendResult


class WeChatAdapter(Protocol):
    def list_groups(self) -> list[GroupInfo]: ...

    def messages_after(self, group_id: str, after_sort_seq: int, limit: int) -> list[NewMessage]:
        """返回 sort_seq 大于 after_sort_seq 的消息，按 sort_seq 升序，最多 limit 条。"""
        ...

    def recent_messages(self, group_id: str, limit: int) -> list[NewMessage]:
        """返回最近 limit 条消息，按 sort_seq 升序（旧在前），用于组装问答上下文。"""
        ...

    def send_text(self, group_id: str, text: str) -> SendResult: ...
```

```python
# src/wechat_group_bot/adapter/fake.py
"""测试用假接入层：消息按脚本提供，发送内容记录到 sent 列表。"""
from __future__ import annotations

from wechat_group_bot.models import GroupInfo, NewMessage, SendResult


class FakeAdapter:
    def __init__(self):
        self._messages: dict[str, list[NewMessage]] = {}
        self.sent: list[tuple[str, str]] = []
        self.send_should_fail = False

    def add(self, *messages: NewMessage) -> None:
        for m in messages:
            self._messages.setdefault(m.group_id, []).append(m)
        for group in self._messages:
            self._messages[group].sort(key=lambda m: m.sort_seq)

    def list_groups(self) -> list[GroupInfo]:
        return [GroupInfo(group_id, f"群{group_id}") for group_id in self._messages]

    def messages_after(self, group_id, after_sort_seq, limit):
        return [m for m in self._messages.get(group_id, []) if m.sort_seq > after_sort_seq][:limit]

    def recent_messages(self, group_id, limit):
        history = self._messages.get(group_id, [])
        return [] if limit <= 0 else history[-limit:]

    def send_text(self, group_id, text):
        self.sent.append((group_id, text))
        if self.send_should_fail:
            return SendResult(False, "模拟发送失败")
        return SendResult(True)
```

- [ ] **Step 4: 实现 `agent/persona.py`**

```python
# src/wechat_group_bot/agent/persona.py
"""风格档案与提示词组装。

固定人设来自配置，程序不会修改；风格档案可被风格进化模块改写。
档案结构固定，解析时严格校验，防止模型输出改动人设本身。
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from wechat_group_bot.models import NewMessage

MAX_FIELD_CHARS = 500
MAX_EXAMPLES = 5
PROFILE_KEYS = ("tone", "expressions", "emoji_habit", "answer_length", "avoid", "example_dialogs")


@dataclass(frozen=True)
class StyleProfile:
    tone: str = ""
    expressions: tuple[str, ...] = ()
    emoji_habit: str = ""
    answer_length: str = ""
    avoid: tuple[str, ...] = ()
    example_dialogs: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_json(cls, text: str) -> "StyleProfile":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("风格档案必须是 JSON 对象")
        unknown = sorted(set(data) - set(PROFILE_KEYS))
        if unknown:
            raise ValueError(f"风格档案含未知字段：{unknown}")

        def text_field(key: str) -> str:
            value = data.get(key, "")
            if not isinstance(value, str):
                raise ValueError(f"{key} 必须是字符串")
            if len(value) > MAX_FIELD_CHARS:
                raise ValueError(f"{key} 超过 {MAX_FIELD_CHARS} 字")
            return value

        def list_field(key: str) -> tuple[str, ...]:
            value = data.get(key, [])
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"{key} 必须是字符串数组")
            if any(len(v) > MAX_FIELD_CHARS for v in value):
                raise ValueError(f"{key} 含超过 {MAX_FIELD_CHARS} 字的项")
            return tuple(value)

        raw_examples = data.get("example_dialogs", [])
        if not isinstance(raw_examples, list) or len(raw_examples) > MAX_EXAMPLES:
            raise ValueError(f"example_dialogs 必须是不超过 {MAX_EXAMPLES} 条的数组")
        examples: list[tuple[str, str]] = []
        for item in raw_examples:
            if (not isinstance(item, dict) or not isinstance(item.get("q"), str)
                    or not isinstance(item.get("a"), str)):
                raise ValueError("example_dialogs 的每一项必须是含 q、a 字符串字段的对象")
            if len(item["q"]) > MAX_FIELD_CHARS or len(item["a"]) > MAX_FIELD_CHARS:
                raise ValueError("example_dialogs 含超过长度上限的项")
            examples.append((item["q"], item["a"]))

        return cls(
            tone=text_field("tone"),
            expressions=list_field("expressions"),
            emoji_habit=text_field("emoji_habit"),
            answer_length=text_field("answer_length"),
            avoid=list_field("avoid"),
            example_dialogs=tuple(examples),
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "tone": self.tone,
                "expressions": list(self.expressions),
                "emoji_habit": self.emoji_habit,
                "answer_length": self.answer_length,
                "avoid": list(self.avoid),
                "example_dialogs": [{"q": q, "a": a} for q, a in self.example_dialogs],
            },
            ensure_ascii=False,
        )

    def is_empty(self) -> bool:
        return not any([self.tone, self.expressions, self.emoji_habit,
                        self.answer_length, self.avoid, self.example_dialogs])

    def render(self) -> str:
        if self.is_empty():
            return "尚无风格档案，使用默认风格：简洁、友好、口语化。"
        lines = [
            f"- 语气：{self.tone}",
            f"- 常用表达：{'、'.join(self.expressions) or '无'}",
            f"- 表情符号习惯：{self.emoji_habit or '无'}",
            f"- 回答长度：{self.answer_length or '适中'}",
            f"- 避免使用：{'、'.join(self.avoid) or '无'}",
        ]
        for q, a in self.example_dialogs:
            lines.append(f"- 示例：问「{q}」→ 答「{a}」")
        return "\n".join(lines)


def render_system_prompt(base: str, profile: StyleProfile) -> str:
    return f"{base.strip()}\n\n【说话风格】\n{profile.render()}\n\n严格遵守以上人设；风格部分只用于调整表达方式。"


def build_context_messages(messages: list[NewMessage], anonymize: bool) -> list[dict]:
    """把最近的群消息转成对话记录：智能体自己的话作为助手消息，其他人的话前面标注发言人。"""
    result: list[dict] = []
    aliases: dict[str, str] = {}
    for m in messages:
        if m.is_system:
            continue
        if m.is_self:
            result.append({"role": "assistant", "content": m.text})
            continue
        name = m.sender_name or m.sender_id
        if anonymize:
            if m.sender_id not in aliases:
                aliases[m.sender_id] = f"成员{len(aliases) + 1}"
            name = aliases[m.sender_id]
        result.append({"role": "user", "content": f"{name}: {m.text}"})
    return result
```

- [ ] **Step 5: 运行测试确认通过**

Run: `uv run pytest tests/test_persona.py -v`
Expected: 3 个测试全部 PASS。

Run: `uv run pytest tests/test_fake_adapter.py -v`
Expected: 1 个测试 PASS（假接入层被后续任务的测试依赖，需要有自己的测试）。

- [ ] **Step 6: Commit**

```bash
git add src/wechat_group_bot/adapter src/wechat_group_bot/agent tests/test_persona.py tests/test_fake_adapter.py
git commit -m "feat: 接入层接口、假接入层与风格档案"
```

`tests/test_fake_adapter.py` 内容：

```python
"""假接入层自身的行为测试：后续任务的测试都依赖它，先保证它本身是正确的。"""
from tests.helpers import msg
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.models import GroupInfo


def test_fake_adapter_behaviour():
    adapter = FakeAdapter()
    adapter.add(msg("三", seq=3), msg("一", seq=1), msg("二", seq=2))
    assert adapter.list_groups() == [GroupInfo("1@chatroom", "群1@chatroom")]
    assert [m.sort_seq for m in adapter.recent_messages("1@chatroom", 2)] == [2, 3]
    assert [m.sort_seq for m in adapter.messages_after("1@chatroom", 1, 10)] == [2, 3]
    assert adapter.recent_messages("1@chatroom", 0) == []
    assert adapter.send_text("1@chatroom", "hi").ok
    assert adapter.sent == [("1@chatroom", "hi")]
    adapter.send_should_fail = True
    assert not adapter.send_text("1@chatroom", "again").ok
```

---

### Task 7: 模型客户端与问答流程

**Files:**
- Create: `src/wechat_group_bot/agent/llm_client.py`, `src/wechat_group_bot/agent/qa.py`
- Modify: `tests/helpers.py`（增加 `FakeLLM`）
- Test: `tests/test_qa.py`

- [ ] **Step 1: 在 `tests/helpers.py` 末尾增加假模型**

```python
class FakeLLM:
    """按顺序返回预设回复；error 不为空时抛出该异常。"""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict]]] = []
        self.error: Exception | None = None

    def chat(self, system_prompt, messages):
        self.calls.append((system_prompt, messages))
        if self.error is not None:
            raise self.error
        return self.replies.pop(0)
```

- [ ] **Step 2: 写失败测试**

```python
# tests/test_qa.py
from datetime import datetime
from types import SimpleNamespace

import pytest

from tests.helpers import TEST_NOW, FakeLLM, msg, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.qa import (ANSWERED, LLM_FAILED, SEND_FAILED, SKIPPED_QUIET,
                                       SKIPPED_RATE_LIMIT, SKIPPED_STALE, AnswerService)
from wechat_group_bot.config import KeywordRule
from wechat_group_bot.core.ratelimit import RateLimiter


def _local_ts(hour, minute=0, second=0):
    return datetime(2026, 12, 21, hour, minute, second).timestamp()


@pytest.fixture
def env(tmp_path, db):
    cfg = write_config(tmp_path)
    clock = [TEST_NOW]
    adapter = FakeAdapter()
    llm = FakeLLM("这是回答")
    limiter = RateLimiter(cfg, randrange=lambda lo, hi: 0)
    service = AnswerService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=lambda s: None)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, service=service, db=db)


def test_answer_is_sent_and_logged(env):
    question = msg("@小助手 你好", seq=2)
    context = [msg("大家好", seq=1)]
    assert env.service.answer(question, "你好", context, now=TEST_NOW) == ANSWERED
    assert env.adapter.sent == [("1@chatroom", "@甲 这是回答")]
    system_prompt, messages = env.llm.calls[0]
    assert "你是小助手" in system_prompt and "默认风格" in system_prompt
    assert messages == [{"role": "user", "content": "甲: 大家好"}, {"role": "user", "content": "你好"}]
    assert env.db.count_answered_qa_since(0) == 1


def test_stale_question_is_not_answered(env):
    stale = msg("@小助手 你好", msg_time=TEST_NOW - 900)
    assert env.service.answer(stale, "你好", [], now=TEST_NOW) == SKIPPED_STALE
    assert env.adapter.sent == [] and env.llm.calls == []


def test_rate_limit_and_quiet_hours_skip(env):
    env.clock[0] = _local_ts(23, 30)
    question = msg("@小助手 你好", msg_time=int(env.clock[0]) - 10)
    assert env.service.answer(question, "你好", [], now=env.clock[0]) == SKIPPED_QUIET
    env.clock[0] = TEST_NOW
    env.service.answer(msg("@小助手 一"), "一", [], now=TEST_NOW)
    assert env.service.answer(msg("@小助手 二", seq=3), "二", [], now=TEST_NOW + 1) == SKIPPED_RATE_LIMIT
    assert len(env.adapter.sent) == 1


def test_llm_failure_and_send_failure_are_recorded(env):
    env.llm.error = RuntimeError("网关不可用")
    assert env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW) == LLM_FAILED
    env.llm.error = None
    env.adapter.send_should_fail = True
    assert env.service.answer(msg("@小助手 再问", seq=3), "再问", [], now=TEST_NOW) == SEND_FAILED
    assert env.db.count_answered_qa_since(0) == 0


def test_long_reply_is_split_into_segments(env):
    env.llm.replies = ["答" * 1200]
    env.service.answer(msg("@小助手 你好"), "你好", [], now=TEST_NOW)
    # 回答先按 max_reply_chars 截断到 800 字，加上「@甲 」后共 803 字，分成 500 + 303 两段
    assert [len(text) for _, text in env.adapter.sent] == [500, 303]
    assert env.adapter.sent[0][1].startswith("@甲 ")


def test_quiet_hours_rechecked_right_before_send(tmp_path, db):
    # 模型调用和随机等待都可能耗时：发送前要再检查一次免打扰时段
    cfg = write_config(tmp_path, limit={"min_interval_seconds": [60, 60]})
    clock = [_local_ts(22, 59, 30)]
    adapter, llm = FakeAdapter(), FakeLLM("这是回答")

    def advance(seconds):  # 模拟发送前的随机等待把时间推进了 60 秒
        clock[0] += seconds

    service = AnswerService(db, adapter, llm, cfg, RateLimiter(cfg),
                            clock=lambda: clock[0], sleep=advance)
    question = msg("@小助手 你好", msg_time=int(clock[0]) - 10)
    assert service.answer(question, "你好", [], now=clock[0]) == SKIPPED_QUIET
    assert adapter.sent == []


def test_keyword_llm_reply_uses_persona(env):
    rule = KeywordRule(id="r1", match_type="contains", pattern="故障", groups=("all",),
                       reply_type="llm", reply_instruction="安抚大家并说明正在处理")
    env.llm.replies = ["别着急，正在处理。"]
    reply = env.service.generate_keyword_reply(msg("服务器故障"), rule, now=TEST_NOW)
    assert reply == "别着急，正在处理。"
    system_prompt, messages = env.llm.calls[0]
    assert "你是小助手" in system_prompt and "安抚大家" in messages[0]["content"]
```

- [ ] **Step 3: 运行测试确认失败**

Run: `uv run pytest tests/test_qa.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.agent.qa'`（测试文件第一个还不存在的导入）。

- [ ] **Step 4: 实现 `agent/llm_client.py`**

```python
# src/wechat_group_bot/agent/llm_client.py
"""OpenAI 兼容接口客户端（本机 magpie 网关）。"""
from __future__ import annotations


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout_seconds: int, api_key: str = ""):
        from openai import OpenAI  # 延迟导入：单元测试不依赖真实客户端

        self._model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=timeout_seconds)

    def chat(self, system_prompt: str, messages: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": system_prompt}, *messages],
            temperature=0.7,
        )
        return (response.choices[0].message.content or "").strip()

    def check(self) -> tuple[bool, str]:
        """环境检查用：网关是否可达。任何失败都转成文字原因，便于直接展示。"""
        try:
            self._client.models.list()
            return True, "ok"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
```

- [ ] **Step 5: 实现 `agent/qa.py`**

```python
# src/wechat_group_bot/agent/qa.py
"""问答流程、关键词回复生成，以及统一的发送流程。"""
from __future__ import annotations

import logging
import time
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import StyleProfile, build_context_messages, render_system_prompt
from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.core.trigger import is_stale
from wechat_group_bot.models import NewMessage
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.text import split_text

log = logging.getLogger("wechat_group_bot.qa")

ANSWERED = "answered"
SKIPPED_RATE_LIMIT = "skipped_rate_limit"
SKIPPED_QUIET = "skipped_quiet"
SKIPPED_STALE = "skipped_stale"
LLM_FAILED = "llm_failed"
SEND_FAILED = "send_failed"

SEGMENT_CHARS = 500


class AnswerService:
    """把一条需要回复的消息变成发出去的文本，并记录结果。"""

    def __init__(self, db: Database, adapter: WeChatAdapter, llm: LLMClient, cfg: Config,
                 limiter: RateLimiter, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        self._db = db
        self._adapter = adapter
        self._llm = llm
        self._cfg = cfg
        self._limiter = limiter
        self._clock = clock
        self._sleep = sleep

    # ---- 问答 ----
    def answer(self, msg: NewMessage, question: str, context: list[NewMessage], now: float) -> str:
        """处理一条提问，返回写入 qa_log 的状态。"""
        if is_stale(msg, now, self._cfg.max_question_age_minutes):
            return self._record(msg, question, "", 0, SKIPPED_STALE)
        allowed, reason = self._limiter.check(msg.group_id, now)
        if not allowed:
            status = SKIPPED_QUIET if reason == "quiet" else SKIPPED_RATE_LIMIT
            return self._record(msg, question, "", 0, status)

        version = self._db.active_style_version()
        system_prompt = render_system_prompt(self._cfg.system_prompt_base, self._active_profile(version))
        messages = build_context_messages(context, self._cfg.anonymize_context)
        messages.append({"role": "user", "content": question})
        try:
            reply = self._llm.chat(system_prompt, messages)
        except Exception as exc:
            log.error("[qa] llm_failed group_id=%s sort_seq=%s error=%s", msg.group_id, msg.sort_seq, exc)
            return self._record(msg, question, "", version, LLM_FAILED)
        if not reply:
            log.error("[qa] llm_empty_reply group_id=%s sort_seq=%s", msg.group_id, msg.sort_seq)
            return self._record(msg, question, "", version, LLM_FAILED)

        reply = reply[: self._cfg.max_reply_chars]
        text = f"@{msg.sender_name} {reply}" if self._cfg.mention_asker and msg.sender_name else reply
        send_status = self._send(msg.group_id, text)
        if send_status != "sent":
            status = SKIPPED_QUIET if send_status == "quiet" else SEND_FAILED
            return self._record(msg, question, reply, version, status)
        return self._record(msg, question, reply, version, ANSWERED)

    # ---- 关键词（llm 类型规则）----
    def generate_keyword_reply(self, msg: NewMessage, rule: KeywordRule, now: float) -> str | None:
        """按规则要求生成一条回复；失败时返回 None，调用方不标记为已回复。"""
        version = self._db.active_style_version()
        prompt = (f"群里出现了一条消息：{msg.text}\n"
                  f"要求：{rule.reply_instruction}\n"
                  "只输出要发送到群里的回复内容。")
        try:
            reply = self._llm.chat(
                render_system_prompt(self._cfg.system_prompt_base, self._active_profile(version)),
                [{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            log.error("[qa] keyword_llm_failed group_id=%s rule_id=%s error=%s", msg.group_id, rule.id, exc)
            return None
        return reply[: self._cfg.max_reply_chars] or None

    def send_reply(self, group_id: str, text: str) -> bool:
        return self._send(group_id, text) == "sent"

    def check_rate_limit(self, group_id: str, now: float) -> tuple[bool, str]:
        """供关键词流程复用的限流检查（免打扰 + 每分钟/每小时上限）。"""
        return self._limiter.check(group_id, now)

    # ---- 内部 ----
    def _send(self, group_id: str, text: str) -> str:
        """发送一条逻辑回复：等待随机间隔、复查免打扰、分段连续发送、计入限流。

        返回 sent / quiet / send_failed。各分段不单独计数，整条回复只记一次。
        """
        self._sleep(self._limiter.wait_seconds())
        now = self._clock()
        if self._limiter.in_quiet_hours(now):
            log.info("[qa] skipped_quiet_before_send group_id=%s", group_id)
            return "quiet"
        for segment in split_text(text, SEGMENT_CHARS):
            result = self._adapter.send_text(group_id, segment)
            if not result.ok:
                log.error("[qa] send_failed group_id=%s error=%s", group_id, result.error)
                return "send_failed"
        self._limiter.record(group_id, now)
        return "sent"

    def _record(self, msg: NewMessage, question: str, answer: str, version: int, status: str) -> str:
        self._db.add_qa(msg.group_id, msg.sender_name, question, answer, version, status, self._clock())
        log.info("[qa] group_id=%s sort_seq=%s status=%s style_version=%s",
                 msg.group_id, msg.sort_seq, status, version)
        return status

    def _active_profile(self, version: int) -> StyleProfile:
        saved = self._db.get_style(version)
        if saved is None:
            return StyleProfile()
        try:
            return StyleProfile.from_json(saved[0])
        except ValueError as exc:
            # 档案内容被破坏时退回默认风格并记录，不让整条问答流程因此失败
            log.error("[qa] style_profile_invalid style_version=%s error=%s", version, exc)
            return StyleProfile()
```

- [ ] **Step 6: 运行测试确认通过**

Run: `uv run pytest tests/test_qa.py -v`
Expected: 7 个测试全部 PASS。

- [ ] **Step 7: Commit**

```bash
git add src/wechat_group_bot/agent tests/test_qa.py tests/helpers.py
git commit -m "feat: 模型客户端与问答流程"
```

---

### Task 8: 风格进化

**Files:**
- Create: `src/wechat_group_bot/agent/evolve.py`
- Test: `tests/test_evolve.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_evolve.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_evolve.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.agent.evolve'`。

- [ ] **Step 3: 实现 `agent/evolve.py`**

```python
# src/wechat_group_bot/agent/evolve.py
"""风格进化：定期复盘群聊样本与问答记录，改写风格档案。

只改风格档案，不触碰配置里的固定人设；每次进化都保存为新版本并记录改动原因，
旧版本按 keep_versions 保留，可随时回退。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.persona import StyleProfile
from wechat_group_bot.config import Config
from wechat_group_bot.storage.db import Database
from wechat_group_bot.utils.text import strip_code_fence

log = logging.getLogger("wechat_group_bot.evolve")

EVOLVE_SYSTEM_PROMPT = (
    "你是对话风格分析师。根据给定的群聊样本和智能体问答记录，总结这个群的说话风格，"
    "并为智能体输出一份新的说话风格档案。只输出一个 JSON 对象，不要输出其他文字。"
    '格式：{"rationale": "一句话说明改动原因", "profile": {"tone": "...", '
    '"expressions": ["..."], "emoji_habit": "...", "answer_length": "...", '
    '"avoid": ["..."], "example_dialogs": [{"q": "...", "a": "..."}]}}。'
    "各文本字段不超过 500 字，example_dialogs 不超过 5 条。"
)


class Evolver:
    """所有时间都由调用方显式传入（便于用假时钟测试），本类不自行读取系统时间。"""

    def __init__(self, db: Database, llm: LLMClient, cfg: Config):
        self._db = db
        self._llm = llm
        self._cfg = cfg

    def should_run(self, now: float) -> tuple[bool, str]:
        """三种触发：手动、累计新增问答达到阈值、到达每日时间（错过的在下次启动补跑）。"""
        last = float(self._db.get_setting("last_evolve_at", "0") or 0)
        if float(self._db.get_setting("evolve_force_at", "0") or 0) > last:
            return True, "manual"
        if self._db.count_answered_qa_since(last) >= self._cfg.evolve_min_new_qa:
            return True, "qa_count"
        if self._due_time_reached(now, last):
            return True, "daily"
        return False, ""

    def request_run(self, now: float) -> None:
        self._db.set_setting("evolve_force_at", now)

    def _mark_attempted(self, now: float) -> None:
        """失败也记为已尝试：否则主循环每一轮都会重新触发，造成对模型的连续无效调用。"""
        self._db.set_setting("last_evolve_at", now)

    def run(self, now: float) -> int | None:
        """执行一次进化，返回新版本号；跳过或失败时返回 None。"""
        last = float(self._db.get_setting("last_evolve_at", "0") or 0)
        if self._db.count_chat_samples_since(last) == 0 and self._db.count_answered_qa_since(last) == 0:
            log.info("[evolve] skipped_no_new_samples since=%s", last)
            self._mark_attempted(now)
            return None
        prompt = build_evolve_prompt(
            self._db.recent_chat_samples(self._cfg.evolve_chat_samples),
            self._db.recent_qa(self._cfg.evolve_qa_samples),
        )
        try:
            raw = self._llm.chat(EVOLVE_SYSTEM_PROMPT, [{"role": "user", "content": prompt}])
        except Exception as exc:
            log.error("[evolve] llm_failed error=%s", exc)
            self._mark_attempted(now)
            return None
        try:
            rationale, profile = parse_evolve_output(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            log.error("[evolve] invalid_output error=%s", exc)
            self._mark_attempted(now)
            return None
        version = self._db.save_style(profile.to_json(), rationale, now)
        self._db.set_style_version(version)
        self._db.prune_styles(self._cfg.evolve_keep_versions)
        self._mark_attempted(now)
        self._db.prune(self._cfg.chat_sample_retention_days, self._cfg.keyword_hit_retention_days, now)
        log.info("[evolve] style_version=%s rationale=%s", version, rationale)
        return version

    def _due_time_reached(self, now: float, last: float) -> bool:
        hour, minute = (int(part) for part in self._cfg.evolve_time.split(":"))
        target = datetime.fromtimestamp(now).replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target.timestamp() > now:
            return False  # 今天的时间点还没到
        return last < target.timestamp()


def build_evolve_prompt(chats: list[dict], qas: list[dict]) -> str:
    lines = ["【群聊样本】"]
    lines += [f"{chat['sender_alias']}: {chat['text']}" for chat in chats]
    lines += ["", "【智能体问答记录】"]
    lines += [f"问：{qa['question']}\n答：{qa['answer']}" for qa in qas]
    lines += ["", "请总结这个群的说话风格（语气、常用表达、表情符号习惯、合适的回答长度、应避免的说法），"
              "并给出不超过 5 组示例对话。"]
    return "\n".join(lines)


def parse_evolve_output(text: str) -> tuple[str, StyleProfile]:
    data = json.loads(strip_code_fence(text))
    if (not isinstance(data, dict) or not isinstance(data.get("rationale"), str)
            or not isinstance(data.get("profile"), dict)):
        raise ValueError("进化输出必须是包含 rationale 与 profile 的 JSON 对象")
    rationale = data["rationale"][:200]
    profile = StyleProfile.from_json(json.dumps(data["profile"], ensure_ascii=False))
    return rationale, profile
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_evolve.py -v`
Expected: 4 个测试全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add src/wechat_group_bot/agent/evolve.py tests/test_evolve.py
git commit -m "feat: 风格进化"
```

---

### Task 9: 主循环

**Files:**
- Create: `src/wechat_group_bot/runner.py`
- Test: `tests/test_runner.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_runner.py
from types import SimpleNamespace

from tests.helpers import TEST_NOW, FakeLLM, msg, write_config
from wechat_group_bot.adapter.fake import FakeAdapter
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.qa import AnswerService
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.runner import Runner

KEYWORD_RULES = [
    {"id": "r1", "match": {"type": "contains", "pattern": "故障"}, "groups": ["all"],
     "reply": {"type": "text", "text": "正在处理"}},
]


class RecordingEvolver(Evolver):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_calls: list[float] = []

    def should_run(self, now):
        # 主循环测试只验证手动触发的进化；每日补跑会消耗 FakeLLM 的预设回复，干扰问答断言
        forced = float(self._db.get_setting("evolve_force_at", "0") or 0)
        if forced > float(self._db.get_setting("last_evolve_at", "0") or 0):
            return True, "manual"
        return False, ""

    def run(self, now):
        self.run_calls.append(now)
        return super().run(now)


def make_env(tmp_path, db, keywords=KEYWORD_RULES, **overrides):
    cfg = write_config(tmp_path, keywords=keywords, **overrides)
    clock = [TEST_NOW]
    adapter = FakeAdapter()
    llm = FakeLLM("回答")
    limiter = RateLimiter(cfg, randrange=lambda lo, hi: 0)
    qa = AnswerService(db, adapter, llm, cfg, limiter, clock=lambda: clock[0], sleep=lambda s: None)
    evolver = RecordingEvolver(db, llm, cfg)
    runner = Runner(cfg, db, adapter, qa, evolver, clock=lambda: clock[0], sleep=lambda s: None)
    return SimpleNamespace(cfg=cfg, clock=clock, adapter=adapter, llm=llm, qa=qa,
                           evolver=evolver, runner=runner, db=db)


def test_first_run_skips_history_and_cursor_advances(tmp_path, db):
    env = make_env(tmp_path, db)
    env.adapter.add(msg("旧消息1", seq=1), msg("旧消息2", seq=2))
    env.runner.startup()
    assert db.get_cursor("1@chatroom") == 2
    assert env.runner.tick() == 0
    env.adapter.add(msg("@小助手 你好", seq=3))
    assert env.runner.tick() == 1
    assert db.get_cursor("1@chatroom") == 3
    assert len(env.adapter.sent) == 1
    assert env.runner.tick() == 0
    assert len(env.adapter.sent) == 1


def test_messages_beyond_batch_size_are_read_next_tick(tmp_path, db):
    env = make_env(tmp_path, db, poll={"batch_size": 2})
    env.runner.startup()
    env.adapter.add(msg("一", seq=1), msg("二", seq=2), msg("三", seq=3))
    assert env.runner.tick() == 2
    assert db.get_cursor("1@chatroom") == 2
    assert env.runner.tick() == 1
    assert db.get_cursor("1@chatroom") == 3
    assert db.count_chat_samples_since(0) == 3


def test_routes_sample_keyword_and_question(tmp_path, db):
    # 同一轮里先后回复两条，放宽每分钟上限以免第二条被限流；限流本身在 test_qa.py 里验证
    env = make_env(tmp_path, db, limit={"min_interval_seconds": [0, 0], "per_group_per_minute": 10})
    env.runner.startup()
    env.adapter.add(msg("吃了吗", seq=1), msg("服务器故障", seq=2), msg("@小助手 怎么回事", seq=3))
    assert env.runner.tick() == 3
    assert env.adapter.sent == [("1@chatroom", "正在处理"), ("1@chatroom", "@甲 回答")]
    assert db.count_chat_samples_since(0) == 1
    # 冷却期内同一规则再次命中，不重复回复
    env.adapter.add(msg("又故障了", seq=4))
    env.runner.tick()
    assert len(env.adapter.sent) == 2


def test_keyword_replies_obey_rate_limit(tmp_path, db):
    # 不同规则连续命中时，关键词回复同样受「每群每分钟 1 条」约束
    env = make_env(tmp_path, db, keywords=[
        {"id": "r1", "match": {"type": "contains", "pattern": "故障"}, "groups": ["all"],
         "reply": {"type": "text", "text": "A"}},
        {"id": "r2", "match": {"type": "contains", "pattern": "紧急"}, "groups": ["all"],
         "reply": {"type": "text", "text": "B"}},
    ])
    env.runner.startup()
    env.adapter.add(msg("故障", seq=1), msg("紧急", seq=2))
    assert env.runner.tick() == 2
    assert env.adapter.sent == [("1@chatroom", "A")]


def test_failed_send_is_not_replayed(tmp_path, db):
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.adapter.send_should_fail = True
    env.adapter.add(msg("@小助手 一", seq=1))
    env.runner.tick()
    assert db.get_cursor("1@chatroom") == 1
    assert db.count_answered_qa_since(0) == 0
    env.adapter.send_should_fail = False
    assert env.runner.tick() == 0
    assert len(env.adapter.sent) == 1


def test_evolution_runs_after_tick_when_requested(tmp_path, db):
    env = make_env(tmp_path, db)
    env.runner.startup()
    env.evolver.request_run(env.clock[0])
    env.runner.tick()
    assert env.evolver.run_calls == [env.clock[0]]


def test_failing_message_does_not_stall_the_loop(tmp_path, db):
    # 某条消息处理时抛异常：游标照常前进，下一轮不会再次处理它，也不影响后面的消息
    env = make_env(tmp_path, db)
    env.runner.startup()

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    env.qa.answer = boom
    env.adapter.add(msg("@小助手 一", seq=1), msg("普通消息", seq=2))
    assert env.runner.tick() == 2
    assert db.get_cursor("1@chatroom") == 2
    assert db.count_chat_samples_since(0) == 1
    assert env.runner.tick() == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_runner.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.runner'`。

- [ ] **Step 3: 实现 `runner.py`**

```python
# src/wechat_group_bot/runner.py
"""主循环：轮询白名单群的新消息，按路由分发，推进游标，并按计划触发风格进化。

每条消息最多处理一次：无论回答成功还是因限流、失败而放弃，游标都会前移。
"""
from __future__ import annotations

import logging
import time
import zlib
from typing import Callable

from wechat_group_bot.adapter.base import WeChatAdapter
from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.qa import AnswerService
from wechat_group_bot.config import Config, KeywordRule
from wechat_group_bot.core.dispatcher import route
from wechat_group_bot.core.keyword import in_cooldown
from wechat_group_bot.models import NewMessage
from wechat_group_bot.storage.db import Database

log = logging.getLogger("wechat_group_bot.runner")


class Runner:
    def __init__(self, cfg: Config, db: Database, adapter: WeChatAdapter, qa: AnswerService,
                 evolver: Evolver, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        self._cfg = cfg
        self._db = db
        self._adapter = adapter
        self._qa = qa
        self._evolver = evolver
        self._clock = clock
        self._sleep = sleep

    def startup(self) -> None:
        """首次启动时以每个群当前最新的消息为起点，不处理历史消息。"""
        now = self._clock()
        for group_id in self._cfg.groups:
            if self._db.get_cursor(group_id) is None:
                latest = self._adapter.recent_messages(group_id, 1)
                start = latest[-1].sort_seq if latest else 0
                self._db.set_cursor(group_id, start, now)
                log.info("[runner] first_run group_id=%s start_sort_seq=%s", group_id, start)

    def tick(self) -> int:
        """处理一轮新消息，返回本轮处理的消息条数。"""
        handled = 0
        for group_id in self._cfg.groups:
            cursor = self._db.get_cursor(group_id) or 0
            messages = self._adapter.messages_after(group_id, cursor, self._cfg.poll_batch_size)
            for message in messages:
                try:
                    self._handle(message, self._clock())
                except Exception:
                    # 单条消息处理出错不能卡住整个群：记录后照常推进游标（每条消息最多处理一次）
                    log.exception("[runner] handle_failed group_id=%s sort_seq=%s",
                                  group_id, message.sort_seq)
                self._db.set_cursor(group_id, message.sort_seq, self._clock())
                handled += 1
        self._maybe_evolve(self._clock())
        return handled

    def run_forever(self) -> None:
        self.startup()
        log.info("[runner] started groups=%s", list(self._cfg.groups))
        while True:
            try:
                self.tick()
            except Exception:
                # 单轮失败不能让常驻进程退出；记录完整堆栈后等待下一轮
                log.exception("[runner] tick_failed")
            self._sleep(self._cfg.poll_interval_seconds)

    def _handle(self, message: NewMessage, now: float) -> None:
        decision = route(message, self._cfg)
        if decision.kind == "qa":
            self._qa.answer(message, decision.question, self._context_for(message), now)
        elif decision.kind == "keyword":
            self._handle_keyword(message, decision.rule, now)
        elif decision.kind == "sample":
            self._db.add_chat_sample(message.group_id, self._alias(message.sender_id),
                                     message.text, message.msg_time, now)

    def _context_for(self, message: NewMessage) -> list[NewMessage]:
        """提问之前的最近若干条消息；多取一条是为了把提问本身排除掉。"""
        recent = self._adapter.recent_messages(message.group_id, self._cfg.context_messages + 1)
        earlier = [m for m in recent if m.sort_seq < message.sort_seq]
        return earlier[-self._cfg.context_messages:]

    def _handle_keyword(self, message: NewMessage, rule: KeywordRule, now: float) -> None:
        if in_cooldown(self._db, message.group_id, rule, now):
            log.info("[runner] keyword_in_cooldown group_id=%s rule_id=%s", message.group_id, rule.id)
            return
        allowed, reason = self._qa.check_rate_limit(message.group_id, now)
        if not allowed:
            # 关键词回复与问答共用每分钟/每小时上限；未回复的命中不计入冷却
            log.info("[runner] keyword_rate_limited group_id=%s rule_id=%s reason=%s",
                     message.group_id, rule.id, reason)
            return
        hit_id = self._db.add_keyword_hit(message.group_id, rule.id, message.sort_seq, now)
        if rule.reply_type == "text":
            text = rule.reply_text
        else:
            text = self._qa.generate_keyword_reply(message, rule, now)
            if text is None:
                return  # 生成失败：不标记为已回复，也不计入冷却
        if self._qa.send_reply(message.group_id, text):
            self._db.mark_keyword_replied(hit_id, self._clock())
            log.info("[runner] keyword_replied group_id=%s rule_id=%s", message.group_id, rule.id)

    def _maybe_evolve(self, now: float) -> None:
        should_run, reason = self._evolver.should_run(now)
        if should_run:
            log.info("[runner] evolve_triggered reason=%s", reason)
            self._evolver.run(now)

    @staticmethod
    def _alias(sender_id: str) -> str:
        """群聊样本里的发言人用稳定编号代替昵称。"""
        return f"成员{zlib.crc32(sender_id.encode('utf-8')) % 10000}"
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_runner.py -v`
Expected: 7 个测试全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add src/wechat_group_bot/runner.py tests/test_runner.py
git commit -m "feat: 主循环"
```

---

### Task 10: 真实接入层（wechatauto-replica）

**Files:**
- Create: `src/wechat_group_bot/adapter/wechatauto_replica.py`, `scripts/verify_adapter.py`
- Test: `tests/test_adapter.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_adapter.py
import logging
from types import SimpleNamespace

import pytest

from wechat_group_bot.adapter.wechatauto_replica import WechatautoReplicaAdapter
from wechat_group_bot.models import GroupInfo


class FakeRawDb:
    """模拟 wechatauto-replica 的 WeChatDB：只提供接入层用到的方法。"""

    def __init__(self):
        self.rows = [
            {"sort_seq": 300, "sender_username": "wxid_b", "type": "文本", "create_time": 1003,
             "content": "wxid_b:\n@小助手 你好"},
            {"sort_seq": 200, "sender_username": "", "type": "文本", "create_time": 1002,
             "content": "wxid_a:\n大家好"},
            {"sort_seq": 100, "sender_username": "wxid_me", "type": "文本", "create_time": 1001,
             "content": "wxid_me:\n我是机器人"},
            {"sort_seq": 50, "sender_username": "", "type": "系统", "create_time": 1000,
             "content": "xxx 加入了群聊"},
        ]

    def get_self_info(self):
        return {"username": "wxid_me", "nick_name": "我"}

    def get_groups(self):
        return [{"username": "1@chatroom", "name": "测试群", "owner": "x", "member_count": 3, "members": []}]

    def get_new_messages(self, user, since_seq=0, limit=200):
        # 与真实库一致：按 sort_seq 升序返回
        rows = sorted((r for r in self.rows if r["sort_seq"] > since_seq), key=lambda r: r["sort_seq"])
        return rows[:limit]

    def get_messages(self, user, limit=20, offset=0):
        return sorted(self.rows, key=lambda r: -r["sort_seq"])[offset:offset + limit]

    def get_nickname(self, username):
        return {"wxid_a": "甲", "wxid_b": "乙"}.get(username, "")


@pytest.fixture
def adapter():
    instance = WechatautoReplicaAdapter()
    instance._db = FakeRawDb()
    instance._self_id = "wxid_me"
    return instance


def test_list_groups(adapter):
    assert adapter.list_groups() == [GroupInfo("1@chatroom", "测试群")]


def test_messages_after_parses_group_content(adapter):
    messages = adapter.messages_after("1@chatroom", 100, 10)
    assert [m.sort_seq for m in messages] == [200, 300]
    assert (messages[0].sender_id, messages[0].sender_name, messages[0].text) == ("wxid_a", "甲", "大家好")
    assert (messages[1].sender_id, messages[1].sender_name, messages[1].text) == ("wxid_b", "乙", "@小助手 你好")


def test_recent_messages_marks_self_and_system(adapter):
    messages = adapter.recent_messages("1@chatroom", 10)
    assert [m.sort_seq for m in messages] == [50, 100, 200, 300]
    assert messages[1].is_self
    assert messages[0].is_system and not messages[0].is_self


def test_send_failure_is_reported(adapter):
    def raise_error(text, who):
        raise RuntimeError("窗口未找到")

    adapter._quick_send = raise_error
    result = adapter.send_text("1@chatroom", "hi")
    assert not result.ok and "窗口未找到" in result.error
    adapter._quick_send = lambda text, who: SimpleNamespace(is_success=False, message="发送校验失败")
    result = adapter.send_text("1@chatroom", "hi")
    assert not result.ok and "发送校验失败" in result.error


def test_send_targets_group_name(adapter):
    sent_to = []
    adapter._quick_send = lambda text, who: sent_to.append(who) or SimpleNamespace(is_success=True)
    assert adapter.send_text("1@chatroom", "hi").ok
    assert sent_to == ["测试群"]


def test_nickname_lookup_failure_degrades_with_warning(adapter, caplog):
    # 取不到昵称时消息照常解析（退回显示 wxid），并留下可检索的告警日志
    def raise_nickname(username):
        raise RuntimeError("昵称查询失败")

    adapter._db.get_nickname = raise_nickname
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.adapter"):
        message = adapter.recent_messages("1@chatroom", 1)[0]
    assert message.sender_id == "wxid_b" and message.sender_name == ""
    assert "nickname_lookup_failed" in caplog.text
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_adapter.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.adapter.wechatauto_replica'`。

- [ ] **Step 3: 实现 `adapter/wechatauto_replica.py`**

```python
# src/wechat_group_bot/adapter/wechatauto_replica.py
"""基于 wechatauto-replica 的真实接入层（仅适用于 Windows 版微信）。

读消息只走只读数据库接口，不调用会操作微信窗口的读取方法；发消息由库操作微信窗口完成。
库返回的群消息 content 形如「发送者wxid:\n正文」，这里把发送者与正文拆开。
"""
from __future__ import annotations

import logging
from typing import Callable

from wechat_group_bot.models import GroupInfo, NewMessage, SendResult

log = logging.getLogger("wechat_group_bot.adapter")

TEXT_TYPE = "文本"


def _load_quick_send() -> Callable[[str, str], object]:
    from wechatauto.guia import quick_send  # 延迟导入：单元测试不依赖真实库

    return quick_send


class WechatautoReplicaAdapter:
    def __init__(self, account: str | None = None):
        self._account = account
        self._db = None
        self._self_id = ""
        self._names: dict[str, str] = {}
        self._quick_send: Callable[[str, str], object] | None = None

    # ---- WeChatAdapter 接口 ----
    def list_groups(self) -> list[GroupInfo]:
        groups = self._ensure().get_groups()
        return [GroupInfo(str(g["username"]), str(g.get("name") or g["username"])) for g in groups]

    def messages_after(self, group_id: str, after_sort_seq: int, limit: int) -> list[NewMessage]:
        rows = self._ensure().get_new_messages(group_id, since_seq=after_sort_seq, limit=limit)
        # 不依赖库的返回顺序，统一按 sort_seq 升序
        return [self._to_message(group_id, row) for row in sorted(rows, key=lambda r: int(r["sort_seq"]))]

    def recent_messages(self, group_id: str, limit: int) -> list[NewMessage]:
        rows = self._ensure().get_messages(group_id, limit=limit)
        return [self._to_message(group_id, row) for row in reversed(rows)]

    def send_text(self, group_id: str, text: str) -> SendResult:
        quick_send = self._quick_send or _load_quick_send()
        # 库按会话名称打开聊天窗口，群 ID 未必能直接被识别：先解析成群名，解析不到时再用群 ID
        target = self._group_name(group_id)
        try:
            response = quick_send(text, target)
        except Exception as exc:
            log.error("[adapter] send_failed group_id=%s error=%s: %s", group_id, type(exc).__name__, exc)
            return SendResult(False, f"{type(exc).__name__}: {exc}")
        if isinstance(response, bool):
            ok = response
        else:
            ok = bool(getattr(response, "is_success", getattr(response, "success", True)))
        if not ok:
            log.error("[adapter] send_failed group_id=%s response=%s", group_id, response)
        # 库的返回值是 dict 子类：失败原因在 message 键里，没有时退回整个返回值
        detail = getattr(response, "message", None)
        if detail is None and isinstance(response, dict):
            detail = response.get("message")
        return SendResult(ok, "" if ok else str(detail or response))

    def _group_name(self, group_id: str) -> str:
        try:
            for group in self.list_groups():
                if group.group_id == group_id:
                    return group.name
        except Exception as exc:
            log.warning("[adapter] group_name_lookup_failed group_id=%s error=%s", group_id, exc)
        return group_id

    def check(self) -> tuple[bool, str]:
        """环境检查：能否连接微信数据库并识别当前账号。"""
        try:
            self._ensure()
            return True, f"账号 {self._self_id}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    # ---- 内部 ----
    def _ensure(self):
        if self._db is None:
            from wechatauto import WeChatDB

            self._db = WeChatDB(account=self._account) if self._account else WeChatDB()
            self._self_id = str(self._db.get_self_info().get("username") or "")
            log.info("[adapter] connected account=%s", self._self_id)
        return self._db

    def _to_message(self, group_id: str, row: dict) -> NewMessage:
        content = str(row.get("content") or "")
        sender = str(row.get("sender_username") or "")
        text = content
        # 群消息的正文前面带着「发送者wxid:\n」前缀；无论库是否单独给出 sender_username，都把前缀剥掉
        if sender and content.startswith(f"{sender}:\n"):
            text = content[len(sender) + 2:]
        elif not sender and ":\n" in content:
            head, body = content.split(":\n", 1)
            if head and " " not in head:
                sender, text = head, body
        return NewMessage(
            group_id=group_id,
            sort_seq=int(row["sort_seq"]),
            sender_id=sender,
            sender_name=self._name_of(sender) if sender else "",
            is_self=bool(sender) and sender == self._self_id,
            is_system=str(row.get("type") or "") != TEXT_TYPE,
            text=text,
            msg_time=int(row.get("create_time") or 0),
        )

    def _name_of(self, sender_id: str) -> str:
        if sender_id not in self._names:
            try:
                self._names[sender_id] = str(self._db.get_nickname(sender_id) or "")
            except Exception as exc:
                # 取不到昵称不影响处理：上下文里会退回显示 wxid，但降级必须留下日志
                log.warning("[adapter] nickname_lookup_failed sender_id=%s error=%s: %s",
                            sender_id, type(exc).__name__, exc)
                self._names[sender_id] = ""
        return self._names[sender_id]
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_adapter.py -v`
Expected: 6 个测试全部 PASS。

- [ ] **Step 5: 编写手工验证脚本 `scripts/verify_adapter.py`**

```python
# scripts/verify_adapter.py
"""手工验证接入层：需要微信已登录。运行：uv run python scripts/verify_adapter.py <测试群ID>"""
import sys

from wechat_group_bot.adapter.wechatauto_replica import WechatautoReplicaAdapter


def main(group_id: str) -> None:
    adapter = WechatautoReplicaAdapter()
    print("数据库检查：", adapter.check())
    print("前 5 个群：")
    for group in adapter.list_groups()[:5]:
        print(f"  {group.group_id}  {group.name}")
    print("最近 3 条消息：")
    for message in adapter.recent_messages(group_id, 3):
        print(f"  seq={message.sort_seq} sender={message.sender_id}({message.sender_name})"
              f" self={message.is_self} system={message.is_system} text={message.text!r}")
    print("发送测试消息：", adapter.send_text(group_id, "智能体接入测试，请忽略"))


if __name__ == "__main__":
    main(sys.argv[1])
```

- [ ] **Step 6: 手工验证（需要微信已登录，测试群 ID 由 `groups list` 获得）**

Run: `uv run python scripts/verify_adapter.py <测试群ID>`
Expected:
- 数据库检查输出账号信息；
- 最近消息按 `sort_seq` 升序、各不相同；
- 测试群里收到「智能体接入测试，请忽略」。

若发送时报「找不到会话」，说明库不接受群 ID 作为目标：把 `send_text` 中的 `group_id` 改为通过 `list_groups()` 查到的群名后再试，并在提交说明里注明。

- [ ] **Step 7: Commit**

```bash
git add src/wechat_group_bot/adapter/wechatauto_replica.py scripts/verify_adapter.py tests/test_adapter.py
git commit -m "feat: 基于 wechatauto-replica 的接入层"
```

---

### Task 11: 命令行入口

**Files:**
- Create: `src/wechat_group_bot/cli.py`, `src/wechat_group_bot/__main__.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_cli.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'wechat_group_bot.cli'`。

- [ ] **Step 3: 实现 `cli.py`**

```python
# src/wechat_group_bot/cli.py
"""命令行入口：run / check / groups list / style list|show|rollback|evolve。"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from wechat_group_bot.agent.evolve import Evolver
from wechat_group_bot.agent.llm_client import LLMClient
from wechat_group_bot.agent.qa import AnswerService
from wechat_group_bot.adapter.wechatauto_replica import WechatautoReplicaAdapter
from wechat_group_bot.config import ConfigError, load_config
from wechat_group_bot.core.ratelimit import RateLimiter
from wechat_group_bot.runner import Runner
from wechat_group_bot.storage.db import Database

log = logging.getLogger("wechat_group_bot.cli")


def setup_logging(log_path: str) -> None:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
    )


def _open_db(cfg) -> Database:
    return Database(cfg.storage_path)


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    setup_logging(cfg.log_path)
    adapter = WechatautoReplicaAdapter()
    ok, detail = adapter.check()
    if not ok:
        # 微信未登录或数据库不可读时直接提示，而不是在后台循环里反复报错
        print(f"无法连接微信数据库：{detail}。请确认微信已登录后再启动。", file=sys.stderr)
        log.error("[cli] adapter_check_failed error=%s", detail)
        return 1
    db = _open_db(cfg)
    llm = LLMClient(cfg.llm_base_url, cfg.llm_model, cfg.llm_timeout_seconds, cfg.llm_api_key)
    limiter = RateLimiter(cfg)
    qa = AnswerService(db, adapter, llm, cfg, limiter)
    evolver = Evolver(db, llm, cfg)
    try:
        Runner(cfg, db, adapter, qa, evolver).run_forever()
    except KeyboardInterrupt:
        log.info("[cli] stopped")
    finally:
        db.close()
    return 0


def cmd_check(args) -> int:
    cfg = load_config(args.config)
    adapter = WechatautoReplicaAdapter()
    llm = LLMClient(cfg.llm_base_url, cfg.llm_model, cfg.llm_timeout_seconds, cfg.llm_api_key)
    results = [("微信数据库", *adapter.check()), ("模型网关", *llm.check())]
    for name, ok, detail in results:
        print(f"[{'通过' if ok else '失败'}] {name}：{detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


def cmd_groups(args) -> int:
    cfg = load_config(args.config)
    adapter = WechatautoReplicaAdapter()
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
```

```python
# src/wechat_group_bot/__main__.py
import sys

from wechat_group_bot.cli import main

sys.exit(main())
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 2 个测试全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add src/wechat_group_bot/cli.py src/wechat_group_bot/__main__.py tests/test_cli.py
git commit -m "feat: 命令行入口"
```

---

### Task 12: 使用说明与整体验证

**Files:**
- Create: `README.md`
- Modify: `config.example.yaml`（如 Task 10 发现需要按群名发送，则在注释中说明）

- [ ] **Step 1: 编写 `README.md`**

```markdown
# 微信群智能体（wechat-group-bot）

用闲置微信账号在白名单群里提供两类能力：

- **被 @ 问答**：群成员 @ 它（或用配置的前缀）提问时，由大模型生成回答。
- **关键词监控**：群消息命中规则时，在群里回复。

智能体带固定人设，并会定期根据群聊和自己的问答记录自动调整说话风格；风格有历史版本，可随时回退。
设计文档见 `docs/superpowers/specs/`。

## 运行条件

- Windows 10/11，微信 4.1.12 及以上的 Windows 客户端，闲置账号已登录且窗口在桌面上可见。
- 本机有 OpenAI 兼容的模型网关（默认使用 magpie：`http://127.0.0.1:3425/v1`）。

## 快速开始

```bash
uv sync
copy config.example.yaml config.yaml
uv run python -m wechat_group_bot check --config config.yaml   # 检查微信数据库与模型网关
uv run python -m wechat_group_bot groups list --config config.yaml   # 查询群 ID，填入 groups
uv run python -m wechat_group_bot run --config config.yaml      # 启动，Ctrl+C 停止
```

日志同时输出到控制台和 `logs/bot.log`。

## 关键词规则示例

```yaml
keywords:
  - id: alert
    match: {type: regex, pattern: "紧急|故障"}
    groups: [all]                  # 或填写群 ID 列表
    reply: {type: text, text: "收到，正在处理。"}
    cooldown_minutes: 10
  - id: polite
    match: {type: contains, pattern: "谢谢"}
    groups: ["12345@chatroom"]
    reply: {type: llm, instruction: "简短回应感谢"}   # 由模型生成回复
```

## 风格版本管理

```bash
uv run python -m wechat_group_bot style list
uv run python -m wechat_group_bot style show --version 2
uv run python -m wechat_group_bot style rollback --to 1
uv run python -m wechat_group_bot style evolve --now
```

## 注意

- 自动发言有触发微信风控的可能；程序默认限制每个群每小时最多 5 条回复、23:00–08:00 不回复，可在 `config.yaml` 调整。
- 问答和风格进化会把群聊内容发送到模型服务。
- 发送消息依赖可见的微信窗口；锁屏或远程桌面最小化时发送会失败。
```

- [ ] **Step 2: 运行全部单元测试**

Run: `uv run pytest -v`
Expected: 全部 PASS（`test_config.py` 9 个、`test_db.py` 5 个、`test_ratelimit.py` 4 个、`test_core.py` 6 个、`test_persona.py` 3 个、`test_fake_adapter.py` 1 个、`test_qa.py` 7 个、`test_evolve.py` 4 个、`test_runner.py` 7 个、`test_adapter.py` 6 个、`test_cli.py` 2 个，共 54 个）。

- [ ] **Step 3: 端到端手工验证（需要一个只含闲置账号与主账号的测试群）**

1. 把测试群 ID 写入 `config.yaml` 的 `groups`，`bot.nickname` 填闲置账号在该群显示的名称。
2. 启动服务：`uv run python -m wechat_group_bot run --config config.yaml`。
3. 用主账号在测试群发送 `@<昵称> 你好`，确认群里收到回复。
4. 配置一条关键词规则后重启服务，发送含关键词的消息，确认收到回复；10 分钟内再次发送，确认不重复回复。
5. 执行 `uv run python -m wechat_group_bot style evolve --now`，等待下一轮轮询后执行 `style list`，确认出现新版本。
6. 执行 `style rollback --to 1`，再次提问，确认回复风格回到旧版本。
7. 按 Ctrl+C 停止服务，在群里发送一条提问，等待 15 分钟后重新启动服务，确认不会补答这条旧提问。

- [ ] **Step 4: Commit**

```bash
git add README.md config.example.yaml
git commit -m "docs: 使用说明与验证步骤"
```
