"""表情包库：目录扫描、索引，以及交给模型挑选的清单。"""
import base64
import itertools
import io
import json
import logging
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from tests.helpers import TEST_NOW, FakeLLM, png_bytes, write_config
from wechat_group_bot.agent.stickers import StickerLibrary


def _gif_bytes(width: int = 6, height: int = 4) -> bytes:
    """生成一张两帧的动画 GIF：表情包库里 GIF 是主力格式，需要真实的 GIF 内容来验证索引与看图。"""
    frames = [Image.new("RGB", (width, height), (255, 0, 0)), Image.new("RGB", (width, height), (0, 255, 0))]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buffer.getvalue()


def _describe_reply(description="一只开心跳舞的猫", tags=("开心", "猫", "跳舞")):
    return json.dumps({"description": description, "tags": list(tags)}, ensure_ascii=False)


def _library(tmp_path, db, llm=None, clock=lambda: 0.0, **overrides) -> StickerLibrary:
    """表情包目录在临时目录下的 stickers/；模型默认对每张图返回同一段合法的 JSON 描述。

    扫描计时用的时钟默认固定不动（本类的所有时间都由调用方传入）：测试里扫描的「耗时」为 0，
    需要模拟耗时（时间预算）的测试再传入会前进的时钟。
    """
    cfg = write_config(tmp_path, stickers={"dir": str(tmp_path / "stickers"), **overrides})
    return StickerLibrary(db, llm or FakeLLM(), cfg, clock=clock)

def _put(tmp_path, name: str, data=None) -> None:
    directory = tmp_path / "stickers"
    directory.mkdir(exist_ok=True)
    (directory / name).write_bytes(data if data is not None else png_bytes(8, 6))


def _sent_image_size(call) -> tuple[int, int]:
    """取出一次看图请求里附带的图片，返回解码后的尺寸（请求里必须是 JPEG 的 data URL）。"""
    content = call[1][0]["content"]
    assert content[0] == {"type": "text", "text": "描述这张表情图。"}
    url = content[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    image.load()
    return (image.width, image.height)


def test_scan_describes_new_files_and_builds_the_catalog(tmp_path, db):
    # 新文件交给看图模型，得到一句描述和若干标签后进入索引；GIF 只取第一帧，并记为动图
    _put(tmp_path, "cat.png")
    _put(tmp_path, "dance.gif", _gif_bytes())
    llm = FakeLLM(_describe_reply("一只猫", ("猫", "可爱")), _describe_reply("跳舞的狗", ("狗", "跳舞")))
    library = _library(tmp_path, db, llm)
    assert library.scan(TEST_NOW) == 2
    assert len(llm.calls) == 2
    assert all("description" in call[0] and "tags" in call[0] for call in llm.calls)
    assert [_sent_image_size(call) for call in llm.calls] == [(8, 6), (6, 4)]
    # 清单按编号排序：文件名排序后依次登记，所以 cat.png 在前、dance.gif 在后
    assert library.catalog() == [{"id": 1, "description": "一只猫", "tags": ["猫", "可爱"]},
                                 {"id": 2, "description": "跳舞的狗", "tags": ["狗", "跳舞"]}]
    rows = db.list_stickers()
    assert [(r["file_name"], r["width"], r["height"], r["is_animated"]) for r in rows] == [
        ("cat.png", 8, 6, 0), ("dance.gif", 6, 4, 1)]
    assert [r["created_at"] for r in rows] == [TEST_NOW, TEST_NOW]
    assert library.path_of(1) == str(tmp_path / "stickers" / "cat.png")
    assert library.path_of(999) is None


def test_scan_respects_the_interval_unless_forced(tmp_path, db):
    # 间隔内的重复扫描不做事（不列目录、不调用模型）；间隔到了，或显式要求强制扫描时才扫描
    _put(tmp_path, "a.png")
    llm = FakeLLM(_describe_reply())
    library = _library(tmp_path, db, llm)
    assert library.scan(TEST_NOW) == 1
    _put(tmp_path, "b.png")
    assert library.scan(TEST_NOW + 9 * 60) == 0 and len(llm.calls) == 1
    llm.replies.append(_describe_reply("两只猫", ("猫",)))
    assert library.scan(TEST_NOW + 10 * 60) == 1 and len(llm.calls) == 2
    _put(tmp_path, "c.png")
    llm.replies.append(_describe_reply("三只猫", ("猫",)))
    assert library.scan(TEST_NOW + 10 * 60 + 1, force=True) == 1 and len(llm.calls) == 3
    # 已建立索引的文件不会再交给模型：强制扫描只处理新文件
    assert [r["file_name"] for r in db.list_stickers()] == ["a.png", "b.png", "c.png"]


def test_missing_directory_is_ignored(tmp_path, db):
    # 还没有放入任何表情时目录并不存在：这不是错误，也不需要调用模型
    llm = FakeLLM()
    library = _library(tmp_path, db, llm)
    assert library.scan(TEST_NOW) == 0
    assert llm.calls == [] and library.catalog() == []


def test_unreadable_image_is_skipped_with_a_log(tmp_path, db, caplog):
    # 损坏的图片无法交给模型：跳过它（不登记、不重试），其他文件照常建立索引
    _put(tmp_path, "broken.png", b"not an image at all")
    _put(tmp_path, "good.png")
    llm = FakeLLM(_describe_reply())
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.stickers"):
        assert _library(tmp_path, db, llm).scan(TEST_NOW) == 1
    assert "[stickers] unreadable_image file=broken.png" in caplog.text
    assert len(llm.calls) == 1
    assert [r["file_name"] for r in db.list_stickers()] == ["good.png"]


@pytest.mark.parametrize("bad_reply", [
    "看不懂这张图",                                   # 不是 JSON
    '{"description": "猫"}',                         # 缺少 tags
    '{"description": "", "tags": ["猫"]}',           # 描述为空
    '{"description": "猫", "tags": "猫"}',           # tags 不是数组
    '{"description": "猫", "tags": [1, 2]}',         # 标签不是字符串
    '["猫"]',                                        # 不是 JSON 对象
])
def test_invalid_model_output_keeps_the_file_pending_for_retry(tmp_path, db, caplog, bad_reply):
    # 模型返回的不是要求的 JSON 时，文件保持「待重试」：留下一条描述为空的记录（尺寸已登记），下次扫描再试
    _put(tmp_path, "a.png")
    llm = FakeLLM(bad_reply, _describe_reply())
    library = _library(tmp_path, db, llm)
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.stickers"):
        assert library.scan(TEST_NOW) == 0
    assert "[stickers] describe_failed file=a.png" in caplog.text
    # 描述为空的记录不在清单里（模型看不到它），但记录还在，等待重试
    assert [(r["file_name"], r["description"], r["tags"], r["width"], r["height"]) for r in db.list_stickers()] == [
        ("a.png", "", [], 8, 6)]
    assert library.catalog() == []
    # 下次扫描（间隔已到）重试：沿用原来的记录，编号不变；成功后进入清单
    assert library.scan(TEST_NOW + 600) == 1
    assert len(llm.calls) == 2
    assert library.catalog() == [{"id": 1, "description": "一只开心跳舞的猫", "tags": ["开心", "猫", "跳舞"]}]


@pytest.mark.parametrize("error", [RuntimeError("网关不可用"), None])
def test_model_failure_on_one_file_does_not_affect_the_others(tmp_path, db, caplog, error):
    # 看图模型调用出错（网关不可用）或返回不了可用的描述：只影响这一张图，其余图片照常建立索引
    _put(tmp_path, "a.png")
    _put(tmp_path, "b.png")
    asked = []

    class FlakyLLM(FakeLLM):
        def chat(self, system_prompt, messages):
            asked.append(messages)
            if len(asked) == 1:  # 第一张图（按文件名排序是 a.png）的看图请求失败
                raise error or ValueError("描述为空")
            return _describe_reply()

    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.stickers"):
        assert _library(tmp_path, db, FlakyLLM()).scan(TEST_NOW) == 1
    assert "[stickers] describe_failed file=a.png" in caplog.text
    assert [(r["file_name"], r["description"]) for r in db.list_stickers()] == [
        ("a.png", ""), ("b.png", "一只开心跳舞的猫")]
    assert db.sticker_file_names() == {"b.png"}


def test_index_errors_on_a_single_file_do_not_stop_the_scan(tmp_path, db, caplog):
    # 单个文件处理途中抛出的任何异常都不能让整次扫描中断：记录后继续处理下一个文件
    _put(tmp_path, "a.png")
    _put(tmp_path, "b.png")

    class ExplodingDb:
        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            return getattr(self._real, name)

        def add_sticker(self, *args, **kwargs):
            raise RuntimeError("数据库只读")

    library = _library(tmp_path, db, FakeLLM(_describe_reply(), _describe_reply()))
    library._db = ExplodingDb(db)
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.stickers"):
        assert library.scan(TEST_NOW) == 0
    assert "[stickers] index_failed file=a.png" in caplog.text and "数据库只读" in caplog.text
    assert "[stickers] index_failed file=b.png" in caplog.text


def test_files_removed_from_the_directory_are_pruned(tmp_path, db):
    # 文件被人从目录里删掉后，索引在下次扫描时一并清理：模型不会再看到发不出去的表情
    _put(tmp_path, "a.png")
    _put(tmp_path, "b.png")
    llm = FakeLLM(_describe_reply(), _describe_reply())
    library = _library(tmp_path, db, llm)
    assert library.scan(TEST_NOW) == 2
    (tmp_path / "stickers" / "a.png").unlink()
    assert library.scan(TEST_NOW + 600) == 0
    assert [r["file_name"] for r in db.list_stickers()] == ["b.png"]
    # 两次扫描之间文件被删（索引还没清理）时，path_of 找不到文件：发送方据此只发文字
    (tmp_path / "stickers" / "b.png").unlink()
    assert library.path_of(2) is None


@pytest.mark.parametrize("suffix", [".txt", ".pdf", ".bmp"])
def test_only_supported_image_files_are_indexed(tmp_path, db, suffix):
    # 表情包只认 GIF、PNG、JPG、WEBP；其他文件放在目录里也不会交给模型
    _put(tmp_path, f"notes{suffix}", b"whatever")
    assert _library(tmp_path, db, FakeLLM()).scan(TEST_NOW) == 0
    assert db.list_stickers() == []


def test_catalog_is_capped_and_empty_when_disabled(tmp_path, db):
    # 最多向模型提供 max_candidates 个表情（提示词的长度有限）；开关关闭时清单为空，行为与没有表情包库时一致
    for name in ("a.png", "b.png", "c.png"):
        _put(tmp_path, name)
    llm = FakeLLM(*[_describe_reply(f"表情{i}") for i in range(3)])
    library = _library(tmp_path, db, llm, max_candidates=2)
    assert library.scan(TEST_NOW) == 3  # 索引全部建立，只是清单只给出前 2 个
    assert [item["id"] for item in library.catalog()] == [1, 2]
    disabled = _library(tmp_path, db, FakeLLM(), enabled=False)
    assert disabled.catalog() == []
    # 关闭时也不扫描：不会为目录里的新文件调用模型
    _put(tmp_path, "d.png")
    assert disabled.scan(TEST_NOW + 600) == 0


def test_render_catalog_lists_id_description_and_tags(tmp_path, db):
    library = _library(tmp_path, db)
    text = library.render_catalog([
        {"id": 3, "description": "一只猫开心地跳舞", "tags": ["开心", "猫", "跳舞"]},
        {"id": 12, "description": "狗皱着眉", "tags": []},
    ])
    lines = text.splitlines()
    assert lines[-2:] == ["3：一只猫开心地跳舞（开心、猫、跳舞）", "12：狗皱着眉"]
    # 清单要告诉模型怎么用：单独一行写 [表情: 编号]，以及每条回复最多附带几张
    assert "[表情: 编号]" in text and "最多附带 1 张" in text
    assert library.render_catalog([]) == ""


def test_add_copies_supported_images_into_the_library(tmp_path, db):
    # add 把文件复制进库并立即建立索引；不支持的格式与库里已有的同名文件都跳过（覆盖会让已有的描述与图片对不上）
    source_dir = tmp_path / "downloads"
    source_dir.mkdir()
    for name, data in (("new.png", png_bytes()), ("already.png", png_bytes(color=(0, 0, 255))),
                       ("notes.txt", b"hello")):
        (source_dir / name).write_bytes(data)
    _put(tmp_path, "already.png")
    llm = FakeLLM(_describe_reply("表情一"), _describe_reply("表情二"))
    library = _library(tmp_path, db, llm)
    # 复制进来的只有 new.png；建立索引的是整个目录，所以库里原有的 already.png 也一并得到了描述
    copied, indexed = library.add(
        [str(source_dir / n) for n in ("new.png", "notes.txt", "already.png", "missing.png")], TEST_NOW)
    assert (copied, indexed) == (["new.png"], 2)
    assert (tmp_path / "stickers" / "new.png").exists()
    assert (tmp_path / "stickers" / "notes.txt").exists() is False
    # 库里原有的同名文件没有被覆盖
    assert (tmp_path / "stickers" / "already.png").read_bytes() == png_bytes(8, 6)
    assert [r["file_name"] for r in db.list_stickers()] == ["already.png", "new.png"]


def test_add_creates_the_library_directory(tmp_path, db):
    # 目录还不存在时 add 会先建目录：第一次添加表情不应该因为「目录不存在」而失败
    source = tmp_path / "downloads" / "smile.gif"
    source.parent.mkdir()
    source.write_bytes(_gif_bytes())
    library = _library(tmp_path, db, FakeLLM(_describe_reply()))
    assert library.add([str(source)], TEST_NOW) == (["smile.gif"], 1)
    assert [r["file_name"] for r in db.list_stickers()] == ["smile.gif"]


# ---- add 复制失败与损坏的图片 ----

def test_add_removes_the_partially_copied_file_when_copying_fails(tmp_path, db, caplog, monkeypatch):
    # 复制中途失败（磁盘已满、源文件读一半出错）会在库里留下一个不完整的文件：不清理的话，下一次扫描会把它
    # 当成一张损坏的图片，每次都记一条告警。复制失败时删掉写了一半的目标文件，这个文件也不算「已复制」
    source_dir = tmp_path / "downloads"
    source_dir.mkdir()
    (source_dir / "half.png").write_bytes(png_bytes())
    target = tmp_path / "stickers" / "half.png"

    def failing_copy(src, dst):
        Path(dst).write_bytes(png_bytes()[:10])  # 写了一半
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("wechat_group_bot.agent.stickers.shutil.copy2", failing_copy)
    with caplog.at_level(logging.ERROR, logger="wechat_group_bot.stickers"):
        assert _library(tmp_path, db, FakeLLM()).add([str(source_dir / "half.png")], TEST_NOW) == ([], 0)
    assert "[stickers] add_copy_failed file=half.png" in caplog.text and "No space left" in caplog.text
    assert not target.exists()
    assert db.list_stickers() == []


def test_add_rejects_a_copied_file_that_is_not_a_readable_image(tmp_path, db, caplog):
    # 后缀是图片、内容却读不出来的文件（下载不完整的 GIF 等）：复制进库之后先验证能解码，不能解码的删掉、不建立索引，
    # 并点名是哪个文件——否则用户以为已经添加成功，群里却永远发不出这张表情
    source_dir = tmp_path / "downloads"
    source_dir.mkdir()
    (source_dir / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\n truncated")
    with caplog.at_level(logging.WARNING, logger="wechat_group_bot.stickers"):
        assert _library(tmp_path, db, FakeLLM()).add([str(source_dir / "broken.png")], TEST_NOW) == ([], 0)
    assert "[stickers] add_unreadable_image file=broken.png" in caplog.text
    assert not (tmp_path / "stickers" / "broken.png").exists()
    assert db.list_stickers() == []
# ---- 扫描的时间预算与失败退避 ----

def test_scan_stops_at_the_time_budget_and_finishes_the_rest_next_time(tmp_path, db, caplog):
    # 单次扫描最多用 stickers.scan_budget_seconds 秒建立索引：看图模型逐张描述很慢，一次扫描不能拖住主循环；
    # 没处理完的文件留给下一次扫描（至少处理一个文件，否则预算再小也永远建立不了索引）
    for name in ("a.png", "b.png", "c.png"):
        _put(tmp_path, name)
    llm = FakeLLM(*[_describe_reply(f"表情{i}") for i in range(3)])
    # 假时钟每读一次前进 1 秒（预算也是 1 秒）：处理完第一个文件后再读时钟，预算已经用完
    library_clock = itertools.count(1.0, 1.0)
    library = _library(tmp_path, db, llm, clock=library_clock.__next__, scan_budget_seconds=1)
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.stickers"):
        assert library.scan(TEST_NOW) == 1
    assert len(llm.calls) == 1
    assert "[stickers] scan_budget_exhausted" in caplog.text and "remaining=2" in caplog.text
    # 之后的扫描接着处理剩下的文件
    assert library.scan(TEST_NOW, force=True) == 1
    assert library.scan(TEST_NOW, force=True) == 1
    assert [r["file_name"] for r in db.list_stickers()] == ["a.png", "b.png", "c.png"]
    assert library.scan(TEST_NOW, force=True) == 0  # 全部建立索引后不再有「预算用完」的日志


def test_the_scan_interval_is_counted_from_the_end_of_a_scan(tmp_path, db):
    # 「上次扫描时刻」在扫描结束时记录：一次扫描用了很久（超过扫描间隔）时，紧接着的轮询不会立刻重新扫描
    _put(tmp_path, "a.png")
    _put(tmp_path, "b.png")
    # 假时钟每读一次前进 100 秒：扫描第一个文件后预算（1 秒）就已用完，整次扫描「持续」了 200 秒
    library_clock = itertools.count(0.0, 100.0)
    library = _library(tmp_path, db, FakeLLM(_describe_reply(), _describe_reply()),
                       clock=library_clock.__next__, scan_budget_seconds=1, scan_interval_minutes=1)
    assert library.scan(TEST_NOW) == 1
    # 距扫描开始已过 150 秒（超过 60 秒的间隔），但扫描是在第 200 秒结束的：不重新扫描
    assert library.scan(TEST_NOW + 150) == 0
    # 距扫描结束满一个间隔后才扫描，并接着处理上次没轮到的文件
    assert library.scan(TEST_NOW + 260) == 1
    assert [r["file_name"] for r in db.list_stickers()] == ["a.png", "b.png"]


def test_a_file_whose_description_failed_is_retried_after_an_increasing_delay(tmp_path, db, caplog):
    # 描述失败的文件不在紧接着的扫描里立刻重试，而是按连续失败的次数指数退避：
    # 10 分钟 → 20 分钟 → 40 分钟 …，最长 6 小时。模型持续故障时，不至于每个扫描间隔都白白调用一次看图模型
    _put(tmp_path, "a.png")
    llm = FakeLLM("看不懂", "看不懂", "看不懂", _describe_reply())
    library = _library(tmp_path, db, llm)

    def retry_after(offset: float) -> str:
        """把「TEST_NOW 之后 offset 秒」格式化成日志里下次重试时间的写法。"""
        return datetime.fromtimestamp(TEST_NOW + offset).strftime("%Y-%m-%d %H:%M:%S")

    # 这里的扫描一律强制进行：只验证退避，不掺入扫描间隔的影响
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.stickers"):
        assert library.scan(TEST_NOW, force=True) == 0
        # 紧接着的扫描（退避期 10 分钟之内）不重试
        assert library.scan(TEST_NOW + 1, force=True) == 0
        assert library.scan(TEST_NOW + 600 - 1, force=True) == 0
    assert len(llm.calls) == 1
    assert f"[stickers] describe_deferred file=a.png failures=1 retry_after={retry_after(600)}" in caplog.text
    # 满 10 分钟后重试；再次失败后间隔加倍为 20 分钟
    assert library.scan(TEST_NOW + 600, force=True) == 0
    assert library.scan(TEST_NOW + 1800 - 1, force=True) == 0
    assert len(llm.calls) == 2
    assert library.scan(TEST_NOW + 1800, force=True) == 0
    # 第三次失败后间隔 40 分钟；到时间后重试成功，文件进入清单
    assert library.scan(TEST_NOW + 4200 - 1, force=True) == 0
    assert len(llm.calls) == 3
    assert library.scan(TEST_NOW + 4200, force=True) == 1
    assert len(llm.calls) == 4
    # 每次失败都留下带下次重试时间的日志
    assert f"[stickers] describe_deferred file=a.png failures=2 retry_after={retry_after(1800)}" in caplog.text
    assert f"[stickers] describe_deferred file=a.png failures=3 retry_after={retry_after(4200)}" in caplog.text
    assert library.catalog() == [{"id": 1, "description": "一只开心跳舞的猫", "tags": ["开心", "猫", "跳舞"]}]


def test_the_retry_delay_is_capped_at_six_hours(tmp_path, db, caplog):
    # 退避间隔最长 6 小时：连续失败的次数再多，文件也不会被无限期搁置
    _put(tmp_path, "a.png")
    llm = FakeLLM(*["看不懂"] * 8)
    library = _library(tmp_path, db, llm)
    now = TEST_NOW
    scan_times = []
    with caplog.at_level(logging.INFO, logger="wechat_group_bot.stickers"):
        for _ in range(8):
            scan_times.append(now)
            assert library.scan(now, force=True) == 0
            now += 6 * 3600 + 1  # 每隔 6 小时多一点扫描一次
    assert len(llm.calls) == 8
    # 第 7 次失败后的间隔本应是 10 分钟 × 2^6 = 640 分钟，封顶为 6 小时
    # （没有封顶的话，6 小时后的第 8 次扫描还没到重试时间，就不会有第 8 次调用）
    expected = datetime.fromtimestamp(scan_times[6] + 6 * 3600).strftime("%Y-%m-%d %H:%M:%S")
    assert f"[stickers] describe_deferred file=a.png failures=7 retry_after={expected}" in caplog.text
