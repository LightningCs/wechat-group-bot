"""图片相关的工具：交给模型之前的处理（限制尺寸、统一编码为 JPEG）、哪些后缀算图片，以及表情包截图的清理。"""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

from PIL import Image

# 「哪些后缀算图片」只在这里定义一份：接入层用它判断文件能否作为图片消息发送（库的 send_image 只认这几种后缀，
# 其他文件粘贴进输入框也发不成图片消息），问答层用它判断下载的附件能否交给模型（这些格式都能由 encode_image
# 转成 JPEG）。两处各写一份的话，改了其中一处就会悄悄不一致
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"})

# 模型接口对单张图片的像素与体积都有上限，超出上限的图片可能被网关拒绝，占用上下文也多。
# 长边压到 1568 像素以内，并统一转成 JPEG：PNG（尤其是带透明通道的）编码后的体积往往是 JPEG 的好几倍
IMAGE_MAX_SIDE = 1568
IMAGE_JPEG_QUALITY = 85
# 磁盘上超过这个大小的图片不处理：解码它要占用大量内存，而模型同样看不了这么大的图
IMAGE_MAX_BYTES = 20 * 1024 * 1024
# 识别收到的表情包时存下的截图：文件名固定为 sticker_<毫秒时间戳>.png（接入层按它命名，清理时按它查找）。
# 截图只为一次提问准备，超过 1 天的不会再被用到
STICKER_SCREENSHOT_PREFIX = "sticker_"
STICKER_SCREENSHOT_SUFFIX = ".png"
STICKER_SCREENSHOT_MAX_AGE_SECONDS = 86400

log = logging.getLogger("wechat_group_bot.images")


def encode_image(path: str) -> bytes | None:
    """把图片文件转成 JPEG 字节，长边不超过 IMAGE_MAX_SIDE（小图不放大）。

    文件超过 IMAGE_MAX_BYTES 时不读取，返回 None，由调用方记录原因并放弃这个附件。
    带透明通道的图片（PNG 贴纸等）铺在白底上再编码：JPEG 没有透明通道，直接丢弃会让透明的部分变成黑色。
    读取或解码失败时抛出异常，由调用方记录原因并放弃这个附件。
    """
    if Path(path).stat().st_size > IMAGE_MAX_BYTES:
        return None
    with Image.open(path) as image:
        return encode_jpeg(image)


def encode_jpeg(image: Image.Image) -> bytes:
    """把一张已经打开的图片转成 JPEG 字节，长边不超过 IMAGE_MAX_SIDE（小图不放大），规则同 encode_image。

    交给模型的图片一律经过这里（提问附带的图片、表情包库里的表情、环境检查用的测试图），编码方式才一致。
    """
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        prepared = Image.new("RGB", rgba.size, (255, 255, 255))
        prepared.paste(rgba, mask=rgba.getchannel("A"))
    else:
        prepared = image.convert("RGB")
    prepared.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
    buffer = io.BytesIO()
    prepared.save(buffer, format="JPEG", quality=IMAGE_JPEG_QUALITY)
    return buffer.getvalue()


def jpeg_data_url(data: bytes) -> str:
    """把 encode_image / encode_jpeg 得到的 JPEG 字节变成模型接口接受的 data URL。"""
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def prune_sticker_screenshots(media_dir: str, now: float) -> int:
    """删除 media_dir 里存放超过 STICKER_SCREENSHOT_MAX_AGE_SECONDS 的表情包截图，返回删除的文件数。

    识别收到的表情包时，每次提问都会往 media_dir 存一张截图，没有人清理会越积越多。
    新旧按文件的修改时间判断；单个文件处理不了（被占用、没有权限）只记录日志，不影响其他文件。
    目录不存在时（从没截过图）什么都不做。
    """
    removed = 0
    for path in Path(media_dir).glob(f"{STICKER_SCREENSHOT_PREFIX}*{STICKER_SCREENSHOT_SUFFIX}"):
        try:
            if path.stat().st_mtime < now - STICKER_SCREENSHOT_MAX_AGE_SECONDS:
                path.unlink()
                removed += 1
        except OSError as exc:
            log.warning("[images] sticker_screenshot_not_removed path=%s error=%s: %s",
                        path, type(exc).__name__, exc)
    return removed
