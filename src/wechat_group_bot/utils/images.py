"""交给模型之前的图片处理：限制尺寸、统一编码为 JPEG。"""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

# 模型接口对单张图片的像素与体积都有上限，超出上限的图片可能被网关拒绝，占用上下文也多。
# 长边压到 1568 像素以内，并统一转成 JPEG：PNG（尤其是带透明通道的）编码后的体积往往是 JPEG 的好几倍
IMAGE_MAX_SIDE = 1568
IMAGE_JPEG_QUALITY = 85
# 磁盘上超过这个大小的图片不处理：解码它要占用大量内存，而模型同样看不了这么大的图
IMAGE_MAX_BYTES = 20 * 1024 * 1024


def encode_image(path: str) -> bytes | None:
    """把图片文件转成 JPEG 字节，长边不超过 IMAGE_MAX_SIDE（小图不放大）。

    文件超过 IMAGE_MAX_BYTES 时不读取，返回 None，由调用方记录原因并放弃这个附件。
    带透明通道的图片（PNG 贴纸等）铺在白底上再编码：JPEG 没有透明通道，直接丢弃会让透明的部分变成黑色。
    读取或解码失败时抛出异常，由调用方记录原因并放弃这个附件。
    """
    if Path(path).stat().st_size > IMAGE_MAX_BYTES:
        return None
    with Image.open(path) as image:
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
