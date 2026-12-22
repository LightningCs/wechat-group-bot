"""交给模型之前的图片处理：限制尺寸、统一编码为 JPEG、跳过过大的文件。"""
import io

from PIL import Image

from tests.helpers import png_bytes
from wechat_group_bot.utils import images as images_module
from wechat_group_bot.utils.images import encode_image


def _write(tmp_path, name, data) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def _decode(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_large_images_are_downscaled_to_the_longest_side_limit(tmp_path):
    path = _write(tmp_path, "big.png", png_bytes(3000, 600))
    image = _decode(encode_image(path))
    assert image.format == "JPEG"
    assert images_module.IMAGE_MAX_SIDE == 1568
    # 长边压到上限，宽高比不变（3000×600 → 约 1568×314）；小数像素按整数取整，允许相差 1 像素
    assert max(image.size) == 1568
    assert abs(image.height - 1568 * 600 / 3000) <= 1


def test_small_images_are_not_enlarged(tmp_path):
    # 小图保持原尺寸：放大只会增加体积，不会让模型看得更清楚
    image = _decode(encode_image(_write(tmp_path, "small.png", png_bytes(4, 3))))
    assert image.format == "JPEG" and image.size == (4, 3) and image.mode == "RGB"


def test_transparent_images_are_flattened_onto_white(tmp_path):
    # JPEG 没有透明通道：直接丢弃它，透明部分会露出黑色的底；铺在白底上才符合图片原本的样子
    source = Image.new("RGBA", (16, 16))
    for x in range(16):
        for y in range(16):
            source.putpixel((x, y), (255, 0, 0, 255) if x < 8 else (0, 0, 0, 0))  # 左半不透明红色，右半完全透明
    image = _decode(encode_image(_write(tmp_path, "sticker.png", _png_bytes(source))))
    assert image.mode == "RGB"
    red, transparent = image.getpixel((2, 8)), image.getpixel((13, 8))
    assert red[0] > 200 and red[1] < 60 and red[2] < 60
    assert min(transparent) > 240  # JPEG 有损压缩，白色允许有少量偏差


def test_images_over_the_size_limit_are_not_decoded(tmp_path, monkeypatch):
    # 超过大小上限的图片不解码（既占内存，解码后也还要被压小），返回 None 交给调用方记录并放弃。
    # 文件内容故意不是合法图片：返回 None 而不是抛出解码异常，说明根本没有打开它
    monkeypatch.setattr(images_module, "IMAGE_MAX_BYTES", 10)
    path = _write(tmp_path, "huge.png", b"\x89PNG" + b"\0" * 20)
    assert encode_image(path) is None
