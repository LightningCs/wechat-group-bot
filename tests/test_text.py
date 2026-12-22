"""文本处理小工具。"""
import pytest

from wechat_group_bot.utils.text import parse_sticker_requests, strip_leading_mentions


def test_strip_leading_mentions():
    # 去掉开头的「@某某」：微信在 @ 之后跟的是特殊空格（U+2005），模型也可能写成「@某某：」「@某某,」
    assert strip_leading_mentions("@甲 大家好") == "大家好"
    assert strip_leading_mentions("@甲\u2005你好") == "你好"
    assert strip_leading_mentions("@甲：好的") == "好的"
    assert strip_leading_mentions("@甲, 早") == "早"
    # 可以连续 @ 多个人
    assert strip_leading_mentions("@甲 @乙 你们好") == "你们好"
    assert strip_leading_mentions("@甲@乙 你们好") == "你们好"
    # 昵称里可以带数字、字母和下划线
    assert strip_leading_mentions("@小助手2 在吗") == "在吗"


def test_strip_leading_mentions_leaves_other_text_alone():
    # 没有提及的文本原样保留（只去掉首尾空白）；「@」后面是空白的不算提及
    assert strip_leading_mentions("大家好") == "大家好"
    assert strip_leading_mentions(" 大家好 ") == "大家好"
    assert strip_leading_mentions("@ 是 at 符号") == "@ 是 at 符号"
    # 不在开头的 @ 不处理
    assert strip_leading_mentions("请联系 @甲") == "请联系 @甲"


def test_parse_sticker_requests_removes_marker_lines_and_collects_ids():
    # 单独成行的 [表情: 编号] 是发送表情包的请求：从文字里去掉，编号按出现顺序返回（重复的只保留一个）。
    # 中文冒号、冒号与括号内外多余的空格都认可
    assert parse_sticker_requests("今天也要加油\n[表情: 3]\n[表情：12]\n[ 表情 : 3 ]") == ("今天也要加油", [3, 12])
    # 模型偶尔会写成全角括号，同样认可
    assert parse_sticker_requests("［表情：7］") == ("", [7])


def test_parse_sticker_requests_only_matches_whole_lines():
    # 夹在一行中间的不算表情请求（是正文的一部分），照原样保留
    text = "这句话里提到 [表情: 3] 只是举例\n第二行"
    assert parse_sticker_requests(text) == (text, [])
    assert parse_sticker_requests("没有表情请求的普通回复") == ("没有表情请求的普通回复", [])
    # 表情请求在中间时，前后两行都保留；首尾多出来的空行去掉
    assert parse_sticker_requests("[表情: 1]\n\n好的\n\n[表情: 2]\n") == ("好的", [1, 2])


@pytest.mark.parametrize("punctuation", ["。", "！", "!", "；", ";", "。 "])
def test_parse_sticker_requests_tolerate_trailing_sentence_punctuation(punctuation):
    # 模型常把表情请求当成一句话来写，句末带上标点：[表情: 3]。仍然算单独成行的表情请求，标点不留在文字里
    assert parse_sticker_requests(f"好的\n[表情: 3]{punctuation}") == ("好的", [3])
    assert parse_sticker_requests(f"[表情：3]{punctuation}") == ("", [3])
    # 标点后面还有别的字时不算表情请求（这一行有正文）
    assert parse_sticker_requests("[表情: 3]。好的") == ("[表情: 3]。好的", [])
