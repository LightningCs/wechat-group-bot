"""文本处理小工具。"""
from wechat_group_bot.utils.text import strip_leading_mentions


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
