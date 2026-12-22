"""附件文本提取：各支持类型的读取结果、长度上限与失败时的表现。"""
import zipfile

import pytest
from pypdf.errors import PdfReadError

from wechat_group_bot.utils.documents import extract_text


def _write_pdf(path, text):
    """手写一个只含一行文字的最小 PDF（标准字体 Helvetica），不依赖额外的 PDF 生成库。"""
    stream = f"BT /F1 12 Tf 20 50 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    start = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += (b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root 1 0 R >>\nstartxref\n"
            + str(start).encode() + b"\n%%EOF\n")
    path.write_bytes(out)


def _write_docx(path, paragraphs):
    """按 Word 的格式生成一个最小的 docx：正文在 word/document.xml 里，每个段落是一个 w:p 元素。"""
    body = "".join(
        f'<w:p><w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
        for text in paragraphs
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml",
                         '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                         f"<w:body>{body}</w:body></w:document>")


@pytest.mark.parametrize("name", ["notes.txt", "notes.md", "data.csv", "data.json", "NOTES.TXT"])
def test_text_files_are_read_as_utf8(tmp_path, name):
    # 扩展名不区分大小写
    path = tmp_path / name
    path.write_text("第一行\n第二行", encoding="utf-8")
    assert extract_text(str(path), 100) == "第一行\n第二行"


def test_utf8_text_with_bom(tmp_path):
    # Windows 记事本保存的「UTF-8 with BOM」：开头的 BOM 不应出现在提取结果里
    path = tmp_path / "notes.txt"
    path.write_bytes("\ufeff开头".encode("utf-8"))
    assert extract_text(str(path), 100) == "开头"


def test_gbk_text_falls_back_when_utf8_fails(tmp_path):
    # Windows 上常见的旧编码：按 utf-8 解不开时回退到 gbk
    path = tmp_path / "data.csv"
    path.write_bytes("姓名,年龄\n张三,20\n".encode("gbk"))
    assert extract_text(str(path), 100) == "姓名,年龄\n张三,20\n"


def test_text_is_cut_to_max_chars(tmp_path):
    path = tmp_path / "long.txt"
    path.write_text("字" * 1000, encoding="utf-8")
    assert extract_text(str(path), 10) == "字" * 10


def test_text_in_neither_encoding_fails(tmp_path):
    # 两种编码都解不开时抛出异常，由调用方记录原因并放弃这个附件
    path = tmp_path / "data.txt"
    path.write_bytes(b"\xff\xfe\xfd\xfc")
    with pytest.raises(UnicodeDecodeError):
        extract_text(str(path), 100)


def test_pdf_text(tmp_path):
    path = tmp_path / "manual.pdf"
    _write_pdf(path, "Hello Attachment")
    assert extract_text(str(path), 100).split() == ["Hello", "Attachment"]
    assert extract_text(str(path), 5) == "Hello"


def test_corrupt_pdf_fails(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nnot really a pdf")
    with pytest.raises(PdfReadError):
        extract_text(str(path), 100)


def test_docx_text_keeps_paragraph_breaks(tmp_path):
    # 段落之间换成换行，标签全部去掉，XML 实体还原成字符
    path = tmp_path / "说明.docx"
    _write_docx(path, ["第一段", "A &amp; B "])
    assert extract_text(str(path), 100).splitlines() == ["第一段", "A & B "]


def test_docx_text_is_cut_to_max_chars(tmp_path):
    path = tmp_path / "说明.docx"
    _write_docx(path, ["一二三四五六七八九十"])
    assert extract_text(str(path), 4) == "一二三四"


def test_corrupt_docx_fails(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"not a zip")
    with pytest.raises(zipfile.BadZipFile):
        extract_text(str(path), 100)


@pytest.mark.parametrize("name", ["table.xlsx", "报告.doc", "archive"])
def test_unsupported_types_return_empty_text(tmp_path, name):
    # 只支持 txt、md、csv、json、pdf、docx；其余类型与没有扩展名的文件不提取，返回空串
    path = tmp_path / name
    path.write_bytes(b"\x00\x01")
    assert extract_text(str(path), 100) == ""


def test_max_chars_zero_returns_empty_text(tmp_path):
    # attachment_max_chars 配成 0 表示不附带文件内容：不必真的去读文件
    path = tmp_path / "long.txt"
    path.write_text("字" * 1000, encoding="utf-8")
    assert extract_text(str(path), 0) == ""
