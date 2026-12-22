"""从附件文件中提取文本，供问答时把文件内容交给模型。"""
from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

from pypdf import PdfReader

TEXT_SUFFIXES = (".txt", ".md", ".csv", ".json")
# 能提取文字的全部文件类型。问答层据此区分「类型不支持」与「支持的类型但没有提取出内容」两种情况
SUPPORTED_SUFFIXES = TEXT_SUFFIXES + (".pdf", ".docx")
# docx 的正文在压缩包里的位置
DOCX_DOCUMENT_XML = "word/document.xml"
# 只读取 docx 正文 XML 的开头部分：附件来自群成员，压缩包里可能藏着解压后极大的文件，
# 而最终只取开头几千字，没有必要把整份 XML 读进内存
DOCX_XML_MAX_BYTES = 8 * 1024 * 1024
_PARAGRAPH_END = "</w:p>"
_XML_TAG = re.compile(r"<[^>]+>")


def extract_text(path: str, max_chars: int) -> str:
    """返回文件开头最多 max_chars 个字符；不支持的文件类型返回空串。

    只读取需要的部分，不把整个文件读进内存：微信里的文件可能有几百 MB，而最终只用开头几千字。
    读取或解析失败时抛出异常，由调用方记录原因并放弃这个附件。
    """
    if max_chars <= 0:
        return ""
    suffix = Path(path).suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = _text_file(path, max_chars)
    elif suffix == ".pdf":
        text = _pdf(path, max_chars)
    elif suffix == ".docx":
        text = _docx(path)
    else:
        return ""
    return text[:max_chars]


def _text_file(path: str, max_chars: int) -> str:
    """按 utf-8 读取文本文件的开头；解码失败时回退到 gbk（Windows 上常见的旧编码）。"""
    # utf-8-sig 兼容带 BOM 的文件，BOM 本身不会出现在结果里
    with open(path, encoding="utf-8-sig") as fh:
        try:
            return fh.read(max_chars)
        except UnicodeDecodeError:
            pass  # 不是 utf-8，下面按 gbk 再读一次
    with open(path, encoding="gbk") as fh:
        return fh.read(max_chars)


def _pdf(path: str, max_chars: int) -> str:
    """逐页提取文本，凑够 max_chars 个字符就停止，不解析整本文件。"""
    reader = PdfReader(path)
    parts: list[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
        if sum(map(len, parts)) >= max_chars:
            break
    return "\n".join(parts)


def _docx(path: str) -> str:
    """读取 docx 的正文 XML：段落之间换成换行，去掉全部标签，还原 XML 实体。

    正文 XML 统一以 w: 作为命名空间前缀，所以按字面替换段落结束标签即可。
    """
    with zipfile.ZipFile(path) as archive:
        with archive.open(DOCX_DOCUMENT_XML) as document:
            # 只读了开头部分，末尾可能截断在某个字符中间：丢弃这几个残缺字节，不影响前面的内容
            xml = document.read(DOCX_XML_MAX_BYTES).decode("utf-8", errors="ignore")
    return html.unescape(_XML_TAG.sub("", xml.replace(_PARAGRAPH_END, "\n")))
