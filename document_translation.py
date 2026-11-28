"""Translate the readable contents of uploaded Word and PDF documents in memory."""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections.abc import Callable
from functools import lru_cache
from io import BytesIO
from itertools import chain
from zipfile import BadZipFile, ZipFile

import pymupdf
from lxml import etree


MAX_BYTES = 20 * 1024 * 1024
MAX_CHARS = 500_000
MAX_PAGES = 200
MAX_EXPANDED = 100 * 1024 * 1024
Translate = Callable[[list[str]], list[str]]


def _translate(texts: list[str], callback: Translate) -> list[str]:
    if not texts:
        raise ValueError("文档中没有可翻译的文字。")
    if sum(map(len, texts)) > MAX_CHARS:
        raise ValueError("文档文字超过 50 万字符，请拆分后上传。")
    output = callback(texts)
    if len(output) != len(texts) or any(not isinstance(t, str) or not t.strip() for t in output):
        raise ValueError("部分段落未生成译文，无法导出完整文档。")
    return output


def _word_text_groups(root):
    """Combine adjacent runs for context, keeping hyperlinks, fields and breaks separate."""
    namespace = etree.QName(root).namespace
    if namespace not in ("http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                         "http://purl.oclc.org/ooxml/wordprocessingml/main"):
        raise ValueError("DOCX 中的 Word XML 部件无效。")
    w = "{" + namespace + "}"
    if next(root.iter(w + "altChunk"), None) is not None:
        raise ValueError("文档包含嵌入的外部正文。请使用 Word 打开并另存为普通 DOCX 后重试。")
    text_tag = w + "t"
    boundaries = {w + t for t in ("tab", "br", "cr", "sym", "drawing", "object", "fldChar",
                                    "fldSimple", "instrText", "hyperlink", "footnoteReference",
                                    "endnoteReference", "noBreakHyphen")}
    for para in root.iter(w + "p"):
        nodes = []
        for event, elem in etree.iterwalk(para, events=("start", "end")):
            if elem.tag in boundaries or (elem is not para and elem.tag == w + "p"):
                if nodes:
                    yield nodes
                    nodes = []
            if event != "start" or elem.tag != text_tag or not elem.text:
                continue
            # A drawing in a paragraph can contain another paragraph (text box).
            if next(elem.iterancestors(w + "p"), None) is para:
                nodes.append(elem)
        if nodes:
            yield nodes


_STORY_PART = re.compile(
    r"word/(?:document|header[^/]*|footer[^/]*|footnotes|endnotes|comments)\.xml$"
)
_GRAPHIC_PART = re.compile(r"word/(?:charts|diagrams)/[^/]+\.xml$")


def _graphic_text_groups(root):
    # Text boxes, WordArt, chart titles and SmartArt share DrawingML text paragraphs.
    for namespace in ("http://schemas.openxmlformats.org/drawingml/2006/main",
                      "http://purl.oclc.org/ooxml/drawingml/main"):
        a = "{" + namespace + "}"
        for paragraph in root.iter(a + "p"):
            nodes = []
            for elem in paragraph.iter():
                if elem.tag == a + "br" and nodes:
                    yield nodes
                    nodes = []
                if elem.tag == a + "t" and elem.text:
                    nodes.append(elem)
            if nodes:
                yield nodes
    # These string caches supply category / series labels in Office charts.
    for namespace in ("http://schemas.openxmlformats.org/drawingml/2006/chart",
                      "http://purl.oclc.org/ooxml/drawingml/chart"):
        c = "{" + namespace + "}"
        for value in root.iter(c + "v"):
            if value.text and any(node.tag in (c + "strCache", c + "strLit", c + "tx")
                                  for node in value.iterancestors()):
                yield [value]


def _docx(data: bytes, callback: Translate) -> bytes:
    try:
        archive = ZipFile(BytesIO(data))
    except BadZipFile as exc:
        raise ValueError("无效的 DOCX 文件，请使用 Word 重新另存为 .docx。") from exc
    with archive:
        parts = archive.infolist()
        names = archive.namelist()
        if (len(parts) > 4096 or sum(p.file_size for p in parts) > MAX_EXPANDED
                or len(set(names)) != len(names)):
            raise ValueError("DOCX 解压体积、文件数量或结构超出支持范围。")
        if "word/document.xml" not in names or "[Content_Types].xml" not in names:
            raise ValueError("文件不是支持的 Word DOCX 文档。")
        if any(p.flag_bits & 1 for p in parts):
            raise ValueError("请先解除 DOCX 文件的密码保护。")
        roots = {}
        records = []
        texts = []
        for name in names:
            story = _STORY_PART.fullmatch(name)
            if not story and not _GRAPHIC_PART.fullmatch(name):
                continue
            root = etree.fromstring(archive.read(name), parser=etree.XMLParser(
                resolve_entities=False, load_dtd=False, no_network=True))
            if root.getroottree().docinfo.doctype:
                raise ValueError("不支持含有 DTD 的 Word 文档。")
            roots[name] = root
            word_groups = _word_text_groups(root) if story else ()
            for nodes in chain(word_groups, _graphic_text_groups(root)):
                text = "".join(node.text for node in nodes)
                if text.strip():
                    texts.append(text.strip())
                    records.append((nodes, text))
        for (nodes, source), result in zip(records, _translate(texts, callback), strict=True):
            # Preserve boundary spacing when a sentence has a hyperlink or field inside it.
            left = source[:len(source) - len(source.lstrip())]
            right = source[len(source.rstrip()):]
            nodes[0].text = left + result.strip() + right
            nodes[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            for node in nodes[1:]:
                node.text = ""
        target = BytesIO()
        with ZipFile(target, "w") as out:
            for part in parts:
                root = roots.get(part.filename)
                content = (archive.read(part) if root is None else
                           etree.tostring(root, encoding="UTF-8", xml_declaration=True))
                out.writestr(part, content)
        return target.getvalue()


def _old_word(data: bytes, callback: Translate) -> bytes:
    from docx import Document
    from legacy_doc import LegacyDocError, extract_text

    try:
        contents = extract_text(data).text
    except LegacyDocError as exc:
        raise ValueError("无法读取此 DOC。请用 Word 打开文件、移除密码并另存为 DOCX。") from exc
    paragraphs = [p.strip() for p in contents.splitlines() if p.strip()]
    doc = Document()
    for translated in _translate(paragraphs, callback):
        doc.add_paragraph(translated)
    target = BytesIO()
    doc.save(target)
    return target.getvalue()


def _ocr(page, clip=None):
    from pdf_ocr import read_image_text

    try:
        return read_image_text(page, clip=clip).strip()
    except Exception as exc:
        raise ValueError(f"PDF 第 {page.number + 1} 页文字识别失败：{exc}") from exc


def _image_blocks(page, native):
    """Read uncovered raster regions; compare OCR lines against overlapping native text."""
    seen = set()
    for info in page.get_image_info():
        box = pymupdf.Rect(info["bbox"])
        clip = (box * page.rotation_matrix) & page.rect
        key = tuple(round(x, 1) for x in clip)
        if clip.is_empty or key in seen:
            continue
        seen.add(key)
        matching = [b for b in native if (box & pymupdf.Rect(b[:4])).get_area() > 0]
        covered = sum((box & pymupdf.Rect(b[:4])).get_area() for b in matching)
        if covered >= box.get_area() * 0.55:
            continue
        recognized = _ocr(page, clip)
        if not recognized and clip.get_area() >= 0.65 * page.rect.get_area() and not matching:
            raise ValueError(f"PDF 第 {page.number + 1} 页的大幅图像无法识别，请上传清晰扫描件。")
        # Image-backed PDFs may also contain an OCR layer. Avoid copying it twice.
        visible = "".join("".join(b[4].split()) for b in matching)
        lines = [t for t in recognized.splitlines() if t.strip() and "".join(t.split()) not in visible]
        if lines:
            yield (*box, "\n".join(lines))


def _reading_order(blocks, page_width):
    """Read common two-column prose column by column between full-width headings."""
    blocks = sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))
    middle = page_width / 2
    band = []
    for block in [*blocks, None]:
        if block is not None and (block[2] <= middle - 3 or block[0] >= middle + 3):
            band.append(block)
            continue
        left = [b for b in band if b[2] <= middle - 3]
        right = [b for b in band if b[0] >= middle + 3]
        if left and right:
            overlap = min(max(b[3] for b in side) for side in (left, right)) - max(left[0][1], right[0][1])
        else:
            overlap = 0
        if overlap >= 25 and any(b[4].strip().count("\n") >= 1 for b in band):
            yield from left
            yield from right
        else:
            yield from band
        band.clear()
        if block is not None:
            yield block


def _extract_pages(data):
    if b"%PDF-" not in data[:1024]:
        raise ValueError("文件内容不是有效的 PDF。")
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("请先解除 PDF 文件的密码保护。")
        if document.page_count > MAX_PAGES:
            raise ValueError(f"PDF 超过 {MAX_PAGES} 页，请拆分后上传。")
        pages = []
        unreadable = []
        characters = 0
        for page in document:
            blocks = page.get_text("blocks", flags=pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_IMAGES)
            native = [b for b in blocks if b[6] == 0 and b[4].strip()]
            # Missing Unicode mappings can look selectable while extracting only tofu/PUA.
            broken_mapping = any(ch == "\ufffd" or unicodedata.category(ch) == "Co"
                                 for b in native for ch in b[4])
            if native and not broken_mapping:
                combined = [*native, *_image_blocks(page, native)]
                ordered = _reading_order(combined, page.cropbox.width)
                paragraphs = [" ".join(b[4].split()) for b in ordered]
            elif page.get_bboxlog():
                text = _ocr(page)
                paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
                if not paragraphs:
                    unreadable.append(str(page.number + 1))
            else:
                paragraphs = []
            characters += sum(map(len, paragraphs))
            if characters > MAX_CHARS:
                raise ValueError("文档文字超过 50 万字符，请拆分后上传。")
            pages.append(paragraphs)
        if unreadable:
            raise ValueError(f"PDF 第 {', '.join(unreadable)} 页无法识别文字，请上传清晰扫描件。")
        return pages


def _wrapped_lines(text, measure, width):
    """Prefer Latin word boundaries, and wrap long tokens and CJK between characters."""
    for paragraph in text.splitlines():
        remaining = paragraph.strip()
        while remaining:
            advance = 0
            boundary = 0
            for index, char in enumerate(remaining):
                advance += measure(char)
                if advance > width:
                    cut = boundary or max(1, index)
                    break
                if char.isspace() or ord(char) >= 0x2E80:
                    boundary = index + 1
            else:
                cut = len(remaining)
            yield remaining[:cut].rstrip()
            remaining = remaining[cut:].lstrip()


def _pdf(data: bytes, callback: Translate) -> bytes:
    pages = _extract_pages(data)
    translated = iter(_translate([text for page in pages for text in page], callback))
    # The font is bundled with MuPDF, embeds both Chinese and Latin glyphs, and works offline.
    font = pymupdf.Font("cjk")
    size, margin, line_height = 11, 48, 17
    paper = pymupdf.paper_rect("a4")

    @lru_cache(maxsize=8192)
    def measure(char):
        return font.text_length(char, fontsize=size)

    with pymupdf.open() as output:
        for paragraphs in pages:
            page = output.new_page(width=paper.width, height=paper.height)
            writer = pymupdf.TextWriter(paper)
            y = margin + size
            for _ in paragraphs:
                for line in _wrapped_lines(next(translated), measure, paper.width - 2 * margin):
                    if y > paper.height - margin:
                        writer.write_text(page)
                        page = output.new_page(width=paper.width, height=paper.height)
                        writer = pymupdf.TextWriter(paper)
                        y = margin + size
                    if line:
                        writer.append((margin, y), line, font=font, fontsize=size)
                    y += line_height
                y += 5
            if not writer.text_rect.is_empty:
                writer.write_text(page)
        return output.tobytes(garbage=3, deflate=True)


def translate_document(data: bytes, extension: str, translate_blocks: Translate) -> tuple[bytes, str]:
    """Translate all collected blocks once and return the complete output and its suffix."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError("请上传非空且不超过 20 MiB 的文档。")
    if extension == ".pdf":
        try:
            return _pdf(data, translate_blocks), ".pdf"
        except (pymupdf.FileDataError, pymupdf.mupdf.FzErrorBase) as exc:
            raise ValueError("PDF 损坏，无法读取。") from exc
    if extension == ".docx":
        try:
            return _docx(data, translate_blocks), ".docx"
        except (BadZipFile, etree.XMLSyntaxError, zlib.error, NotImplementedError, EOFError) as exc:
            raise ValueError("DOCX 包含损坏的文件，无法读取。") from exc
    if extension == ".doc":
        return _old_word(data, translate_blocks), ".docx"
    raise ValueError("请选择 PDF、DOCX 或 Word 97–2003 DOC 文件。")
