"""Локальное извлечение текста. Все координаты начинаются с единицы."""

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as CompressionError

from docx import Document as open_docx
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .models import Document, TextBlock

MAX_BYTES = 20 * 1024 * 1024


class DocumentError(Exception):
    """Ошибка загрузки, которую можно показать пользователю."""


class NoTextLayerError(DocumentError):
    """В PDF нет доступного для извлечения текста."""


def _read_txt(data: bytes) -> list[TextBlock]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        if data.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")):
            raise DocumentError("Ошибка кодировки TXT. Сохраните файл в UTF-8.") from exc
        try:
            text = data.decode("cp1251")
        except UnicodeDecodeError as fallback:
            raise DocumentError("Ошибка кодировки TXT. Используйте UTF-8 или Windows-1251.") from fallback
    if any(ord(c) < 32 and c not in "\r\n\t" for c in text):
        raise DocumentError("В TXT обнаружены двоичные данные. Проверьте кодировку.")
    return [
        TextBlock(line, line=number)
        for number, line in enumerate(text.splitlines(), 1)
        if line.strip()
    ]


def _read_docx(data: bytes) -> list[TextBlock]:
    document = open_docx(BytesIO(data))
    blocks = []
    paragraph = table = 0
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            paragraph += 1
            if item.text.strip():
                blocks.append(TextBlock(item.text, paragraph=paragraph))
        else:
            table += 1
            for number, row in enumerate(item.rows, 1):
                text = "\t".join(cell.text for cell in row.cells)
                if text.strip():
                    blocks.append(TextBlock(text, table=table, row=number))
    return blocks


def _read_pdf(data: bytes) -> list[TextBlock]:
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise DocumentError("PDF зашифрован. Используйте копию без пароля.")
    blocks = []
    for number, page in enumerate(reader.pages, 1):
        text = page.extract_text().strip()
        if text:
            blocks.append(TextBlock(text, page=number))
    if not blocks and len(reader.pages):
        raise NoTextLayerError("В PDF не найден текстовый слой. Для сканов нужен OCR.")
    return blocks


_READERS = {"pdf": _read_pdf, "docx": _read_docx, "txt": _read_txt}


def load_document(path: str | Path) -> Document:
    """Прочитать один файл в память с ограничением входного размера."""
    source = Path(path)
    fmt = source.suffix.lower().lstrip(".")
    if fmt not in _READERS:
        raise DocumentError("Неподдерживаемый формат. Выберите PDF, DOCX или TXT.")
    try:
        with source.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
    except FileNotFoundError as exc:
        raise DocumentError("Файл не найден. Проверьте путь.") from exc
    except OSError as exc:
        raise DocumentError("Не удалось открыть файл. Проверьте путь и права доступа.") from exc
    if len(data) > MAX_BYTES:
        raise DocumentError("Размер файла превышает 20 МиБ.")
    if not data:
        raise DocumentError("Файл пуст.")
    try:
        blocks = _READERS[fmt](data)
    except (PyPdfError, BadZipFile, CompressionError, SyntaxError, ValueError,
            LookupError, TypeError, AttributeError, EOFError, OSError) as exc:
        raise DocumentError(f"Файл {fmt.upper()} повреждён или имеет неверный формат.") from exc
    if not blocks:
        raise DocumentError("Документ пуст или содержит только пробелы.")
    return Document(source.name, fmt, len(data), tuple(blocks))
