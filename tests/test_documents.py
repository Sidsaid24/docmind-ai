import subprocess
import sys
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from docmind.documents import DocumentError, NoTextLayerError, load_document
from docmind.models import TextBlock


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1251"])
def test_txt(tmp_path: Path, encoding: str) -> None:
    path = tmp_path / "Пример.TXT"
    data = "Привет\r\n\r\nЁж".encode(encoding)
    path.write_bytes(data)
    doc = load_document(str(path))
    assert (doc.filename, doc.format, doc.size_bytes) == (path.name, "txt", len(data))
    assert doc.blocks == (TextBlock("Привет", line=1), TextBlock("Ёж", line=3))
    assert doc.text == "Привет\nЁж"
    assert doc.char_count == len(doc.text)


def test_docx(tmp_path: Path) -> None:
    path = tmp_path / "sample.docx"
    file = Document()
    file.add_paragraph("Отчёт")
    file.add_paragraph()
    table = file.add_table(rows=2, cols=2)
    table.cell(1, 0).text = "Год"
    table.cell(1, 1).text = "2026"
    file.add_paragraph("Конец")
    file.save(path)
    doc = load_document(path)
    assert doc.blocks == (
        TextBlock("Отчёт", paragraph=1),
        TextBlock("Год\t2026", table=1, row=2),
        TextBlock("Конец", paragraph=3),
    )
    assert doc.size_bytes == path.stat().st_size


def test_pdf_page_numbers(tmp_path: Path) -> None:
    path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    page = writer.add_blank_page(200, 200)
    # Минимальный PDF с текстом на второй странице.
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (Hello) Tj ET")
    page.replace_contents(stream)
    writer.write(path)
    assert load_document(path).blocks == (TextBlock("Hello", page=2),)


def test_image_only_cli(tmp_path: Path) -> None:
    path = tmp_path / "image.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(100, 100)
    stream = DecodedStreamObject()
    # Встроенное серое изображение размером в один пиксель.
    stream.set_data(b"q 50 0 0 50 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x80 EI Q")
    page.replace_contents(stream)
    writer.write(path)
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "docmind", "extract", str(path)],
        capture_output=True, encoding="utf-8",
    )
    assert result.returncode == 1
    assert "Предупреждение" in result.stderr
    assert "OCR" in result.stderr


def test_pdf_without_text_and_encrypted(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(path)
    with pytest.raises(NoTextLayerError, match="OCR"):
        load_document(path)
    writer.encrypt("test")
    writer.write(path)
    with pytest.raises(DocumentError, match="пароля"):
        load_document(path)


@pytest.mark.parametrize("suffix", ["pdf", "docx", "txt"])
def test_empty(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"empty.{suffix}"
    path.touch()
    with pytest.raises(DocumentError, match="пуст"):
        load_document(path)


def test_empty_docx(tmp_path: Path) -> None:
    path = tmp_path / "empty.docx"
    Document().save(path)
    with pytest.raises(DocumentError, match="пуст"):
        load_document(path)


@pytest.mark.parametrize(("name", "data", "message"), [
    ("bad.pdf", b"broken", "повреждён"),
    ("bad.docx", b"broken", "повреждён"),
    ("bad.txt", b"\x98", "кодировки"),
    ("bom.txt", b"\xef\xbb\xbf\xff", "кодировки"),
    ("binary.txt", b"\x00", "двоичные"),
    ("empty.txt", b" \t\n", "пуст"),
    ("image.png", b"sample", "Неподдерживаемый"),
])
def test_invalid(tmp_path: Path, name: str, data: bytes, message: str) -> None:
    path = tmp_path / name
    path.write_bytes(data)
    with pytest.raises(DocumentError, match=message):
        load_document(path)


def test_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("docmind.documents.MAX_BYTES", 3)
    path = tmp_path / "large.txt"
    path.write_bytes(b"abc")
    assert load_document(path).text == "abc"
    path.write_bytes(b"abcd")
    with pytest.raises(DocumentError, match="Размер"):
        load_document(path)


def test_extract_cli(tmp_path: Path) -> None:
    path = tmp_path / "тест файла.txt"
    command = [sys.executable, "-X", "utf8", "-m", "docmind", "extract", str(path)]
    missing = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert missing.returncode == 1
    assert "не найден" in missing.stderr
    assert "Traceback" not in missing.stderr
    path.write_text("Москва", encoding="utf-8")
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
    assert path.name in result.stdout
    assert "Символов: 6" in result.stdout
    assert "[Строка 1]\nМосква" in result.stdout
