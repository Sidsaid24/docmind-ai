import subprocess
import sys
from pathlib import Path

import pytest
from docx import Document as WordDocument
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from docmind.chunking import chunk_document
from docmind.documents import load_document
from docmind.models import Document, TextBlock


def sample(text: str) -> Document:
    return Document("sample.txt", "txt", len(text.encode()), (TextBlock(text, line=1),))


@pytest.mark.parametrize("text", ["", "  ", "\n\t" * 1000])
def test_empty(text: str) -> None:
    assert list(chunk_document(sample(text))) == []
    assert list(chunk_document(Document("empty.txt", "txt", 0, ()))) == []


def test_short() -> None:
    chunk, = chunk_document(sample("Привет, world!"))
    assert chunk.text == "Привет, world!"
    assert (chunk.number, chunk.start, chunk.end) == (1, 0, 14)
    assert chunk.char_count == 14
    assert chunk.page is None


def test_defaults_and_long_word() -> None:
    chunks = list(chunk_document(sample("я" * 1801)))
    assert [(c.start, c.end) for c in chunks] == [(0, 1000), (800, 1800), (1600, 1801)]


def test_prefer_word_boundary() -> None:
    chunks = list(chunk_document(sample("Привет мир hello"), 9, 0))
    assert [c.text for c in chunks] == ["Привет ", "мир hello"]


@pytest.mark.parametrize("size,overlap", [(1, 0), (9, 0), (16, 4), (7, 6)])
def test_coverage(size: int, overlap: int) -> None:
    text = ("Привет, world!\nКак дела? Python 你好 " * 12).rstrip()
    chunks = list(chunk_document(sample(text), size, overlap))
    covered = set()
    previous = None
    for number, c in enumerate(chunks, 1):
        assert c.number == number
        assert c.text == text[c.start:c.end]
        assert c.text.strip() and 0 < c.char_count == len(c.text) <= size
        if previous:
            assert c.start > previous.start
            if size > 1:
                assert previous.end - c.start == overlap
                assert previous.text[len(previous.text) - overlap:] == c.text[:overlap]
        covered.update(range(c.start, c.end))
        previous = c
    assert all(i in covered for i, char in enumerate(text) if not char.isspace())


def test_whitespace_gap() -> None:
    chunks = list(chunk_document(sample("A" + " " * 5000 + "Б"), 8, 3))
    assert [c.text.strip() for c in chunks] == ["A", "Б"]


def test_no_repeated_tail() -> None:
    chunks = list(chunk_document(sample("abcdef" + " " * 20), 6, 5))
    assert [c.text for c in chunks] == ["abcdef"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (1, -1), (2, 2), (2, 3)])
def test_invalid(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        list(chunk_document(sample("abc"), size, overlap))


def test_txt_ids(tmp_path: Path) -> None:
    path = tmp_path / "пример.txt"
    path.write_text("повтор\n\nповтор", encoding="utf-8")
    chunks = list(chunk_document(load_document(path)))
    assert chunks == list(chunk_document(load_document(path)))
    a, b = chunks
    assert a.filename == path.name and a.document_id == b.document_id
    assert a.chunk_id != b.chunk_id
    assert b.source.line == 3 and b.page is None
    path.write_text("замена\n\nповтор", encoding="utf-8")
    assert next(chunk_document(load_document(path))).document_id != a.document_id


def test_docx(tmp_path: Path) -> None:
    path = tmp_path / "test.docx"
    doc = WordDocument()
    doc.add_paragraph("Результат")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Итого"
    doc.save(path)
    a, b = chunk_document(load_document(path))
    assert a.source.paragraph == 1
    assert (b.source.table, b.source.row) == (1, 1)
    assert a.page is b.page is None


def test_pdf(tmp_path: Path) -> None:
    path = tmp_path / "pages.pdf"
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    for word in ("First", "Second"):
        page = writer.add_blank_page(200, 200)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 100 Td ({word}) Tj ET".encode())
        page.replace_contents(stream)
    writer.write(path)
    chunks = chunk_document(load_document(path))
    assert [(c.page, c.start, c.text) for c in chunks] == [(2, 0, "First"), (3, 0, "Second")]


def test_cli(tmp_path: Path) -> None:
    path = tmp_path / "два слова.txt"
    path.write_text("АБВГДЕЖЗ", encoding="utf-8")
    cmd = [sys.executable, "-X", "utf8", "-m", "docmind", "chunk", str(path),
           "--chunk-size", "5", "--chunk-overlap", "2"]

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*cmd, *args], capture_output=True, encoding="utf-8")

    summary = run()
    assert summary.returncode == 0 and "Чанков: 2" in summary.stdout
    assert "АБВ" not in summary.stdout
    result = run("--show", "2")
    assert result.returncode == 0
    for value in ("Строка 1", "[3:8]", "ГДЕЖЗ", "ID чанка"):
        assert value in result.stdout
    for args in [("--show", "3"), ("--chunk-overlap", "5")]:
        error = run(*args)
        assert error.returncode == 2 and "Traceback" not in error.stderr
