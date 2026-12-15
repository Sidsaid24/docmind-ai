import sys
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("chromadb")

from docmind import embeddings
from docmind.__main__ import main
from docmind.embeddings import Embedder, EmbeddingError
from docmind.indexing import index_document, source_key
from docmind.search import search_documents
from docmind.storage import ChromaStore


class Encoder:
    max_seq_length = 512

    def token_count(self, text: str) -> int:
        return len(text)

    def encode(self, texts: list[str]) -> list[list[float]]:
        if "passage: сбой" in texts:
            raise RuntimeError("сбой")
        values = {"А": [1., 0.], "Б": [.8, .6], "В": [0., 1.]}
        return [values[text.split(": ")[1]] + [0.] * 382 for text in texts]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ChromaStore]:
    with closing(ChromaStore(tmp_path)) as db:
        yield db


def test_cosine_and_metadata(store: ChromaStore) -> None:
    path = store.root / "Мой файл.txt"
    path.write_text("В\nБ\nА", encoding="utf-8")
    model = Embedder(Encoder())
    assert index_document(path, store, model) == 3
    assert index_document(path, store, model) == 0
    assert store.count() == 3
    hits = search_documents("А", store, model, 2)
    assert [h.score for h in hits] == pytest.approx([1., .8], abs=1e-6)
    assert [h.block.line for h in hits] == [3, 2]
    assert hits[0].path == path.name and hits[0].block.text == "А"
    assert (hits[0].start, hits[0].end) == (0, 1)
    assert hits[0].chunk_id.startswith(hits[0].document_id)
    assert len(search_documents("А", store, model, 20)) == 3


def test_update_and_failure(store: ChromaStore) -> None:
    path = store.root / "test.txt"
    model = Embedder(Encoder())
    path.write_text("В", encoding="utf-8")
    index_document(path, store, model)
    path.write_text("А\n" * 32 + "сбой", encoding="utf-8")
    with pytest.raises(EmbeddingError):
        index_document(path, store, model)
    assert store.count() == store.collection.count() == 1
    assert [h.block.text for h in search_documents("А", store, model)] == ["В"]
    path.write_text("Б", encoding="utf-8")
    assert index_document(path, store, model) == 1
    assert index_document(path, store, model, 500, 100) == 1
    assert [h.block.text for h in search_documents("А", store, model)] == ["Б"]


def test_same_names(store: ChromaStore) -> None:
    for folder in ("one", "two"):
        path = store.root / folder / "test.txt"
        path.parent.mkdir()
        path.write_text("А", encoding="utf-8")
        index_document(path, store, Embedder(Encoder()))
    assert store.count() == 2
    store.remove("one/test.txt")
    assert store.count() == 1
    with pytest.raises(ValueError):
        store.remove("one/test.txt")


def test_empty(store: ChromaStore) -> None:
    assert search_documents("А", store, Embedder()) == []
    assert store.count() == 0


@pytest.mark.parametrize("query,k", [(" ", 1), ("А", 0), ("А", 21), ("А", True)])
def test_bad_request(store: ChromaStore, query: str, k: int) -> None:
    with pytest.raises(ValueError):
        search_documents(query, store, Embedder(), k)


@pytest.mark.parametrize("relative", ["../outside.txt", "chroma/test.txt"])
def test_outside(tmp_path: Path, relative: str) -> None:
    with pytest.raises(ValueError):
        source_key(tmp_path / relative, tmp_path.resolve())


def test_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                  capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(embeddings, "_LocalE5", Encoder)
    path = Path("data/test.txt")
    path.parent.mkdir()
    path.write_text("А", encoding="utf-8")
    for args, message in [
        (["index", str(path)], "Записано чанков: 1"),
        (["index", str(path)], "уже проиндексирован"),
        (["stats"], "Документов: 1"),
        (["search", "А", "--top-k", "1"], "Строка 1"),
        (["remove", str(path)], "удалён из индекса"),
        (["stats"], "Документов: 0"),
    ]:
        monkeypatch.setattr(sys, "argv", ["docmind", *args])
        assert main() == 0
        assert message in capsys.readouterr().out
    assert path.is_file()


def test_page_paragraph_table(store: ChromaStore) -> None:
    from docmind.chunking import chunk_document
    from docmind.models import Document, TextBlock

    model = Embedder(Encoder())
    blocks = (TextBlock("Б", paragraph=2), TextBlock("В", table=3, row=4))
    pdf = Document("demo.pdf", "pdf", 100, (TextBlock("А", page=7),))
    docx = Document("demo.docx", "docx", 100, blocks)
    for doc in (pdf, docx):
        store.replace(doc.filename, doc.format, model.embed_chunks(chunk_document(doc)))
    hits = search_documents("А", store, model)
    assert [h.block for h in hits] == [*pdf.blocks, *docx.blocks]


def test_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["docmind", "index", "data/missing.txt"])
    assert main() == 1
    assert "Файл не найден" in capsys.readouterr().err


def test_document_scope(store: ChromaStore) -> None:
    model = Embedder(Encoder())
    for name, content in [("a.txt", "А\nА"), ("b.txt", "Б"), ("c.txt", "В")]:
        path = store.root / name
        path.write_text(content, encoding="utf-8")
        index_document(path, store, model)
    assert store.document_counts() == {"a.txt": 2, "b.txt": 1, "c.txt": 1}
    assert search_documents("А", store, model, 1, sources=[])[0].path == "a.txt"
    assert search_documents("А", store, model, 1, sources=["c.txt"])[0].path == "c.txt"
    hits = search_documents("А", store, model, sources=["c.txt", "b.txt"])
    assert [h.path for h in hits] == ["b.txt", "c.txt"]
    store.remove("b.txt")
    assert store.document_counts() == {"a.txt": 2, "c.txt": 1}
    assert (store.root / "b.txt").read_text(encoding="utf-8") == "Б"
    with pytest.raises(ValueError, match="нет в индексе"):
        search_documents("А", store, model, sources=["b.txt"])


def test_cli_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                   capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(embeddings, "_LocalE5", Encoder)
    Path("data").mkdir()
    for name, content in [("a.txt", "А"), ("b.txt", "Б")]:
        path = Path("data") / name
        path.write_text(content, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["docmind", "index", str(path)])
        assert main() == 0
    monkeypatch.setattr(sys, "argv", ["docmind", "list"])
    assert main() == 0
    assert "a.txt | TXT | Чанков: 1" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["docmind", "search", "А", "--document", "data/b.txt"])
    assert main() == 0
    output = capsys.readouterr().out
    assert "b.txt" in output and "a.txt" not in output
