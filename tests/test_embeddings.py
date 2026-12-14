import math
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from docmind import embeddings
from docmind.__main__ import main
from docmind.chunking import chunk_document
from docmind.embeddings import Embedder, EmbeddingError, cosine_similarity, normalize
from docmind.models import Document, TextBlock


class FakeEncoder:
    max_seq_length = 12

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def token_count(self, text: str) -> int:
        return len(text.split()) + 2

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[3.0, 4.0] + [0.0] * 382 for _ in texts]


def test_lazy_load_once(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = Mock(return_value=FakeEncoder())
    monkeypatch.setattr(embeddings, "_LocalE5", factory)
    model = Embedder()
    assert model.embed_texts([]) == []
    factory.assert_not_called()
    vector = model.embed_text(" Москва ")
    assert len(vector) == 384 and math.hypot(*vector) == pytest.approx(1)
    assert vector[:2] == pytest.approx((0.6, 0.8))
    model.embed_query("Где Кремль?")
    factory.assert_called_once()
    assert factory.return_value.calls == [["passage: Москва"], ["query: Где Кремль?"]]


def test_batches() -> None:
    fake = FakeEncoder()
    vectors = Embedder(fake, 2).embed_texts(["A", "B", "В"])
    assert len(vectors) == 3
    assert fake.calls == [["passage: A", "passage: B"], ["passage: В"]]


def test_sources() -> None:
    doc = Document("test.pdf", "pdf", 100, (TextBlock("abcdefgh", page=7),))
    chunks = list(chunk_document(doc, 5, 2))
    fake = FakeEncoder()
    results = list(Embedder(fake).embed_chunks(iter(chunks)))
    assert [r.chunk for r in results] == chunks
    assert results[1].chunk.page == 7
    assert results[1].chunk.chunk_id == chunks[1].chunk_id
    assert fake.calls == [["passage: abcde", "passage: defgh"]]


def test_token_limit() -> None:
    fake = FakeEncoder()
    model = Embedder(fake)
    model.embed_text("x " * 9)
    with pytest.raises(ValueError, match="13 токенов"):
        model.embed_query("x " * 10)
    assert len(fake.calls) == 1


@pytest.mark.parametrize("value", ["", " \n ", None, 2])
def test_invalid_text(value: object) -> None:
    with pytest.raises(ValueError):
        Embedder(FakeEncoder()).embed_text(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("vector", [[], [0], [math.inf], [math.nan], [True]])
def test_invalid_vector(vector: list[float]) -> None:
    with pytest.raises(ValueError):
        normalize(vector)


def test_cosine() -> None:
    assert cosine_similarity([1, 0], [0, 1]) == 0
    assert cosine_similarity([1, 0], [-2, 0]) == -1
    assert cosine_similarity([2, 3], [4, 6]) == pytest.approx(1)
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])


def test_missing_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "MODEL_PATH", tmp_path)
    with pytest.raises(EmbeddingError, match="локальных весов"):
        Embedder().embed_text("test")


def test_cpu_local_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "MODEL_PATH", tmp_path)
    for name in ("model.safetensors", "modules.json", "config.json",
                 "tokenizer.json", "1_Pooling/config.json"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    library = Mock()
    library.SentenceTransformer.side_effect = OSError("broken")
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    with pytest.raises(EmbeddingError, match="OSError"):
        Embedder().embed_query("word")
    options = library.SentenceTransformer.call_args.kwargs
    assert options["device"] == "cpu"
    assert options["local_files_only"] is True
    assert options["trust_remote_code"] is False


def test_invalid_batch() -> None:
    with pytest.raises(ValueError):
        Embedder(batch_size=0)
    model = Embedder(FakeEncoder())
    with pytest.raises(ValueError):
        model.embed_texts("abc")
    with pytest.raises(ValueError):
        list(model.embed_chunks("abc"))  # type: ignore[arg-type]


@pytest.mark.parametrize("rows", [[], [[0.0] * 384], [[1.0]]])
def test_bad_output(rows: list[list[float]]) -> None:
    fake = Mock(max_seq_length=512)
    fake.token_count.return_value = 5
    fake.encode.return_value = rows
    with pytest.raises(EmbeddingError):
        Embedder(fake).embed_text("test")


def test_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(embeddings, "_LocalE5", FakeEncoder)
    path = tmp_path / "example.txt"
    path.write_text("Москва\nПитер", encoding="utf-8")
    for args, expected in [
        (["embed", "example"], "Первые 5"),
        (["compare", "a", "b"], "1.00000"),
        (["embed-doc", str(path)], "Векторов: 2"),
    ]:
        monkeypatch.setattr(sys, "argv", ["docmind", *args])
        assert main() == 0
        out = capsys.readouterr().out
        assert expected in out and "384" in out and "Время" in out
        assert "Москва" not in out
