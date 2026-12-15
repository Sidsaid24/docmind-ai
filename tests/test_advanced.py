import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from docmind.lexical import bm25, fuse, tokens


def test_terms_and_ranking() -> None:
    assert tokens("Ёж SQL C++ C# CAN-FD Rx-407 1,25") == [
        "еж", "sql", "c++", "c#", "can-fd", "rx-407", "1.25",
    ]
    rows = [("b", "CAN-FD"), ("c", "CAN"), ("a", "can-fd")]
    assert bm25("CAN-FD", lambda: iter(rows), 2) == ["a", "b"]
    assert bm25("25", lambda: iter([("x", "125")]), 1) == []
    assert bm25("!?", lambda: iter(rows), 1) == []
    assert fuse(["x", "z"], ["y", "z"], 3)[0][0] == "z"
    assert fuse(["a"], ["b"], 1)[0][0] == "b"


pytest.importorskip("chromadb")

from docmind import ollama
from docmind.embeddings import Embedder
from docmind.indexing import index_document
from docmind.rag import INPUT_BYTES, _context, answer_question
from docmind.search import SearchResult, search_documents, with_neighbors
from docmind.storage import ChromaStore
from test_quality import TITLE, corpus


class Encoder:
    max_seq_length = 512

    def token_count(self, text: str) -> int:
        return len(text)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1., 0.] + [0.] * 382 if text.startswith("query:") or "наименование" in text
                else [0., 1.] + [0.] * 382 for text in texts]


def test_title_and_neighbor_coordinates(tmp_path: Path) -> None:
    paths = corpus(tmp_path)
    model = Embedder(Encoder())
    question = "Какое наименование темы проекта?"
    with closing(ChromaStore(tmp_path)) as store:
        for path in paths:
            index_document(path, store, model)
    with closing(ChromaStore(tmp_path)) as store:
        scope = ["Проект.docx"]
        old = search_documents(question, store, model, 1)
        assert [h.block.paragraph for h in old] == [20]
        hits = search_documents(question, store, model, 1, sources=scope, hybrid=True, expand=True)
        assert [h.block.paragraph for h in hits] == [19, 20, 21]
        assert all(h.path in scope for h in hits)
        assert with_neighbors(hits, store, ["Вектор.txt"]) == []
        expanded = with_neighbors(hits, store, scope)
        assert [h.block.paragraph for h in expanded] == [19, 20, 21, 23]
        prompt, _ = _context(question, hits)
        assert json.loads(prompt)["fragments"] == [{"field": "наименование темы", "value": TITLE}]
        with patch.object(ollama, "generate", return_value=json.dumps(
            {"answer": TITLE, "quotes": [TITLE, TITLE]}
        )):
            answer = answer_question(question, hits)
            assert answer and answer.sources == (hits[0],)
        with patch.object(ollama, "generate", return_value=json.dumps(
            {"answer": "наименование темы", "quotes": ["наименование темы"]}
        )):
            assert answer_question(question, old) is None


def test_paged_scope(tmp_path: Path) -> None:
    model = Embedder(Encoder())
    with closing(ChromaStore(tmp_path)) as store:
        for name, body in [("one.txt", "обычный текст\n" * 130 + "Код RT-17"),
                           ("two.txt", "Код RT-17")]:
            path = tmp_path / name
            path.write_text(body, encoding="utf-8")
            index_document(path, store, model)
        assert len(list(store.scan(["one.txt"]))) == 131
        hits = search_documents("RT-17", store, model, 1, hybrid=True, sources=["one.txt"])
        assert [(h.path, h.block.line) for h in hits] == [("one.txt", 131)]
        assert [h.block.line for h in with_neighbors(hits, store)] == [130, 131]


def test_budget_for_neighbors() -> None:
    from docmind.models import TextBlock
    hits = [SearchResult("f", "d", str(i), i, 0, len(t), TextBlock(t, line=i), .8)
            for i, t in enumerate(["я" * 4000, "факт", "детали", "факт"], 1)]
    prompt, used = _context("Где?", hits)
    from docmind.rag import SYSTEM
    assert len((SYSTEM + prompt).encode()) <= INPUT_BYTES
    assert [h.number for _, h in used] == [1, 2, 3]
