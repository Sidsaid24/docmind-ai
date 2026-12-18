"""Жизненный цикл гибридного поиска на изолированной ChromaDB без моделей."""

import json
import sys
import weakref
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("chromadb")

from docmind import embeddings, lexical, lexical_single, ollama, rag
from docmind.__main__ import main
from docmind.embeddings import Embedder
from docmind.indexing import index_document
from docmind.lexical_index import IndexBudgetExceeded, LexicalIndex
from docmind.search import search_documents
from docmind.storage import ChromaStore, PublicationUnknown
from tools.benchmark import ArtificialEncoder
from tools.benchmark_bm25 import counted_search


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ChromaStore]:
    with closing(ChromaStore(tmp_path)) as db:
        yield db


def add(db: ChromaStore, name: str, text: str, size: int = 1000) -> int:
    path = db.root / name
    path.write_text(text, encoding="utf-8")
    return index_document(path, db, Embedder(ArtificialEncoder()), size, 0)


def test_integrated_smoke(store: ChromaStore) -> None:
    model = Embedder(ArtificialEncoder())
    question = "Какое давление RX-4001?"
    stats = store.lexical.stats
    assert not search_documents(question, store, model, hybrid=True)
    add(store, "a.txt", "Давление RX-4001 составляет 139 кПа.")
    add(store, "b.txt", "Давление RX-4002 составляет 329 кПа.")
    search_documents(question, store, model)
    assert store.lexical.index is None and not stats.builds

    def ask(value: int) -> None:
        hits = search_documents(question, store, model, hybrid=True, expand=True)
        assert hits[0].path == "a.txt"
        raw = json.dumps(dict(answer=f"{value} кПа", quotes=[hits[0].block.text]))
        with patch.object(ollama, "generate", return_value=raw):
            answer = rag.answer_question(question, hits)
        assert answer and answer.text == f"{value} кПа" and answer.sources == (hits[0],)
        print(stats.cache, stats.algorithm, stats.builds, stats.scans, stats.get_calls,
              stats.chunk_tokenizations, stats.postings, answer.text)

    ask(139)
    assert (stats.builds, stats.scans, stats.get_calls, stats.chunk_tokenizations) == (1, 1, 1, 2)
    assert stats.build_ms > 0 and stats.structure_bytes > 0
    ask(139)
    assert stats.cache == "hit" and stats.build_ms == 0
    assert not (stats.scans or stats.get_calls or stats.chunk_tokenizations)
    add(store, "a.txt", "Давление RX-4001 составляет 155 кПа.")
    assert store.lexical.index is None and stats.invalidations["replace"] == 1
    print("mutated", dict(stats.invalidations))
    ask(155)
    assert stats.builds == 2 and stats.misses == 2 and stats.hits == 1


def test_reuse_invalidate_close(store: ChromaStore) -> None:
    add(store, "a.txt", "ток")
    first = store.lexical_search("ток", 5)
    previous = weakref.ref(store.lexical.index)
    assert add(store, "a.txt", "ток") == 0
    with (patch.object(store, "scan", side_effect=AssertionError),
          patch.object(store.collection, "get", side_effect=AssertionError),
          patch.object(lexical, "lexical_terms", wraps=lexical.lexical_terms) as terms):
        assert not store.lexical_search("вода", 5)
        terms.assert_called_once_with("вода")
    assert previous() is store.lexical.index
    add(store, "a.txt", "ток", 500)
    assert previous() is None
    assert store.lexical_search("ток", 5) != first
    add(store, "b.txt", "ток")
    add(store, "c.txt", "ток")
    assert len(store.lexical_search("ток", 5)) == 3
    store.remove("b.txt")
    assert len(store.lexical_search("ток", 5)) == 2
    with pytest.raises(ValueError):
        store.lexical_search("ток", 5, ["b.txt"])
    stats = store.lexical.stats
    assert stats.invalidations == {"replace": 1, "add": 1, "remove": 1}
    store.close()
    assert store.lexical.index is None and stats.invalidations["close"] == 1
    with pytest.raises(RuntimeError):
        store.lexical_search("ток", 5)
    with closing(ChromaStore(store.root)) as reopened:
        assert reopened.lexical.index is None
        assert len(reopened.lexical_search("ток", 5)) == 2
        reopened.remove("a.txt")
        reopened.remove("c.txt")
        assert not reopened.lexical_search("ток", 5)
        assert reopened.lexical.index is None


def test_three_algorithms_and_filters(store: ChromaStore) -> None:
    add(store, "a.txt", "ёлка ток\n" * 129)
    add(store, "b.txt", "ток ток ток\nвода")
    add(store, "c.txt", "вода\nRX-300 ёлка")
    for scope in (None, [], ["a.txt"], ["b.txt", "c.txt"], ["b.txt", "b.txt"]):
        query = "елка ток RX-300"
        ids = store.lexical_search(query, 20, scope)
        hits = store.lexical.index.search(query, 20, store._versions(scope) if scope else None).hits
        for module, algorithm in ((lexical, lexical.bm25), (lexical_single, lexical_single.bm25_single_pass)):
            result = counted_search(module, algorithm, query, lambda: store.scan(scope), 20)
            assert result["keys"] == ids == [key for key, _ in hits]
            assert result["scores"] == pytest.approx([v for _, v in hits], rel=1e-12, abs=0)
    assert store.lexical.stats.builds == 1
    with pytest.raises(ValueError):
        store.lexical_search("ток", 5, ["missing"])


def test_publication_errors(store: ChromaStore) -> None:
    add(store, "a.txt", "старая")
    first = store.lexical_search("старая", 3)
    index = store.lexical.index
    with patch.object(store.collection, "modify", side_effect=RuntimeError("publish")):
        with pytest.raises(RuntimeError, match="publish"):
            add(store, "a.txt", "новая")
    assert store.lexical_search("старая", 3) == first and store.lexical.index is index
    with patch.object(store.collection, "delete", side_effect=RuntimeError("cleanup")):
        with pytest.raises(RuntimeError, match="cleanup"):
            add(store, "a.txt", "новая")
    assert store.lexical.index is None and not store.lexical_search("старая", 3)
    assert store.lexical_search("новая", 3)
    with patch.object(store.collection, "delete", side_effect=RuntimeError("cleanup")):
        with pytest.raises(RuntimeError, match="cleanup"):
            store.remove("a.txt")
    assert store.lexical.index is None and not store.lexical_search("новая", 3)


@pytest.mark.parametrize("failure", [OSError("read"), ValueError("metadata"), RuntimeError("bug")])
def test_no_fallback_on_error(store: ChromaStore, failure: Exception) -> None:
    add(store, "a.txt", "ток")
    with patch.object(store, "scan", side_effect=failure):
        with pytest.raises(type(failure)):
            store.lexical_search("ток", 1)
    assert not store.lexical.blocked and not store.lexical.stats.fallbacks
    assert store.lexical.index is None and store.lexical_search("ток", 1)


def test_budget_chain(store: ChromaStore) -> None:
    add(store, "a.txt", "ток\nток ток")
    expected = lexical.bm25("ток", lambda: store.scan(None), 5)
    stats = store.lexical.stats
    with patch.object(LexicalIndex, "build", side_effect=IndexBudgetExceeded) as build:
        assert store.lexical_search("ток", 5) == expected
        assert stats.algorithm == "single_pass" and store.lexical.blocked
        assert add(store, "a.txt", "ток\nток ток") == 0
        with patch.object(lexical_single, "bm25_single_pass", side_effect=lexical_single.MatchBudgetExceeded):
            assert store.lexical_search("ток", 5) == expected
        assert stats.algorithm == "reference" and stats.cache == "blocked"
        assert stats.fallback_reasons == ("build_budget", "match_budget")
        assert stats.fallbacks == {"build_budget": 2, "match_budget": 1}
        build.assert_called_once()
    add(store, "b.txt", "ток")
    assert not store.lexical.blocked and len(store.lexical_search("ток", 5)) == 3
    assert stats.algorithm == "inverted"


def test_query_budget_keeps_index(store: ChromaStore) -> None:
    add(store, "a.txt", "ток")
    expected = store.lexical_search("ток", 3)
    index = store.lexical.index
    with patch.object(index, "search", side_effect=IndexBudgetExceeded):
        assert store.lexical_search("ток", 3) == expected
        assert store.lexical.stats.fallback_reasons == ("query_budget",)
    assert store.lexical_search("ток", 3) == expected
    assert store.lexical.stats.algorithm == "inverted" and store.lexical.index is index


def test_external_change_during_build(store: ChromaStore) -> None:
    add(store, "a.txt", "ток")
    with closing(ChromaStore(store.root)) as second:
        reader = store.scan

        def changing(scope: list[str] | None) -> Iterator[tuple[str, str]]:
            yield from reader(scope)
            add(second, "b.txt", "ток")

        with patch.object(store, "scan", changing), pytest.raises(RuntimeError, match="изменилась"):
            store.lexical_search("ток", 5)
        assert store.lexical.index is None
        assert len(store.lexical_search("ток", 5)) == 2
        assert len(second.lexical_search("ток", 5)) == 2
        assert second.lexical.index is not store.lexical.index
        second.remove("b.txt")
        assert len(store.lexical_search("ток", 5)) == 1
        assert store.lexical.stats.invalidations["external"] == 1
    assert store.lexical_search("ток", 5)


def test_separate_libraries(store: ChromaStore, tmp_path: Path) -> None:
    with closing(ChromaStore(tmp_path / "other")) as other:
        add(store, "a.txt", "ток")
        add(other, "a.txt", "вода")
        assert store.lexical_search("ток", 1)
        assert not other.lexical_search("ток", 1)
        assert store.lexical.index is not other.lexical.index


def test_cli_hybrid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(embeddings, "_LocalE5", ArtificialEncoder)
    with closing(ChromaStore(tmp_path / "data")) as db:
        add(db, "a.txt", "Давление RX-4001 139 кПа.")
    monkeypatch.setattr(sys, "argv", ["docmind", "search", "RX-4001", "--mode", "hybrid"])
    assert main() == 0
    assert "139 кПа" in capsys.readouterr().out


def test_upload_cleanup_after_publish(store: ChromaStore) -> None:
    from docmind.uploads import index_upload

    with patch.object(store.collection, "delete", side_effect=RuntimeError("cleanup")):
        with pytest.raises(RuntimeError, match="cleanup"):
            index_upload("file.txt", b"sample", store, Embedder(ArtificialEncoder()))
    assert (store.root / "uploads/file.txt").read_bytes() == b"sample"
    assert store.lexical_search("sample", 1)


def test_modify_error_after_commit(store: ChromaStore) -> None:
    add(store, "a.txt", "ток")
    store.lexical_search("ток", 1)
    modify = store.collection.modify

    def publish_then_fail(**kwargs: object) -> None:
        modify(**kwargs)
        raise RuntimeError("after modify")

    with patch.object(store.collection, "modify", publish_then_fail):
        with pytest.raises(RuntimeError, match="after modify"):
            add(store, "a.txt", "вода")
    assert store.lexical.index is None
    assert store.lexical_search("вода", 1) and not store.lexical_search("ток", 1)


def test_streamlit_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from docmind import storage

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(embeddings, "_LocalE5", ArtificialEncoder)
    monkeypatch.setattr(ollama, "check_model", lambda: None)
    monkeypatch.setattr(ollama, "generate", lambda *args: pytest.fail("unexpected generation"))
    with closing(ChromaStore(tmp_path / "data")) as db:
        add(db, "a.txt", "Давление RX-4001 139 кПа")
        monkeypatch.setattr(storage, "ChromaStore", lambda root: db)
        ui = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10).run()
        ui.radio[0].set_value("Поиск").run()
        for question in ("RX-4001", "Давление"):
            ui.chat_input[0].set_value(question).run()
            assert not ui.exception and not ui.error
        assert db.lexical.stats.builds == db.lexical.stats.hits == 1
        ui.selectbox(key="target").select("a.txt").run()
        ui.button(key="remove_" + db.active["a.txt"]).click().run()
        assert not ui.exception and db.lexical.index is None and not db.active


@pytest.mark.parametrize("committed", [True, False])
def test_uncertain_upload(store: ChromaStore, committed: bool) -> None:
    from docmind.uploads import index_upload

    model = Embedder(ArtificialEncoder())
    assert index_upload("other.txt", b"original", store, model) == 1
    original = store.active.copy()
    assert store.lexical_search("original", 1)
    modify = store.collection.modify
    refresh = store._refresh
    attempted = False

    def fail_publish(**kwargs: object) -> None:
        nonlocal attempted
        if committed:
            modify(**kwargs)
        attempted = True
        raise RuntimeError("publish")

    def fail_recovery() -> None:
        if attempted:
            raise OSError("metadata")
        refresh()

    with patch.object(store.collection, "modify", fail_publish), patch.object(store, "_refresh", fail_recovery):
        with pytest.raises(PublicationUnknown) as error:
            index_upload("new.txt", b"additional", store, model)
    key = "uploads/new.txt"
    with closing(ChromaStore(store.root)) as reopened:
        assert (key in reopened.active) == committed
        assert original.items() <= reopened.active.items()
        assert bool(reopened.lexical_search("additional", 1)) == committed
    assert (store.root / key).is_file()
    assert (store.root / key).read_bytes() == b"additional"
    assert (store.root / "uploads/other.txt").read_bytes() == b"original"
    assert store.lexical.index is None
    assert "неизвестен" in str(error.value)
    assert bool(store.lexical_search("additional", 1)) == committed
    assert index_upload("new.txt", b"additional", store, model) == (0 if committed else 1)
    assert store.lexical_search("additional", 1)


@pytest.mark.parametrize("committed", [True, False])
def test_verified_upload_failure(store: ChromaStore, committed: bool) -> None:
    from docmind.uploads import index_upload

    modify = store.collection.modify

    def fail(**kwargs: object) -> None:
        if committed:
            modify(**kwargs)
        raise RuntimeError("publish")

    with patch.object(store.collection, "modify", fail), pytest.raises(RuntimeError, match="publish"):
        index_upload("file.txt", b"sample", store, Embedder(ArtificialEncoder()))
    assert (store.root / "uploads/file.txt").exists() == committed
    assert bool(store.lexical_search("sample", 1)) == committed


def test_replaced_upload_is_not_ours(store: ChromaStore) -> None:
    from docmind.uploads import index_upload

    def replace(path: Path, *_: object) -> int:
        path.rename(path.with_suffix(".old"))
        path.write_bytes(b"other")
        raise ValueError("invalid")

    with patch("docmind.uploads.index_document", replace), pytest.raises(ValueError, match="invalid"):
        index_upload("file.txt", b"sample", store, Embedder(ArtificialEncoder()))
    assert (store.root / "uploads/file.txt").read_bytes() == b"other"


def test_unknown_replacement_keeps_previous_version(store: ChromaStore) -> None:
    add(store, "previous.txt", "original")
    before = store.active.copy()
    refresh = store._refresh
    attempted = False

    def fail(**kwargs: object) -> None:
        nonlocal attempted
        attempted = True
        raise RuntimeError("publish")

    def unavailable() -> None:
        if attempted:
            raise OSError("metadata")
        refresh()

    with patch.object(store.collection, "modify", fail), patch.object(store, "_refresh", unavailable):
        with pytest.raises(PublicationUnknown):
            add(store, "previous.txt", "replacement")
    with closing(ChromaStore(store.root)) as reopened:
        assert reopened.active == before
        assert reopened.lexical_search("original", 1)
        assert not reopened.lexical_search("replacement", 1)
        assert add(reopened, "previous.txt", "replacement") == 1
        assert reopened.lexical_search("replacement", 1)
        assert reopened.collection.count() == 1
