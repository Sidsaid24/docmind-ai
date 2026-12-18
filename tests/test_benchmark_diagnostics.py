import json
from pathlib import Path

import pytest

pytest.importorskip("chromadb")

from tools import benchmark as bench
from tools import benchmark_diagnostics as diag
from docmind import rag, search, lexical
from docmind.models import TextBlock


def test_scores_and_terms() -> None:
    texts = {"a": "MX-880 5 бар", "b": "MX-881 5 бар", "c": "test"}
    query = "MX-880 бар"
    assert lexical.lexical_terms(query) == ["mx-880", "бар"]
    scores = diag.lexical_scores(query, texts)
    assert list(scores) == lexical.bm25(query, lambda: iter(texts.items()), 3)
    assert scores["a"] > scores["b"] > 0 and "c" not in scores


def test_separate_flags() -> None:
    case = diag.Case("test", "30", "foo.pdf", "page", 1)
    hit = search.SearchResult("documents/foo.pdf", "d", "c", 1, 0, 3, TextBlock("text", page=1), 0.)
    wrong = diag.answer_flags(case, rag.Answer("300", (hit,)))
    assert not wrong["number_match"] and wrong["source_match"]
    other = diag.answer_flags(case, rag.Answer("30", ()))
    assert other["number_match"] and not other["source_match"]
    assert not diag.answer_flags(case, None)["source_match"]


def test_no_foreign_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "ROOT", tmp_path.resolve())
    source, output = bench.new_run(), bench.new_run()
    (source / "environment.json").write_text(json.dumps({"profile": {"size": 3, "real": True}}))
    (source / "documents").mkdir()
    (source / "documents/station-001.txt").write_text("unverified")
    with pytest.raises(diag.StopRun, match="non_synthetic"):
        diag.validated_copy(source, output, diag.Monitor(output, 512, 2048))
    assert not list(output.iterdir())


def test_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "documents"
    folder.mkdir()
    path, case = diag.create_document(folder, 1, small=True)
    model = bench.Embedder(bench.ArtificialEncoder())
    with diag.closing(bench.ChromaStore(tmp_path)) as store:
        bench.indexing.index_document(path, store, model)
        catalog = diag.catalog(tmp_path, [case], store)
        monkeypatch.setattr(diag.ollama, "_post", lambda *a, **k: pytest.fail("unexpected API"))
        row = diag.trace(case, 1, store, model)
        key = row["hybrid"][0]
        assert row["generation"] is None and row["number_present"] and row["source_present"]
        assert row["pool"]["distances"][key] < .001
        assert row["expanded"][0] == key and row["rrf_rank"][key] == 1
        assert catalog[key]["block"]["line"] == 1
        monkeypatch.setattr(diag.ollama, "_post", bench.fake_post)
        generation = diag.trace(case, 5, store, model, True)["generation"]
        assert generation["number_match"] and generation["source_match"] and generation["raw"]
