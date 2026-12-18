import csv
import json
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("chromadb")
from docmind import embeddings, indexing, ollama, rag, search, storage_lock
from tools import benchmark, benchmark_metrics as metrics, diagnose_multi_entity as diag


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(benchmark, "ROOT", tmp_path.resolve())
    (tmp_path / "pyproject.toml").write_text("test")
    source = benchmark.new_run()
    monkeypatch.setattr(diag, "SOURCE", source)
    monkeypatch.setattr(embeddings, "_LocalE5", lambda: pytest.fail("E5"))
    monkeypatch.setattr(ollama, "_post", lambda *a, **k: pytest.fail("Ollama"))
    monkeypatch.setattr(metrics, "swap_bytes", lambda: 0)
    monkeypatch.setattr(metrics, "process_memory", lambda: (1, {}, {}))
    monkeypatch.setattr(metrics, "model_memory", lambda _: {})
    monkeypatch.setattr(metrics, "system_memory", lambda: dict(pressure_level=1, swapins=0, swapouts=0))
    uploads = source / "data/uploads"
    uploads.mkdir(parents=True)
    with closing(diag.ChromaStore(source / "data")) as store:
        for i in range(1, 4):
            path, _ = diag.create_document(source, i, small=True)
            copy = uploads / path.name
            copy.write_bytes(path.read_bytes())
            indexing.index_document(copy, store, diag.Embedder(benchmark.ArtificialEncoder()))
    return source


def report(source: Path) -> dict:
    file, = source.parent.glob("run-*/diagnostics.json")
    return json.loads(file.read_text(encoding="utf-8"))


def test_smoke_matrix(library: Path) -> None:
    original = diag.manifest(library)
    leases = set(storage_lock._leases)
    assert diag.run(False) == 0
    data = report(library)
    assert data["status"] == "completed"
    rows = data["scenarios"]
    assert len(rows) == 7 and all(r["generation_calls"] == 1 for r in rows)
    assert rows[1]["decision"] == "rejected" and not rows[1]["verified"]
    assert rows[3]["decision"] == "accepted" and len(rows[3]["quote_links"]) == 3
    assert rows[-1]["decision"] == "rejected"
    for r in rows:
        assert json.loads(r["raw"])["answer"]
        assert r["input_bytes"] <= rag.INPUT_BYTES and r["schema"] == rag.SCHEMA
        assert r["system"] == rag.SYSTEM and r["seeds"] and r["expanded"]
    folder, = library.parent.glob("run-*/summary.csv")
    with folder.open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 7
    env = json.loads(folder.with_name("environment.json").read_text(encoding="utf-8"))
    assert env["before"] == env["after"] == original == diag.manifest(library)
    assert set(storage_lock._leases) == leases


def test_unobserved_equivalence(library: Path, tmp_path: Path) -> None:
    root = tmp_path / "copy"
    root.mkdir()
    monitor = metrics.Monitor(root, 512, 2048)
    diag.copy_library(root, monitor)
    model = diag.Embedder(benchmark.ArtificialEncoder())
    with closing(diag.ChromaStore(root)) as store:
        for q in (diag.QUESTIONS[0], diag.QUESTIONS[2]):
            hits = search.search_documents(q, store, model, 14, expand=True, hybrid=True)
            with patch.object(ollama, "_post", diag.smoke_post):
                answer = rag.answer_question(q, hits)
            row = dict(question=q, hybrid=True, top_k=14, generation_calls=0)
            diag.observe(row, store, model, monitor, False)
            assert row["final"] == (diag.asdict(answer) if answer else None)


def test_wrong_corpus(library: Path) -> None:
    (library / "station-001.txt").write_text("foreign")
    assert diag.run(False) == 1
    assert report(library)["status"] == "stopped:non_synthetic_document"


def test_failure_cleanup(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    leases = set(storage_lock._leases)
    def fail(*args: object) -> dict:
        raise ollama.OllamaError("private")
    monkeypatch.setattr(diag, "smoke_post", fail)
    previous = sys.getprofile()
    assert diag.run(False) == 1
    assert sys.getprofile() is previous and set(storage_lock._leases) == leases
    assert report(library)["status"] == "error:OllamaError"
    assert "private" not in str(report(library))


def test_guard(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "system_memory", lambda: dict(pressure_level=4, swapins=0, swapouts=0))
    monkeypatch.setattr(sys, "platform", "darwin")
    assert diag.run(True) == 1
    assert report(library)["status"] == "stopped:pressure_critical"
    assert not report(library)["scenarios"]
