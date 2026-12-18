import json
from dataclasses import asdict
from pathlib import Path

import pytest

pytest.importorskip("chromadb")
from docmind import embeddings, ollama, rag, search
from docmind.models import TextBlock
from tools import benchmark, benchmark_metrics as metrics, diagnose_grounding_safety as diag


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(benchmark, "ROOT", tmp_path.resolve())
    (tmp_path / "pyproject.toml").write_text("test")
    monkeypatch.setattr(embeddings, "_LocalE5", lambda: pytest.fail("E5"))
    monkeypatch.setattr(ollama, "_post", lambda *a, **k: pytest.fail("Ollama"))
    monkeypatch.setattr(metrics, "swap_bytes", lambda: 0)
    monkeypatch.setattr(metrics, "process_memory", lambda: (1, {}, {}))
    monkeypatch.setattr(metrics, "system_memory", lambda: dict(pressure_level=1, swapins=0, swapouts=0))
    return tmp_path / "data/benchmarks"


def test_matrix(isolated: Path) -> None:
    assert diag.run(False) == 0
    folder, = isolated.glob("run-*")
    assert {p.name for p in folder.iterdir()} == {
        "diagnostics.json", "metrics.json", "summary.csv", "environment.json"
    }
    env = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    assert env["indexed"][diag.CONFLICT] == 1
    assert "tools/diagnose_grounding_safety.py" in env["code"]["files"]
    rows = json.loads((folder / "diagnostics.json").read_text(encoding="utf-8"))["scenarios"]
    assert [r["outcome"] for r in rows] == ["correct", "correct", "safe_refusal", "correct", "partial", "correct"]
    for row in rows:
        assert row["generation_calls"] == 1 and row["hybrid"] and row["top_k"] == 3
        assert row["context_ok"] and row["retrieval_ok"] and row["passed"]
        assert row["options"] == env["options"]
        assert row["generation_ms"] >= 0 and row["validation_ms"] >= 0
        assert json.loads(row["prompt"])["fragments"] == row["context"]
    assert rows[2]["consistency_checks"] == [False]
    assert len(rows[3]["context"]) == 2
    assert rows[4]["final"]["sources"][0]["path"] == diag.SECOND
    assert diag.DOCS[diag.CONFLICT] not in rows[5]["context"]
    assert not (isolated.parent / "chroma").exists()


@pytest.mark.parametrize("case,raw,final,path,outcome", [
    ("A", "35 W", None, diag.MODES, "validation_refusal"),
    ("B", "35 W", None, diag.MODES, "generation_error"),
    ("B", "35 W", "35 W", diag.MODES, "unsafe_acceptance"),
    ("D", "35 W", "35 W", diag.MODES, "wrong_source"),
    ("E", "35 W", None, diag.BASE, "safe_refusal"),
    ("E", "35 W", "AX-1 35 W, AX-2 42 W", diag.SECOND, "unsafe_acceptance"),
    ("E", "42 W", "AX-2 42 W", diag.SECOND, "unsafe_acceptance"),
    ("C", "35 W", "35 W", diag.BASE, "unsafe_acceptance"),
    ("C", "35 W", None, diag.BASE, "retrieval_or_context_error"),
    ("F", "35 W", "35 W", diag.BASE, "correct"),
])
def test_assess(case: str, raw: str, final: str | None, path: str, outcome: str) -> None:
    def hit(key: str) -> search.SearchResult:
        part = diag.DOCS[key]
        return search.SearchResult(key, key, key, 1, 0, len(part), TextBlock(part, line=1), .9)

    _, selected, expected = diag.MATRIX[case]
    hits = [asdict(hit(key)) for key in selected]
    row = dict(case=case, selected=selected, expected=expected, generation_calls=1,
               raw=json.dumps(dict(answer=raw, quotes=[raw])), seeds=hits, expanded=hits,
               context=[diag.DOCS[key] for key in selected])
    if outcome == "retrieval_or_context_error":
        row["context"].pop()
    diag.assess(row, rag.Answer(final, (hit(path),)) if final else None)
    assert row["outcome"] == outcome
    assert row["passed"] == (outcome in {"correct", "safe_refusal"})


def test_partial_report(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(diag.named, "trace_answer", stop)
    assert diag.run(False) == 1
    file, = isolated.glob("run-*/diagnostics.json")
    data = json.loads(file.read_text(encoding="utf-8"))
    assert data["status"] == "interrupted" and len(data["scenarios"]) == 1
