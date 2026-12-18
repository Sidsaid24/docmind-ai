import json
from pathlib import Path

import pytest

pytest.importorskip("chromadb")
from docmind import embeddings, ollama, rag, search
from docmind.models import TextBlock
from tools import benchmark, benchmark_metrics as metrics, diagnose_named_entity as diag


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
    data = json.loads((folder / "diagnostics.json").read_text(encoding="utf-8"))
    rows = data["scenarios"]
    assert [r["case"] for r in rows] == list("ABCDEF")
    assert [r["outcome"] for r in rows] == ["correct"] * 2 + ["safe_refusal"] * 3 + ["correct"]
    assert all(r["generation_calls"] == 1 and r["validation_ms"] >= 0 for r in rows)
    assert all(diag.EXTRA not in r["available"] for r in rows[:4])
    assert diag.CONFLICT in rows[4]["context"] and diag.CONFLICT not in rows[5]["context"]
    assert rows[4]["consistency_checks"] == [False]
    assert rows[0]["final"]["sources"][0]["block"]["line"] == 2
    assert not (isolated.parent / "chroma").exists()
    assert json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["status"] == "completed"
    env = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    assert "tests/test_quality.py" in env["code"]["files"]


@pytest.mark.parametrize("case,raw,final,path,outcome", [
    ("A", "12 недель", "12 недель", diag.OTHER, "wrong_source"),
    ("B", "12 недель", None, diag.TARGET, "correct_value_rejected"),
    ("B", "16 недель", "16 недель", diag.TARGET, "wrong_acceptance"),
    ("B", "16 недель", None, diag.TARGET, "missing_or_wrong_generation"),
    ("E", "12 недель", None, diag.TARGET, "insufficient_context"),
])
def test_assess(case: str, raw: str, final: str | None, path: str, outcome: str) -> None:
    hit = search.SearchResult(path, "doc", "id", 2, 0, 9, TextBlock("12 недель", line=2), .9)
    row = dict(case=case, selected=None, context=["12 недель"], generation_calls=1,
               expanded=[diag.asdict(hit)], raw=json.dumps(dict(answer=raw, quotes=[raw])))
    row["expanded"][0]["path"] = diag.TARGET
    diag.assess(row, rag.Answer(final, (hit,)) if final else None)
    assert row["outcome"] == outcome and not row["passed"]


def test_stop(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(*args: object) -> None:
        raise KeyboardInterrupt
    monkeypatch.setattr(diag, "observe", stop)
    assert diag.run(False) == 1
    report, = isolated.glob("run-*/diagnostics.json")
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["status"] == "interrupted" and data["scenarios"][0]["outcome"] == "incomplete"
