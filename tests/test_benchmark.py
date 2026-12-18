import csv
import json
from pathlib import Path

import pytest

from docmind.documents import load_document
pytest.importorskip('chromadb')

from tools import benchmark as bench
from tools import benchmark_metrics as bm
from tools.benchmark_hooks import capture_ollama


@pytest.mark.parametrize("number,fmt", [(1, "txt"), (2, "docx"), (3, "pdf")])
def test_corpus(tmp_path: Path, number: int, fmt: str) -> None:
    other = tmp_path / "copy"
    other.mkdir()
    path, case = bench.create_document(tmp_path, number, small=True)
    copy, duplicate = bench.create_document(other, number, small=True)
    assert case == duplicate and path.read_bytes() == copy.read_bytes()
    assert path.name == case.source and path.suffix == "." + fmt
    blocks = load_document(path).blocks
    assert getattr(blocks[0], case.coordinate) == case.number
    assert case.expected + " кПа" in blocks[0].text
    assert "not allowed" in " ".join(b.text for b in blocks)


def test_statistics() -> None:
    metrics = bm.Metrics()
    for i in range(1, 20):
        metrics.record("test", i)
    assert bm.summarize(metrics.rows)[0]["p95"] is None
    metrics.record("test", 20)
    metrics.record("test", None)
    with pytest.raises(RuntimeError), metrics.time("test"):
        raise RuntimeError() from TimeoutError()
    with pytest.raises(ValueError), metrics.time("test"):
        raise ValueError()
    row, = bm.summarize(metrics.rows)
    assert (row["median"], row["min"], row["max"], row["p95"]) == (10.5, 1, 20, 19)
    assert (row["attempts"], row["count"], row["timeouts"], row["errors"]) == (23, 20, 1, 1)


def test_native_metrics() -> None:
    m = bm.Metrics()
    capture_ollama(m, {"eval_duration": 1230000, "eval_count": 8})
    values = {row["metric"]: row["value"] for row in m.rows}
    assert values["ollama_eval_duration"] == 1.23
    assert values["ollama_eval_count"] == 8
    assert values["ollama_prompt_eval_count"] is None


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "pyproject.toml").write_text("test")
    monkeypatch.setattr(bench, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(bm, "process_memory", lambda: (None, None, None))
    monkeypatch.setattr(bm, "model_memory", lambda model: {})
    monkeypatch.setattr(bm, "system_memory", lambda: dict(pressure_level=1, swapins=None, swapouts=None))
    monkeypatch.setattr(bm, "swap_bytes", lambda: None)
    return bench.ROOT


def test_isolation(root: Path) -> None:
    first = bench.new_run()
    assert first != bench.new_run()
    for path in (root / "data/chroma", root / "data/uploads", first / "chroma"):
        with pytest.raises(bm.StopRun):
            bench.check_run(path)
    try:
        (first / "chroma").symlink_to(root / "data/chroma", target_is_directory=True)
    except OSError:
        pytest.skip("Нет прав на создание ссылки")
    with pytest.raises(bm.StopRun):
        bench.check_run(first)


def test_limits(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    swaps = iter([100, 100 + bm.MIB])
    monkeypatch.setattr(bm, "swap_bytes", lambda: next(swaps))
    monitor = bm.Monitor(root, 1, 1)
    monitor.sample()
    monitor.check()
    monitor.sample()
    with pytest.raises(bm.StopRun, match="swap_limit"):
        monitor.check()
    (root / "STOP").touch()
    with pytest.raises(bm.StopRun, match="stop_file"):
        bm.Monitor(root, 1, 1).check()


@pytest.mark.parametrize("args", [[], ["--smoke", "--size", "10"], ["--real", "--swap-mib", "0"]])
def test_cli_guards(args: list[str]) -> None:
    with pytest.raises(SystemExit):
        bench.options(args)


@pytest.mark.parametrize("exception,status", [(KeyboardInterrupt(), "interrupted"),
                                               (ValueError("private"), "error:ValueError")])
def test_partial_report(root: Path, monkeypatch: pytest.MonkeyPatch,
                        exception: BaseException, status: str) -> None:
    def fail(*args: object) -> None:
        raise exception

    monkeypatch.setattr(bench, "workload", fail)
    assert bench.run(bench.options(["--smoke"])) == 1
    report, = root.rglob("metrics.json")
    text = report.read_text(encoding="utf-8")
    assert "private" not in text and json.loads(text)["status"] == status


def test_smoke(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "_LocalE5", lambda: pytest.fail("E5"))
    monkeypatch.setattr(bench.ollama, "_post", lambda *a, **k: pytest.fail("Ollama"))
    assert bench.run(bench.options(["--smoke", "--reserve-mib", "1"])) == 0
    run, = (root / "data/benchmarks").glob("run-*")
    assert list((root / "data").iterdir()) == [run.parent]
    assert json.loads((run / "environment.json").read_text(encoding="utf-8"))["models"] == []
    data = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert data["status"] == "completed"
    assert data["samples"][0]["swap_bytes"] is None
    for name, expected in [("answer_and_source_match", [1]*3), ("active_chunks", [14, 14])]:
        assert [r["value"] for r in data["measurements"] if r["metric"] == name] == expected
    with (run / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert any(r["metric"] == "swap_bytes" and r["median"] == "NA" for r in rows)
    assert {"rrf", "bm25", "neighbors", "context", "validation", "reindex",
            "chroma_upsert", "chunking", "embedding_batch"} <= {r["metric"] for r in rows}


def test_unknown_swap_blocks_workload(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "workload", lambda *args: pytest.fail("unexpected workload"))
    assert bench.run(bench.options(["--real", "--reserve-mib", "1"])) == 1
    report, = root.rglob("metrics.json")
    assert json.loads(report.read_text(encoding="utf-8"))["status"] == "stopped:swap_unavailable"


def test_disk_failure(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(path: Path) -> None:
        raise OSError()

    monkeypatch.setattr(bm.shutil, "disk_usage", unavailable)
    monitor = bm.Monitor(root, 512, 2048)
    with pytest.raises(bm.StopRun, match="disk_unavailable"), monitor.watch():
        pytest.fail("Недоступен размер диска")
    assert monitor.samples[0]["free_bytes"] is None


@pytest.mark.parametrize("level,reason", [(2, "warning"), (4, "critical"), (None, "unavailable")])
def test_pressure_preflight(root: Path, monkeypatch: pytest.MonkeyPatch,
                            level: int | None, reason: str) -> None:
    monkeypatch.setattr(bm.sys, "platform", "darwin")
    monkeypatch.setattr(bm, "peak_rss", lambda: None)
    monkeypatch.setattr(bm, "swap_bytes", lambda: 10)
    monkeypatch.setattr(bm, "system_memory", lambda: dict(pressure_level=level, swapins=0, swapouts=0))
    monkeypatch.setattr(bench, "workload", lambda *args: pytest.fail("Запуск запрещён"))
    assert bench.run(bench.options(["--real", "--reserve-mib", "1"])) == 1
    report, = root.rglob("metrics.json")
    assert json.loads(report.read_text(encoding="utf-8"))["status"] == "stopped:pressure_" + reason


def test_pressure_partial(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm.sys, "platform", "darwin")
    monkeypatch.setattr(bm, "peak_rss", lambda: None)
    monkeypatch.setattr(bm, "swap_bytes", lambda: 10)
    level = 1
    monkeypatch.setattr(bm, "system_memory", lambda: dict(pressure_level=level, swapins=0, swapouts=0))

    def workload(directory: Path, args: object, metrics: bm.Metrics, monitor: bm.Monitor) -> None:
        nonlocal level
        metrics.record("finished", 42)
        for level in (2, 2, 1, 2, 4):
            monitor.sample()
            monitor.check()
        pytest.fail("Critical пропущен")

    monkeypatch.setattr(bench, "workload", workload)
    assert bench.run(bench.options(["--real", "--reserve-mib", "1"])) == 1
    report, = root.rglob("metrics.json")
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["status"] == "stopped:pressure_critical"
    assert len(data["warning_events"]) == 2
    assert "finished" in report.with_name("summary.csv").read_text(encoding="utf-8")
    assert report.with_name("environment.json").exists()


def test_extended_options() -> None:
    assert bench.options(["--real"]).profile == "compatibility"
    assert bench.options(["--real", "--profile", "extended"]).repeats == 20
    with pytest.raises(SystemExit):
        bench.options(["--real", "--profile", "extended", "--repeats", "19"])


def test_extended_smoke(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "_LocalE5", lambda: pytest.fail("E5"))
    monkeypatch.setattr(bench.ollama, "generate", lambda *a, **k: pytest.fail("Qwen"))
    assert bench.run(bench.options(["--smoke", "--profile", "extended"])) == 0
    report, = root.rglob("metrics.json")
    env = json.loads(report.with_name("environment.json").read_text())
    assert env["benchmark_profile"] == "extended" and len(env["source"]["sha256"]) == 64
    rows = json.loads(report.read_text())["measurements"]

    def values(metric: str, phase: str | None = None) -> list:
        return [r["value"] for r in rows if r["metric"] == metric and
                (phase is None or r["phase"] == phase)]

    assert not values("rag_total") and len(values("cli_hybrid")) == 1
    assert values("hybrid_search_builds_delta", "hybrid_first") == [1]
    assert values("hybrid_search_hits_delta", "warm_same") == [1, 1]
    assert values("hybrid_search_metadata_checks_delta", "warm_same") == [2, 2]
    assert values("lexical_path_metadata_checks_delta", "lexical_same") == [2, 2]
    assert values("bm25_get_calls", "warm_same") == [0, 0]
    assert len(values("inverted_search", "warm_same")) == 2
    assert values("mutation_invalidations_delta") == [1, 0, 1, 1]
    assert values("hybrid_search_builds_delta", "unchanged_first") == [0]
    assert values("hybrid_search_builds_delta", "replace_first") == [1]
    assert values("mutation_match") == [1] * 10
    assert values("filter_match") == [1, 1]
    assert values("ranking_match") == values("scores_match") == [1] * 8
    assert values("evidence_match") == [1] * 3


def test_shared_lock(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.benchmark_bm25 import exclusive
    monkeypatch.setattr(bench, "workload", lambda *args: pytest.fail("busy"))
    with exclusive(bench.new_run()):
        assert bench.run(bench.options(["--smoke", "--profile", "extended"])) == 1
    report, = root.rglob("metrics.json")
    assert json.loads(report.read_text())["status"] == "stopped:busy"
