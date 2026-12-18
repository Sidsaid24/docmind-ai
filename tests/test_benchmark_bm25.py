import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("chromadb")
from docmind import lexical, ollama, embeddings
from tools import benchmark_bm25 as bm
from tools import benchmark_metrics as metrics


def fake_store(rows: list[tuple[str, str]]) -> Mock:
    def get(**kwargs: object) -> dict:
        index, size = kwargs["offset"], kwargs["limit"]
        page = rows[index:index+size]
        return dict(ids=[k for k, _ in page], documents=[t for _, t in page])

    store = Mock()
    store.collection.get.side_effect = get
    return store


@pytest.mark.parametrize("query,passes", [("и в", 0), ("нет", 1), ("ёж", 2), ("RX-32", 2)])
@pytest.mark.parametrize("size", [128, 256, 512, 1024])
def test_profile(query: str, passes: int, size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm, "enough_memory", lambda m: True)
    rows = [(str(i), f"Ёж RX-{i} ёж") for i in range(256)]
    store = fake_store(rows)
    expected = lexical.bm25(query, lambda: iter(rows), 20)
    old = lexical.lexical_terms
    keys, row = bm.profile_query(store, ["v"], size, query, Mock())
    assert keys == expected and lexical.lexical_terms is old
    assert row["passes"] == passes
    assert row["get_calls"] == store.collection.get.call_count == passes * (len(rows)//size + 1)
    assert row["chunks"] == passes * len(rows) and row["lexical_calls"] == 2 + row["chunks"]
    assert [p["offset"] for p in row["pages"]] == list(range(0, 257, size)) * passes
    own = row["exclusive_ns"]
    assert sum(own.values()) == row["total_ns"] and min(own.values()) >= 0
    assert sum(row["pass_ns"]) + sum(t for k, t in own.items() if k.startswith("0_")) == row["total_ns"]
    assert sum(p["ns"] for p in row["pages"]) == sum(t for k, t in own.items() if k.endswith("_read"))
    if passes == 2:
        assert {"1_idf", "1_df", "2_tf", "2_score", "2_select"} <= own.keys()
    else:
        assert "1_idf" not in own


def test_corpus() -> None:
    stats = bm.corpus_stats([("a", "Ёж ёж ЁЖ"), ("b", "еж 1,25")])
    assert (stats["chunks"], stats["tokens"], stats["pairs"], stats["vocabulary"]) == (2, 5, 3, 2)
    assert stats["avg_length"] == 2.5 and stats["max_length"] == 3
    assert stats["tf_histogram"] == {4: 1, 1: 1} and stats["df_histogram"] == {1: 1, 2: 1}
    assert stats["estimated_arrays_bytes"] == 52 and stats["estimated_python_bytes"] > 0


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(bm.benchmark, "ROOT", tmp_path.resolve())
    (tmp_path / "pyproject.toml").write_text("test")
    monkeypatch.setattr(metrics, "swap_bytes", lambda: 0)
    monkeypatch.setattr(metrics, "system_memory", lambda: dict(pressure_level=1, swapins=0, swapouts=0))
    monkeypatch.setattr(metrics, "process_memory", lambda: (1, {}, {}))
    monkeypatch.setattr(embeddings, "_LocalE5", lambda: pytest.fail("E5"))
    monkeypatch.setattr(ollama, "_post", lambda *a, **k: pytest.fail("Ollama"))
    monkeypatch.setattr(metrics, "model_memory", lambda *a: pytest.fail("API"))
    return tmp_path / "data/benchmarks"


def test_smoke(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm, "enough_memory", lambda m: False)
    assert bm.run(bm.options(["--smoke", "--pages", "128", "1024"])) == 0
    run, = root.glob("run-*")
    assert json.loads((run / "environment.json").read_text())["skipped_pages"] == [1024]
    assert json.loads((run / "corpus.json").read_text())["chunks"] == 14
    rows = [json.loads(s) for s in (run / "queries.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and all(row["same_ranking"] for row in rows)


def test_copy_only(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = root / bm.RUNS[3]
    (source / "documents").mkdir(parents=True)
    (source / "chroma").mkdir()
    (source / "chroma/sample").write_bytes(b"synthetic")
    (source / "environment.json").write_text(json.dumps(dict(profile=dict(real=True, size=3), seed=42)))
    for i in range(1, 4):
        bm.create_document(source / "documents", i, small=False)

    def contents() -> dict:
        return {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}

    before = contents()
    def open_copy(directory: Path) -> None:
        assert directory != source
        (directory / "chroma/sample").write_bytes(b"local")
        raise ValueError("private")

    monkeypatch.setattr(bm, "ChromaStore", open_copy)
    assert bm.run(bm.options(["--size", "3"])) == 1
    assert contents() == before
    report, = root.glob("run-*/metrics.json")
    assert json.loads(report.read_text())["status"] == "error:ValueError"
    assert "private" not in report.read_text()


@pytest.mark.parametrize("error,status", [(KeyboardInterrupt(), "interrupted"),
                                         (bm.StopRun("swap_limit"), "stopped:swap_limit")])
def test_partial(root: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, status: str) -> None:
    old = lexical.tokens
    def abort(*args: object) -> None:
        raise error

    monkeypatch.setattr(bm, "scan", abort)
    assert bm.run(bm.options(["--smoke"])) == 1
    report, = root.glob("run-*/metrics.json")
    assert json.loads(report.read_text())["status"] == status
    assert report.with_name("summary.csv").exists() and lexical.tokens is old


def test_stop_file(tmp_path: Path) -> None:
    (tmp_path / "STOP").touch()
    old = lexical.tokens
    with pytest.raises(bm.StopRun, match="stop_file"):
        bm.profile_query(fake_store([]), ["v"], 128, "query", bm.Monitor(tmp_path, 512, 2048))
    assert lexical.tokens is old


def test_lock(tmp_path: Path) -> None:
    with bm.exclusive(tmp_path / "a"), pytest.raises(bm.StopRun, match="busy"), bm.exclusive(tmp_path / "b"):
        pytest.fail("concurrent")


def test_mac_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    monitor = Mock(samples=[dict(swap_delta_bytes=0)])
    monkeypatch.setattr(bm.sys, "platform", "darwin")
    monkeypatch.setattr(bm, "system_memory", lambda: dict(pressure_level=1))
    for raw, ok in [(None, False), ("page size of 16384\nPages free: 1.", False),
                    ("page size of 16384\nPages free: 20000.", True)]:
        monkeypatch.setattr(bm, "_command", lambda *args: raw)
        assert bm.enough_memory(monitor) is ok
    monitor.samples[-1]["swap_delta_bytes"] = 1
    assert not bm.enough_memory(monitor)


def test_partial_after_query(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = bm.record

    def stop_after_first(metrics: bm.Metrics, row: dict) -> None:
        original(metrics, row)
        raise bm.StopRun("stop_file")

    monkeypatch.setattr(bm, "record", stop_after_first)
    assert bm.run(bm.options(["--smoke"])) == 1
    directory, = root.glob("run-*")
    assert json.loads((directory / "queries.jsonl").read_text())["same_ranking"]
    data = json.loads((directory / "metrics.json").read_text())
    assert data["status"] == "stopped:stop_file"
    assert any(r["metric"] == "bm25_profile" for r in data["summary"])


def test_compare_smoke(root: Path) -> None:
    assert bm.run(bm.options(["--smoke", "--compare"])) == 0
    run, = root.glob("run-*")
    rows = [json.loads(s) for s in (run / "comparison.jsonl").read_text().splitlines()]
    assert len(rows) == 24 and not (run / "queries.jsonl").exists()
    assert all(row["same_scores"] and row["same_ranking"] for row in rows)
    for row in rows:
        passes = 2 if row["algorithm"] == "reference" and row["keys"] else 1
        assert row["passes"] == row["get_calls"] == passes
        assert row["lexical_calls"] == row["chunks"] + 2
        assert row["latency_ms"] >= 0
        if row["versions"] == 3:
            assert row["chunks"] == passes * 14
    assert {row["versions"] for row in rows} == {1, 2, 3}


def test_subset_scores(root: Path) -> None:
    from contextlib import closing
    from docmind import lexical_single

    root.mkdir(parents=True)
    model = bm.Embedder(bm.benchmark.ArtificialEncoder())
    with closing(bm.ChromaStore(root)) as store:
        for i, body in enumerate(("ток ток\nвода", "вода вода вода вода\nток", "ток " * 100)):
            path = root / f"{i}.txt"
            path.write_text(body, encoding="utf-8")
            bm.indexing.index_document(path, store, model)
        first_scores = []
        for scope in (["0.txt"], ["0.txt", "1.txt"], None):
            def reader() -> Iterator[tuple[str, str]]:
                return store.scan(scope)

            ref = bm.counted_search(lexical, lexical.bm25, "ток", reader, 20)
            new = bm.counted_search(lexical_single, lexical_single.bm25_single_pass, "ток", reader, 20)
            assert ref["keys"] == new["keys"]
            assert ref["scores"] == pytest.approx(new["scores"], rel=1e-12, abs=0)
            assert ref["passes"] == 2 and new["passes"] == 1
            first_scores.append(dict(zip(new["keys"], new["scores"]))[store.active["0.txt"] + ":1"])
        assert len(set(first_scores)) == 3


def test_index_smoke(root: Path) -> None:
    assert bm.run(bm.options(["--smoke", "--compare-index"])) == 0
    run, = root.glob("run-*")
    rows = [json.loads(s) for s in (run / "index_comparison.jsonl").read_text().splitlines()]
    assert len(rows) == 48 and all(r["same_scores"] and r["same_ranking"] for r in rows)
    assert {r["algorithm"] for r in rows} == {"reference", "single_pass", "inverted"}
    for row in rows:
        if row["algorithm"] == "inverted":
            assert row["passes"] == row["get_calls"] == row["chunk_tokenizations"] == 0
            assert row["lexical_calls"] == 1
            assert row["postings_read"] > 0 or not row["keys"]
    data = json.loads((run / "metrics.json").read_text())
    build = {r["metric"]: r["value"] for r in data["measurements"] if r["phase"] == "inverted_build_128"}
    assert build["passes"] == build["get_calls"] == 1
    assert build["chunks"] == build["chunk_tokenizations"] == 14
    assert build["structure_bytes"] > 0 and build["temporary_bytes"] > 0
