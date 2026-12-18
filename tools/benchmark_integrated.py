"""Сценарии интегрированного поиска. Только для свежего синтетического запуска."""
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from docmind import indexing, lexical, search
from docmind.embeddings import Embedder
from docmind.identifiers import identifiers
from docmind.storage import ChromaStore
from tools.benchmark_bm25 import counted_search
from tools.benchmark_corpus import Case
from tools.benchmark_hooks import observe, operation
from tools.benchmark_metrics import Metrics, Monitor, StopRun, disk_size


def evidence(case: Case, hits: list[search.SearchResult] | tuple[search.SearchResult, ...]) -> bool:
    return any(hit.path.endswith("/" + case.source)
               and getattr(hit.block, case.coordinate) == case.number
               and identifiers(case.question) <= identifiers(hit.block.text)
               and re.search(rf"\b{case.expected}\s*кПа\b", hit.block.text)
               for hit in hits)


def scenarios(cases: list[Case]) -> list[tuple[str, str, list[str] | None]]:
    keys = ["documents/" + case.source for case in cases]
    return [
        ("same", cases[0].question, None), ("different", cases[1].question, None),
        ("common", "станции", None), ("rare", "BX-001", None),
        ("identifier", "RX-4003", None), ("absent", "несуществующийтермин", None),
        ("one", cases[0].question, keys[:1]), ("multiple", cases[1].question, keys[:2]),
    ]


def extended(cases: list[Case], store: ChromaStore, model: Embedder, metrics: Metrics,
             monitor: Monitor, repeats: int, top_k: int) -> None:
    limit = max(20, top_k * 2)
    order = scenarios(cases)
    metrics.phase = monitor.stage = "hybrid_first"
    with operation(metrics, store, "hybrid_search"):
        search.search_documents(cases[0].question, store, model, top_k, hybrid=True)
    for _ in range(repeats):
        for label, query, scope in order:
            monitor.check()
            metrics.phase = monitor.stage = "warm_" + label
            for hybrid in (True, False):
                name = "hybrid_search" if hybrid else "semantic_search"
                with operation(metrics, store, name):
                    search.search_documents(query, store, model, top_k, sources=scope, hybrid=hybrid)
            # Самостоятельный вызов включает обе проверки снимка. Не смешиваем с hybrid.
            metrics.phase = "lexical_" + label
            with operation(metrics, store, "lexical_path"):
                store.lexical_search(query, limit, scope)

    # Контроль вне измеряемых серий. Reference сканирует корпус заново.
    for label, query, scope in order:
        monitor.check()
        metrics.phase = monitor.stage = "quality_" + label

        def reader() -> Iterator[tuple[str, str]]:
            for i, row in enumerate(store.scan(scope)):
                if i % 128 == 0:
                    monitor.check()
                yield row

        reference = counted_search(lexical, lexical.bm25, query, reader, limit)
        keys = store.lexical_search(query, limit, scope)
        metrics.record("ranking_match", int(reference["keys"] == keys), "flag")
        index = store.lexical.index
        match = None
        if index is not None and store.lexical.stats.algorithm == "inverted":
            hits = index.search(query, limit, store._versions(scope) if scope else None).hits
            match = int([k for k, _ in hits] == keys and len(hits) == len(reference["scores"])
                        and all(math.isclose(score, ref, rel_tol=1e-12, abs_tol=0)
                                for (_, score), ref in zip(hits, reference["scores"])))
        metrics.record("scores_match", match, "flag")
        results = search.search_documents(query, store, model, top_k, sources=scope, hybrid=True)
        if scope:
            metrics.record("filter_match", int(bool(results) and all(h.path in scope for h in results)), "flag")
    for case in cases[:3]:
        monitor.check()
        metrics.phase = monitor.stage = "quality_control"
        hits = search.search_documents(case.question, store, model, top_k, hybrid=True)
        metrics.record("evidence_match", int(evidence(case, hits)), "flag")


def mutations(directory: Path, model: Embedder, metrics: Metrics, monitor: Monitor, top_k: int) -> None:
    root = directory / "mutations"
    root.mkdir()
    with closing(ChromaStore(root)) as store, observe(metrics, monitor, store, model):
        base = root / "base.txt"
        base.write_text("Рабочее давление станции RX-9000 составляет 100 кПа.", encoding="utf-8")
        indexing.index_document(base, store, model)
        path = root / "extra.txt"
        for action, value in (("initial", None), ("add", 139), ("unchanged", 139),
                              ("replace", 155), ("remove", None)):
            monitor.check()
            metrics.phase = monitor.stage = "mutation_" + action
            if value and action != "unchanged":
                path.write_text(f"Рабочее давление станции RX-9001 составляет {value} кПа.", encoding="utf-8")
            if action != "initial":
                with operation(metrics, store, "mutation"):
                    if action == "remove":
                        store.remove(path.name)
                    else:
                        indexing.index_document(path, store, model)
            for phase in ("first", "repeat"):
                monitor.check()
                metrics.phase = monitor.stage = action + "_" + phase
                with operation(metrics, store, "hybrid_search"):
                    hits = search.search_documents("Рабочее давление RX-9001", store, model, top_k, hybrid=True)
                values = [h.block.text for h in hits if h.path == path.name]
                ok = (len(values) == 1 and f"{value} кПа" in values[0]) if value else not values
                metrics.record("mutation_match", int(ok), "flag")


def cold_cli(directory: Path, question: str, top_k: int, metrics: Metrics,
             monitor: Monitor, smoke: bool) -> None:
    """Новый процесс CLI с собственной копией закрытой базы и отдельным cwd."""
    monitor.check()
    size, _ = disk_size(directory / "chroma")
    if size is None or shutil.disk_usage(directory).free < size + monitor.reserve:
        raise StopRun("disk_reserve")
    cwd = directory / "cli"
    cwd.mkdir()
    shutil.copytree(directory / "chroma", cwd / "data/chroma")
    args = ["-m", "docmind"]
    if smoke:
        args = ["-c", "import runpy,docmind.embeddings as e; "
                "from tools.benchmark import ArtificialEncoder; e._LocalE5=ArtificialEncoder; "
                "runpy.run_module('docmind',run_name='__main__')"]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    metrics.phase = monitor.stage = "cold_cli"
    monitor.check()
    with metrics.time("cli_hybrid"):
        with subprocess.Popen([sys.executable, "-B", *args, "search", question, "--mode", "hybrid",
                               "--top-k", str(top_k)], cwd=cwd, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as child:
            try:
                while child.poll() is None:
                    monitor.check()
                    try:
                        child.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        continue
                if child.returncode:
                    raise RuntimeError("CLI search failed")
            finally:
                if child.poll() is None:
                    child.terminate()
