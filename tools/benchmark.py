"""Изолированные измерения DocMind. Запуск из корня: python -m tools.benchmark --smoke."""

import argparse
import gc
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from contextlib import closing, nullcontext
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest.mock import patch

from chromadb.errors import ChromaError

from docmind import __version__, indexing, ollama, rag, search
from docmind.documents import DocumentError
from docmind.embeddings import DIMENSION, Embedder, EmbeddingError, _LocalE5
from docmind.storage import ChromaStore
from tools.benchmark_corpus import SEED, SIZES, Case, create_document
from tools.benchmark_hooks import observe, operation
from tools.benchmark_metrics import Metrics, Monitor, StopRun, disk_size

ROOT = Path(__file__).resolve().parents[1]


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def new_run() -> Path:
    base = ROOT
    for part in ("data", "benchmarks"):
        base = base / part
        if base.is_symlink() or base.is_junction():
            raise StopRun("unsafe_path")
        base.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=base))


def check_run(directory: Path) -> None:
    base = ROOT / "data" / "benchmarks"
    if (directory.parent != base or not directory.name.startswith("run-")
            or directory.resolve() != directory
            or any(p.is_symlink() or p.is_junction() for p in (base.parent, base, directory,
                                                               directory / "chroma",
                                                               directory / "documents"))):
        raise StopRun("unsafe_path")


class ArtificialEncoder:
    """Простой числовой признак станции. Не предназначен для оценки качества E5."""
    max_seq_length = 512

    def token_count(self, text: str) -> int:
        return len(text.split())

    def encode(self, texts: list[str]) -> list[list[float]]:
        rows = []
        for text in texts:
            match = re.search(r"RX-(\d+)", text)
            row = [0.] * DIMENSION
            relevant = match and ("давление" in text.lower())
            row[int(match[1]) % (DIMENSION - 1) if relevant else -1] = 1.
            rows.append(row)
        return rows


def fake_post(endpoint: str, payload: dict, timeout: int = 90) -> dict:
    if endpoint == "show":
        return {"model_info": {"synthetic": True}}
    data = json.loads(payload["messages"][1]["content"])
    station = re.search(r"RX-\d+", data["question"])[0]
    quote = next((t.splitlines()[0] for t in data["fragments"]
                  if station in t and "Рабочее давление" in t), "")
    value = re.search(r"(\d+) кПа", quote)
    reply = {"answer": value[0] if value else "", "quotes": [quote] if value else []}
    return {"message": {"content": json.dumps(reply)}}


def measure_disk(directory: Path, metrics: Metrics) -> None:
    check_run(directory)
    logical, physical = disk_size(directory / "chroma")
    metrics.record("index_logical", logical, "bytes")
    metrics.record("index_allocated", physical, "bytes")


def queries(cases: list[Case], store: ChromaStore, model: Embedder,
            metrics: Metrics, monitor: Monitor, repeats: int, top_k: int) -> None:
    from tools.benchmark_integrated import evidence
    from docmind.identifiers import identifiers

    for i in range(repeats + 1):
        case = cases[i % len(cases)]
        metrics.phase = "first" if i == 0 else "warm"
        for hybrid in ((False, True) if i % 2 == 0 else (True, False)):
            monitor.check()
            mode = "hybrid" if hybrid else "semantic"
            monitor.stage = mode
            with operation(metrics, store, mode + "_search"):
                hits = search.search_documents(case.question, store, model, top_k, hybrid=hybrid)
            metrics.record(mode + "_evidence", int(evidence(case, hits)), "flag")
            metrics.record(mode + "_hit", int(any(h.path.endswith("/" + case.source)
                           and getattr(h.block, case.coordinate) == case.number for h in hits)), "flag")
        metrics.phase = "rag_" + metrics.phase
        monitor.stage = "rag"
        monitor.check()
        with metrics.time("rag_total"):
            with operation(metrics, store, "retrieval"):
                hits = search.search_documents(case.question, store, model, top_k, hybrid=True, expand=True)
            result = rag.answer_question(case.question, hits)
        ok = (result is not None and case.expected in re.findall(r"\d+", result.text)
              and any(h.path.endswith("/" + case.source) and
                      getattr(h.block, case.coordinate) == case.number for h in result.sources))
        metrics.record("answer_and_source_match", int(ok), "flag")
        metrics.record("answer_evidence", int(result is not None and evidence(case, result.sources)), "flag")
        metrics.record("answer_value_unit", int(result is not None and
                       bool(re.search(rf"\b{case.expected}\s*кПа\b", result.text))), "flag")
        metrics.record("answer_no_foreign_id", int(result is not None and
                       identifiers(result.text) <= identifiers(case.question)), "flag")


def workload(directory: Path, args: argparse.Namespace, metrics: Metrics, monitor: Monitor) -> None:
    check_run(directory)
    startup_repeats = 2 if args.profile == "extended" else args.repeats
    if any(directory.iterdir()):
        raise StopRun("nonempty_run")
    for i in range(startup_repeats + 1):
        monitor.check()
        metrics.phase = "cold" if not i else "repeat_process"
        with metrics.time("cli_startup"):
            subprocess.run([sys.executable, "-B", "-m", "docmind"], check=True, timeout=30,
                           cwd=directory, env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    monitor.stage = "corpus"
    documents = directory / "documents"
    documents.mkdir()
    paths, cases = [], []
    for i in range(1, args.size + 1):
        monitor.check()
        path, case = create_document(documents, i, small=args.smoke)
        paths.append(path)
        cases.append(case)

    monitor.stage = "model"
    monitor.check()
    metrics.phase = "cold"
    if args.smoke:
        metrics.record("e5_load", None)
        model = Embedder(ArtificialEncoder())
    else:
        with metrics.time("e5_load"):
            model = Embedder(_LocalE5())
    for i in range(startup_repeats + 1):
        monitor.check()
        metrics.phase = "first" if not i else "warm"
        with metrics.time("query_embedding"):
            model.embed_query(cases[0].question)

    check_run(directory)
    monitor.stage = "chroma"
    metrics.phase = "cold"
    with metrics.time("store_open"):
        store = ChromaStore(directory)
    with closing(store), observe(metrics, monitor, store, model):
        measure_disk(directory, metrics)
        for repeat in (False, True):
            monitor.stage = "reindex" if repeat else "index"
            seen = set()
            for path in paths:
                monitor.check()
                check_run(directory)
                if path.is_symlink() or path.resolve().parent != documents:
                    raise StopRun("unsafe_path")
                metrics.phase = ("repeat" if repeat else ("warm" if path.suffix in seen else "first")) + path.suffix
                seen.add(path.suffix)
                with metrics.time(monitor.stage):
                    written = indexing.index_document(path, store, model)
                    if repeat != (written == 0):
                        raise ValueError("Нарушена повторяемость индексации.")
            metrics.phase = monitor.stage
            metrics.record("active_chunks", store.count(), "chunks")
            measure_disk(directory, metrics)
    monitor.check()
    check_run(directory)
    metrics.phase = "reopen"
    with metrics.time("store_open"):
        store = ChromaStore(directory)
    with closing(store), observe(metrics, monitor, store, model):
        if len(store.active) != args.size:
            raise ValueError("Не все документы сохранились.")
        if args.profile == "extended":
            from tools.benchmark_integrated import extended, mutations
            extended(cases, store, model, metrics, monitor, args.repeats, args.top_k)
        else:
            queries(cases, store, model, metrics, monitor, args.repeats, args.top_k)
    if args.profile == "extended":
        monitor.check()
        mutations(directory, model, metrics, monitor, args.top_k)
    metrics.phase = "closed"
    measure_disk(directory, metrics)


def run(args: argparse.Namespace) -> int:
    from tools.benchmark_bm25 import exclusive, provenance
    from tools.benchmark_integrated import cold_cli
    directory = new_run()
    print(f"Каталог {directory.relative_to(ROOT)}", flush=True)
    monitor = Monitor(directory, args.swap_mib, args.reserve_mib,
                      model=None if args.smoke else ollama.DEFAULT_MODEL)
    metrics = Metrics()
    environment = dict(
        python=platform.python_version(), os=platform.system(), release=platform.release(),
        machine=platform.machine(), docmind=__version__, seed=SEED, profile=vars(args),
        packages={n: package_version(n) for n in ("chromadb", "pypdf", "python-docx", "torch",
                                         "sentence-transformers", "transformers", "numpy")},
        models=[] if args.smoke else ["multilingual-e5-small"] +
        ([ollama.DEFAULT_MODEL] if args.profile == "compatibility" else []),
        source=provenance(), benchmark_profile=args.profile,
        parameters=dict(page_size=128, chunk_size=indexing.DEFAULT_SIZE, overlap=indexing.DEFAULT_OVERLAP,
                        device="cpu", num_ctx=4096, num_predict=384, temperature=0),
        order=("same different common rare identifier absent one multiple".split()
               if args.profile == "extended" else [i % args.size + 1 for i in range(args.repeats + 1)]),
    )
    status = "failed"
    try:
        stub = patch.object(ollama, "_post", fake_post) if args.smoke else nullcontext()
        with exclusive(directory), monitor.watch(), stub:
            if monitor.samples[0]["swap_bytes"] is None:
                print("Подкачка недоступна для измерения.", file=sys.stderr)
                if not args.smoke and not args.allow_unknown_swap:
                    raise StopRun("swap_unavailable")
            workload(directory, args, metrics, monitor)
            if args.profile == "extended":
                # Родитель уже вышел из workload и не держит Embedder.
                gc.collect()
                check_run(directory)
                cold_cli(directory, "Какое рабочее давление у станции RX-4001?",
                         args.top_k, metrics, monitor, args.smoke)
        monitor.check()
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    except StopRun as exc:
        status = "stopped:" + str(exc)
        if str(exc).startswith("pressure_"):
            level = {"pressure_warning": "Warning", "pressure_critical": "Critical",
                     "pressure_unavailable": "не удалось определить"}[str(exc)]
            action = "Запуск отложен" if not monitor.thread.ident else "Измерение остановлено"
            print(f"{action}. Memory Pressure — {level}. Для запуска требуется Normal.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ChromaError,
            DocumentError, EmbeddingError, ollama.OllamaError, MemoryError) as exc:
        status = "error:" + type(exc).__name__
    finally:
        check_run(directory)
        metrics.write(directory, environment, monitor, status)
    print(status, monitor.stage)
    return 0 if status == "completed" else 1


def options(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true", help="Три малых файла без E5 и Ollama")
    modes.add_argument("--real", action="store_true", help="Настоящие локальные E5 и Qwen")
    parser.add_argument("--profile", choices=("compatibility", "extended"), default="compatibility")
    parser.add_argument("--size", type=int, choices=SIZES, default=3)
    parser.add_argument("--repeats", type=int, help="Повторы после первого запроса")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--swap-mib", type=int, default=512)
    parser.add_argument("--reserve-mib", type=int, default=2048)
    parser.add_argument("--allow-unknown-swap", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats is None:
        args.repeats = 20 if args.real and args.profile == "extended" else 2
    if args.real and args.profile == "extended" and args.repeats < 20:
        parser.error("Для extended требуется не менее 20 прогретых наблюдений.")
    if args.smoke and (args.size != 3 or args.repeats > 2):
        parser.error("Smoke допускает только 3 файла и до двух повторов.")
    if not 1 <= args.repeats <= 100 or not 1 <= args.top_k <= 20:
        parser.error("Допустимы 1–100 повторов и Top-K от 1 до 20.")
    if args.swap_mib < 1 or args.reserve_mib < 1:
        parser.error("Пороги в МиБ должны быть положительными.")
    return args


if __name__ == "__main__":
    try:
        sys.exit(run(options()))
    except (StopRun, OSError) as exc:
        sys.exit(f"Проверьте место, права и ссылки в data/benchmarks/ ({type(exc).__name__}).")
