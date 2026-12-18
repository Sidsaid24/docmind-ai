"""Семь запросов к проверенной копии корпуса. Реальная генерация только с --real."""
import argparse
import csv
import json
import linecache
import os
import shutil
import sys
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from types import FrameType
from typing import Any
from unittest.mock import patch

from chromadb.errors import ChromaError

from docmind import identifiers, ollama, rag, search
from docmind.chunking import chunk_document
from docmind.documents import load_document
from docmind.embeddings import Embedder, EmbeddingError
from docmind.storage import ChromaStore
from tools import benchmark
from tools.benchmark_bm25 import exclusive, provenance
from tools.benchmark_corpus import create_document
from tools.benchmark_metrics import Monitor, StopRun, peak_rss
from tools.verify_release import manifest

SOURCE = benchmark.ROOT / "data/benchmarks/run-33wy1jsb"
QUESTIONS = (
    "Расскажи, какие станции ещё бывают и какое там давление",
    "Перечисли все станции RX-4001, RX-4002 и RX-4003 и укажи рабочее давление каждой станции",
    "Какое рабочее давление станций RX-4001 и RX-4003?",
)
MATRIX = [(i, hybrid, 5) for i in range(3) for hybrid in (False, True)] + [(2, True, 14)]


def copy_library(root: Path, monitor: Monitor) -> None:
    uploads = SOURCE / "data/uploads"
    expected = set()
    for i in range(1, 4):
        monitor.check()
        path, case = create_document(root, i, small=True)
        expected.add(case.source)
        for folder in (SOURCE, uploads):
            if (folder / case.source).read_bytes() != path.read_bytes():
                raise StopRun("non_synthetic_document")
    if set(p.name for p in uploads.iterdir()) != expected:
        raise StopRun("unexpected_uploads")
    db = SOURCE / "data/chroma"
    size = sum(p.stat().st_size for p in db.rglob("*") if p.is_file())
    if not (db / "chroma.sqlite3").is_file() or shutil.disk_usage(root).free < monitor.reserve + size:
        raise StopRun("missing_database_or_space")
    shutil.copytree(db, root / "chroma")


def verify(store: ChromaStore) -> None:
    """Не допускаем к логированию и модели посторонние строки или метаданные."""
    expected = {}
    for path in store.root.glob("station-*"):
        source = "uploads/" + path.name
        if source not in store.active:
            raise StopRun("missing_station")
        for c in chunk_document(load_document(path)):
            key = f"{store.active[source]}:{c.number}"
            expected[key] = search.SearchResult(source, c.document_id, c.chunk_id, c.number,
                                                c.start, c.end, c.source, 0.)
    actual = {k: search._result(text, meta, 0.) for k, text, meta in store.fetch(list(expected), None)}
    if (len(store.active) != 3 or len(expected) != 14 or actual != expected
            or store.collection.count() != len(expected)):
        raise StopRun("unexpected_collection")


def smoke_post(endpoint: str, payload: dict, timeout: int = 90) -> dict:
    if endpoint == "show":
        return {"model_info": {"synthetic": True}}
    q = json.loads(payload["messages"][1]["content"])["question"]
    # RAG-04: намеренная перестановка. RAG-03: неполная цитата.
    answer, quotes = [
        ("RX-4001 — 329 кПа, RX-4002 — 139 кПа", [
            "Рабочее давление станции RX-4001 составляет 139 кПа.",
            "Рабочее давление станции RX-4002 составляет 329 кПа."]),
        ("139 кПа, 329 кПа, 259 кПа", ["139 кПа", "329 кПа", "259 кПа"]),
        ("139 кПа и 259 кПа", ["139 кПа"]),
    ][QUESTIONS.index(q)]
    return {"message": {"content": json.dumps(dict(answer=answer, quotes=quotes), ensure_ascii=False)}}


def observe(row: dict, store: ChromaStore, model: Embedder, monitor: Monitor, real: bool) -> None:
    q = row["question"]
    codes = identifiers.identifiers(q)
    row.update(identifiers=sorted(codes), subject_terms=sorted(identifiers.subject_terms(q, codes)),
               generation_calls=0, raw=None, generation_ms=None, validation_ms=None)
    post = ollama._post if real else smoke_post

    def request(endpoint: str, payload: dict, timeout: int = 90) -> dict:
        monitor.check()
        if endpoint == "chat":
            if row["generation_calls"]:
                raise StopRun("second_generation")
            row["generation_calls"] += 1
            system, prompt = [m["content"] for m in payload["messages"]]
            row.update(system=system, prompt=prompt, schema=payload["format"], options=payload["options"],
                       prompt_bytes=len(prompt.encode()), input_bytes=len((system + prompt).encode()))
        result = post(endpoint, payload, timeout)
        if endpoint == "chat":
            message = result.get("message")
            if isinstance(message, dict):
                row["raw"] = message.get("content")
            row["tokens"] = [result.get("prompt_eval_count"), result.get("eval_count")]
        return result

    # Профилировщик получает реальные аргументы, локальные переменные и возвраты.
    # Храним ссылки только до выхода из текущего запроса.
    row["quote_links"] = []
    observed = {}
    marks = {}
    targets = {fn.__code__: fn.__name__ for fn in (
        search._search, search._rerank, search.with_neighbors, rag._context,
        ollama.generate, rag.answer_question, identifiers.supported_values)}

    def profile(frame: FrameType, event: str, value: Any) -> None:
        name = targets.get(frame.f_code)
        if name == "answer_question" and event == "c_call" and value.__name__ == "append":
            local = frame.f_locals
            if value.__self__ is local.get("evidence"):
                row["quote_links"].append(dict(quote=local["quote"], matches={
                    code: hit.chunk_id for code, hit in local["matches"].items()}))
        if not name or event not in ("call", "return"):
            return
        marks[name, event] = perf_counter_ns()
        if event == "return":
            observed[name] = (frame.f_locals.copy(), value, frame.f_lineno)

    previous = sys.getprofile()
    if previous is not None:
        raise StopRun("profiler_busy")
    monitor.check()
    with patch.object(ollama, "_post", request):
        sys.setprofile(profile)
        try:
            start = perf_counter_ns()
            hits = search.search_documents(q, store, model, row["top_k"], hybrid=row["hybrid"], expand=True)
            row["retrieval_ms"] = (perf_counter_ns() - start) / 1e6
            monitor.check()
            answer = rag.answer_question(q, hits)
        finally:
            sys.setprofile(previous)
            if ("generate", "return") in marks:
                row["generation_ms"] = (marks["generate", "return"] - marks["generate", "call"]) / 1e6

    state = observed["_search"][0]
    row.update(semantic=state.get("semantic"), bm25=state.get("lexical"), rrf=state.get("ranked"),
               candidates={k: asdict(h) for k, h in state["found"].items()},
               reranked=[asdict(h) for h in observed["_rerank"][1]] if "_rerank" in observed else None,
               seeds=[asdict(h) for h in observed["with_neighbors"][0]["hits"]],
               expanded=[asdict(h) for h in hits])
    local, _, line = observed["answer_question"]
    if ("generate", "return") in marks:
        row["validation_ms"] = (marks["answer_question", "return"] - marks["generate", "return"]) / 1e6
    row["context_bytes"] = len(json.dumps(json.loads(row["prompt"])["fragments"],
                                          ensure_ascii=False).encode()) if "prompt" in row else 0
    row["context"] = [(t, h.chunk_id) for t, h in local.get("used", [])]
    row["proofs"] = [(code, text, h.chunk_id) for code, text, h in local.get("proofs", [])]
    row["facts"] = {code: sorted(values) for code, values in local.get("facts", {}).items()}
    row["accepted_quotes"] = local.get("evidence", [])
    if "verified" in local:
        verified = local["verified"]
        row["verified"] = [asdict(f) for f in verified]
        row["facts"] = {f.entity: [(f.value, f.unit)] for f in verified}
        for q in local["quotes"]:
            links = {f.entity: f.source.chunk_id for f in verified if q.strip() in f.evidence}
            if links:
                row["accepted_quotes"].append(q)
                row["quote_links"].append(dict(quote=q, matches=links))
    row["last_matches"] = {k: h.chunk_id for k, h in local.get("matches", {}).items()}
    row["measurements"] = identifiers.measurements(local.get("text", ""))
    row["quote_measurements"] = [identifiers.measurements(t) for t in local.get("result", {}).get("quotes", [])
                                 if isinstance(t, str)]
    row["supported_values"] = observed["supported_values"][1] if "supported_values" in observed else None
    row["decision"] = "accepted" if answer else "rejected"
    row["observed_return"] = dict(file="docmind/rag.py", line=line,
                                  code=linecache.getline(rag.__file__, line).strip(),
                                  preceding=linecache.getline(rag.__file__, line-1).strip())
    row["final"] = asdict(answer) if answer else None


def write(folder: Path, env: dict, rows: list[dict], monitor: Monitor, status: str) -> None:
    data = dict(status=status, scenarios=rows, samples=monitor.samples, python_peak_rss=peak_rss())
    for name, obj in (("environment", env), ("diagnostics", data)):
        (folder / (name + ".json")).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = "case hybrid top_k decision input_bytes generation_calls retrieval_ms generation_ms validation_ms".split()
    with (folder / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [env["mode"] + " · " + status, "RAG-01: история диалога не передаётся, «ещё» неоднозначно.",
             "Принятие валидатором не подтверждает качество. Ранги в списках начинаются с 1."]
    for r in rows:
        mode = "Hybrid" if r["hybrid"] else "Semantic"
        line = r.get("observed_return", {}).get("line", "—")
        lines.append(f"{r['case']} {mode} K={r['top_k']} — {r['decision']} (rag.py:{line})")
    (folder / "summary.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


def run(real: bool) -> int:
    folder = benchmark.new_run()
    print(folder, flush=True)
    monitor = Monitor(folder, 512, 2048, model=ollama.DEFAULT_MODEL if real else None)
    env = dict(mode="real" if real else "smoke", source=SOURCE.name, code=provenance(),
               input_limit=rag.INPUT_BYTES, history=False, python=sys.version, swap_mib=512, reserve_mib=2048,
               encoder="multilingual-e5-small" if real else "ArtificialEncoder",
               generator=ollama.DEFAULT_MODEL if real else "smoke_post")
    rows = []
    status = "failed"
    try:
        with exclusive(folder), monitor.watch():
            if real and monitor.samples[0]["swap_bytes"] is None:
                raise StopRun("swap_unavailable")
            env["before"] = manifest(SOURCE)
            try:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    root = Path(tmp)
                    copy_library(root, monitor)
                    with closing(ChromaStore(root)) as store:
                        verify(store)
                        model = Embedder() if real else Embedder(benchmark.ArtificialEncoder())
                        for i, hybrid, k in MATRIX:
                            monitor.check()
                            monitor.stage = f"RAG-0{i+1}_{'hybrid' if hybrid else 'semantic'}_{k}"
                            row = dict(case=f"RAG-0{i+1}", question=QUESTIONS[i], hybrid=hybrid,
                                       top_k=k, decision="incomplete", start_ns=perf_counter_ns())
                            rows.append(row)
                            try:
                                observe(row, store, model, monitor, real)
                            finally:
                                row["end_ns"] = perf_counter_ns()
                                row["resources"] = monitor.samples[-1]
                            monitor.check()
            finally:
                env["after"] = manifest(SOURCE)
                if env["before"] != env["after"]:
                    raise StopRun("archive_changed")
        monitor.check()
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    except StopRun as exc:
        status = "stopped:" + str(exc)
    except (OSError, ValueError, RuntimeError, ChromaError, EmbeddingError, ollama.OllamaError) as exc:
        status = "error:" + type(exc).__name__
    finally:
        write(folder, env, rows, monitor, status)
    return int(status != "completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--real", action="store_true")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.exit(run(parser.parse_args().real))
