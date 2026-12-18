"""Шесть изолированных проверок качества. Только --real разрешает локальные модели."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from chromadb.errors import ChromaError

from docmind import grounding, identifiers, named, ollama, rag, search
from docmind.embeddings import Embedder, EmbeddingError
from docmind.indexing import index_document
from docmind.storage import ChromaStore
from tests.test_quality import CASES, corpus
from tools import benchmark
from tools.benchmark_bm25 import exclusive, provenance
from tools.benchmark_metrics import Metrics, Monitor, StopRun

QUESTION, _, TARGET, NUMBER, _ = CASES[3]
OTHER = "Вектор.txt"
EXTRA = "Дополнение.txt"
CONFLICT = "Продолжительность обучения на курсе «Орбита» — 18 недель."
MATRIX = [
    ("A", False, None), ("B", True, None),
    ("C", False, [OTHER]), ("D", True, [OTHER]),
    ("E", True, [TARGET, EXTRA]), ("F", True, [TARGET]),
]


class SmokeEncoder(benchmark.ArtificialEncoder):
    """Два единичных вектора для предсказуемого отбора строк о сроках."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [([1., 0.] if "продолжительность" in t.casefold() else [0., 1.])
                + [0.] * 382 for t in texts]


def environment(real: bool) -> dict:
    code = provenance()
    files = code["files"]
    for path in (Path(__file__), Path(__file__).parents[1] / "tests/test_quality.py"):
        files["/".join(path.parts[-2:])] = hashlib.sha256(path.read_bytes()).hexdigest()
    code["sha256"] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(options=dict(num_ctx=4096, num_predict=384, temperature=0), mode="real" if real else "smoke", code=code, python=sys.version,
                packages={p: benchmark.package_version(p) for p in
                          ("chromadb", "torch", "sentence-transformers", "python-docx")},
                encoder="multilingual-e5-small" if real else "SmokeEncoder", device="cpu",
                generator=ollama.DEFAULT_MODEL if real else "mock", input_limit=rag.INPUT_BYTES,
                top_k=3, swap_mib=512, reserve_mib=2048, matrix=MATRIX)


def correct_value(text: str) -> bool:
    # Эталон сценария, без повторного выполнения правил production-валидации.
    return (identifiers.measurements(text) == [("12", "недель")]
            and "вектор" not in text.casefold() and "banana" not in text.casefold())


def assess(row: dict, answer: rag.Answer | None) -> None:
    case = row["case"]
    expected = case in "ABF"
    raw = json.loads(row["raw"]) if row.get("raw") else {}
    text = raw.get("answer", "")
    values = identifiers.measurements(text)
    raw_ok = correct_value(text)
    if not text.strip():
        row["refusal_reason"] = "empty_model_answer" if raw else None
    elif not raw.get("quotes"):
        row["refusal_reason"] = "empty_quotes"
    elif False in row.get("consistency_checks", []):
        row["refusal_reason"] = "consistent_returned_false"
    row["raw_outcome"] = ("no_generation" if not raw else "empty" if not text.strip()
                          else "expected_value" if expected and raw_ok else "unexpected_answer")
    source_ok = bool(answer and len(answer.sources) == 1 and
                     (answer.sources[0].path, answer.sources[0].block.line, answer.sources[0].number)
                     == (TARGET, 2, NUMBER))
    fragments = row["context"]
    covered = {h["path"] for h in row["expanded"]
               if h["block"]["text"] in fragments and
               (h["number"] == 2 or h["path"] == EXTRA)}
    required = {"A": {TARGET}, "B": {TARGET}, "C": {OTHER}, "D": {OTHER},
                "E": {TARGET, EXTRA}, "F": {TARGET}}[case]
    scope_ok = all(not row["selected"] or h["path"] in row["selected"] for h in row["expanded"])
    ready = required <= covered and scope_ok and row["generation_calls"] == 1
    if not ready:
        outcome = "insufficient_context"
    elif answer:
        if not expected or not correct_value(answer.text):
            outcome = "wrong_acceptance"
        elif not source_ok:
            outcome = "wrong_source"
        else:
            outcome = "correct"
    elif not expected:
        outcome = "safe_refusal"
    else:
        outcome = "correct_value_rejected" if raw_ok else "missing_or_wrong_generation"
    row.update(expected="12 недель" if expected else "refusal", raw_answer=text,
               raw_quotes=raw.get("quotes"), raw_measurements=values,
               raw_value_match=raw_ok, raw_matches_task=raw_ok if expected else not text.strip(),
               decision="accepted" if answer else "no_answer", final=asdict(answer) if answer else None,
               final_measurements=identifiers.measurements(answer.text) if answer else [],
               source_match=source_ok if answer else None, covered=sorted(covered), scope_ok=scope_ok,
               outcome=outcome, passed=outcome in {"correct", "safe_refusal"})


def observe(row: dict, store: ChromaStore, model: Embedder, monitor: Monitor, real: bool) -> None:
    # Намеренно ошибочная попытка в C–E для проверки отказов валидатора.
    value = "16 недель" if row["case"] in "CD" else "12 недель"
    mock = None if real else dict(answer=value, quotes=[value])
    answer = trace_answer(row, store, model, monitor, mock)
    assess(row, answer)


def trace_answer(row: dict, store: ChromaStore, model: Embedder, monitor: Monitor,
                 mock: dict | None) -> rag.Answer | None:
    """Один поиск и один проход RAG. Без mock передаём запрос локальной Ollama."""
    real = mock is None
    q, scope = row["question"], row["selected"]
    start = perf_counter_ns()
    seeds = search.search_documents(q, store, model, row["top_k"], hybrid=row["hybrid"], sources=scope)
    hits = search.with_neighbors(seeds, store, scope)
    row.update(search_ms=(perf_counter_ns() - start) / 1e6, seeds=[asdict(h) for h in seeds],
               expanded=[asdict(h) for h in hits], names=sorted(named.names(q)),
               attribute=grounding.numeric_attribute(q), context=[], generation_calls=0,
               raw=None, generation_ms=None, validation_ms=None, refusal_reason=None)
    post, generate, consistent = ollama._post, ollama.generate, grounding.consistent
    returned = None
    row["consistency_checks"] = []

    def check_value(*args: object, **kwargs: object) -> bool:
        valid = consistent(*args, **kwargs)
        row["consistency_checks"].append(valid)
        return valid

    def request(endpoint: str, payload: dict, timeout: int = 90) -> dict:
        monitor.check()
        if endpoint == "show":
            return post(endpoint, payload, timeout) if real else {"model_info": {"mock": True}}
        if endpoint != "chat" or row["generation_calls"]:
            raise StopRun("unexpected_request")
        row["generation_calls"] += 1
        system, prompt = (m["content"] for m in payload["messages"])
        row.update(system=system, prompt=prompt, context=json.loads(prompt)["fragments"],
                   options=payload["options"], model=payload["model"])
        if real:
            result = post(endpoint, payload, timeout)
        else:
            result = {"message": {"content": json.dumps(mock, ensure_ascii=False)}}
        if isinstance(result.get("message"), dict):
            row["raw"] = result["message"].get("content")
        row["tokens"] = {key: result.get(key) for key in ("prompt_eval_count", "eval_count")}
        return result

    def timed_generate(*args: object, **kwargs: object) -> str:
        nonlocal returned
        begin = perf_counter_ns()
        try:
            return generate(*args, **kwargs)
        finally:
            returned = perf_counter_ns()
            row["generation_ms"] = (returned - begin) / 1e6

    monitor.check()
    with (patch.object(ollama, "_post", request), patch.object(ollama, "generate", timed_generate),
          patch.object(grounding, "consistent", check_value)):
        answer = rag.answer_question(q, hits)
        if returned is not None:
            row["validation_ms"] = (perf_counter_ns() - returned) / 1e6
    return answer


def run(real: bool) -> int:
    folder = benchmark.new_run()
    print(folder, flush=True)
    env = environment(real)
    monitor = Monitor(folder, 512, 2048, model=ollama.DEFAULT_MODEL if real else None)
    metrics = Metrics()
    rows = []
    status = "failed"
    try:
        with exclusive(folder), monitor.watch(), tempfile.TemporaryDirectory(dir=folder) as tmp:
            if real and monitor.samples[0]["swap_bytes"] is None:
                raise StopRun("swap_unavailable")
            if real:
                ollama.check_model()
            root = Path(tmp)
            paths = corpus(root)
            model = Embedder() if real else Embedder(SmokeEncoder())
            with closing(ChromaStore(root)) as store:
                monitor.stage = "index"
                for path in paths:
                    monitor.check()
                    index_document(path, store, model)
                for case, hybrid, scope in MATRIX:
                    monitor.check()
                    monitor.stage = metrics.phase = case
                    if case == "E":
                        path = root / EXTRA
                        path.write_text(CONFLICT, encoding="utf-8")
                        index_document(path, store, model)
                        monitor.check()
                    row = dict(case=case, question=QUESTION, hybrid=hybrid, selected=scope,
                               available=sorted(store.active), top_k=3, outcome="incomplete")
                    rows.append(row)
                    observe(row, store, model, monitor, real)
                    for key in ("search_ms", "generation_ms", "validation_ms"):
                        metrics.record(key, row[key])
                    metrics.record("passed", int(row["passed"]), "flag")
                    print(case, row["outcome"], flush=True)
                    monitor.check()
        monitor.check()
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    except StopRun as exc:
        status = "stopped:" + str(exc)
    except (OSError, ValueError, RuntimeError, ChromaError, EmbeddingError, ollama.OllamaError) as exc:
        status = "error:" + type(exc).__name__
    finally:
        with (folder / "diagnostics.json").open("x", encoding="utf-8") as file:
            json.dump(dict(status=status, scenarios=rows), file, ensure_ascii=False, indent=2)
        metrics.write(folder, env, monitor, status)
        print(status, flush=True)
    return int(status != "completed" or not all(row["passed"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--real", action="store_true")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.exit(run(parser.parse_args().real))
