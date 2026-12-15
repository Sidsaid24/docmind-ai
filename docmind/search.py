"""Поиск по активным версиям документов."""

from dataclasses import dataclass, replace

from .embeddings import Embedder
from .models import TextBlock
from .storage import ChromaStore, Metadata
from .lexical import bm25, fuse


@dataclass(frozen=True)
class SearchResult:
    path: str
    document_id: str
    chunk_id: str
    number: int
    start: int
    end: int
    block: TextBlock
    score: float


def _result(text: str, meta: Metadata, score: float) -> SearchResult:
    block = TextBlock(text, page=meta.get("page"), line=meta.get("line"),
                      paragraph=meta.get("paragraph"), table=meta.get("table"),
                      row=meta.get("row"))
    return SearchResult(
        meta["source"], meta["document_id"], meta["chunk_id"], meta["number"],
        meta["start"], meta["end"], block, score,
    )


def with_neighbors(hits: list[SearchResult], store: ChromaStore,
                   sources: list[str] | None = None) -> list[SearchResult]:
    """Номер чанка сквозной даже при пропуске пустых абзацев."""
    groups = []
    found = {}
    for hit in hits:
        if sources and hit.path not in sources:
            continue
        version = store.active.get(hit.path)
        if not version:
            continue
        found[f"{version}:{hit.number}"] = hit
        groups.append([f"{version}:{n}" for n in range(max(1, hit.number - 1), hit.number + 2)])
    ordered = dict.fromkeys(key for group in groups for key in group)
    missing = [key for key in ordered if key not in found]
    for key, text, meta in store.fetch(missing, sources):
        found[key] = _result(text, meta, 0.)
    return [found[key] for key in ordered if key in found]


def search_documents(
    query: str, store: ChromaStore, model: Embedder, top_k: int = 5,
    *, sources: list[str] | None = None, hybrid: bool = False, expand: bool = False,
) -> list[SearchResult]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Введите непустой запрос.")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("Укажите --top-k от 1 до 20.")
    if not store.active:
        return []
    limit = max(20, top_k * 2) if hybrid else top_k
    data = store.query(model.embed_query(query), limit, sources)
    found = {}
    for key, text, meta, distance in zip(
        data["ids"][0], data["documents"][0], data["metadatas"][0],
        data["distances"][0], strict=True,
    ):
        found[key] = _result(text, meta, max(-1., min(1., 1 - distance)))
    semantic = sorted(found, key=lambda key: (-found[key].score, key))
    if hybrid:
        lexical = bm25(query, lambda: store.scan(sources), limit)
        ranked = fuse(semantic, lexical, top_k)
        missing = [key for key, _ in ranked if key not in found]
        for key, text, meta in store.fetch(missing, sources):
            found[key] = _result(text, meta, 0.)
        hits = [replace(found[key], score=score) for key, score in ranked]
    else:
        hits = [found[key] for key in semantic]
    return with_neighbors(hits, store, sources) if expand else hits
