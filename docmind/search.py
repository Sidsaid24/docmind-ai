"""Поиск по активным версиям документов."""

from dataclasses import dataclass

from .embeddings import Embedder
from .models import TextBlock
from .storage import ChromaStore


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


def search_documents(
    query: str, store: ChromaStore, model: Embedder, top_k: int = 5,
    *, sources: list[str] | None = None,
) -> list[SearchResult]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Введите непустой запрос.")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("Укажите --top-k от 1 до 20.")
    if not store.active:
        return []
    data = store.query(model.embed_query(query), top_k, sources)
    hits = []
    for text, meta, distance in zip(
        data["documents"][0], data["metadatas"][0], data["distances"][0], strict=True,
    ):
        block = TextBlock(text, page=meta.get("page"), line=meta.get("line"),
                          paragraph=meta.get("paragraph"), table=meta.get("table"),
                          row=meta.get("row"))
        hits.append(SearchResult(
            meta["source"], meta["document_id"], meta["chunk_id"], meta["number"],
            meta["start"], meta["end"], block, max(-1.0, min(1.0, 1 - distance)),
        ))
    return hits
