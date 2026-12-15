"""Локальная коллекция ChromaDB с активной версией каждого источника."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import batched
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.api.types import GetResult, Metadata, QueryResult

from .embeddings import DIMENSION, EmbeddedChunk, Vector

SCHEMA = {"model": "multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3",
          "dimension": DIMENSION, "schema": 1}


def _metadata(item: EmbeddedChunk, key: str, version: str) -> Metadata:
    chunk = item.chunk
    fields: Metadata = {
        "source": key, "version": version, "filename": chunk.filename,
        "format": Path(key).suffix[1:].lower(), "document_id": chunk.document_id,
        "chunk_id": chunk.chunk_id, "number": chunk.number,
        "block_number": chunk.block_number, "start": chunk.start, "end": chunk.end,
    }
    for field in ("page", "line", "paragraph", "table", "row"):
        value = getattr(chunk.source, field)
        if value is not None:
            fields[field] = value
    return fields


class ChromaStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        directory = self.root / "chroma"
        if directory.is_symlink() or directory.is_junction():
            raise ValueError("Используйте обычный каталог data/chroma/ без ссылок.")
        directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(directory), settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="docmind_e5_small_v1", embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={**SCHEMA, "active": "{}"},
        )
        meta = self.collection.metadata or {}
        if (any(meta.get(k) != v for k, v in SCHEMA.items())
                or (self.collection.configuration_json.get("hnsw") or {}).get("space") != "cosine"):
            raise ValueError("Индекс несовместим с E5. Создайте новый индекс в чистой data/chroma/.")
        self.active: dict[str, str] = json.loads(str(meta.get("active", "")))
        if not isinstance(self.active, dict) or not all(
            isinstance(v, str) for v in self.active.values()
        ):
            raise ValueError("Повреждён список документов. Восстановите индекс из копии.")

    def close(self) -> None:
        self.client.close()

    def _publish(self, versions: dict[str, str]) -> None:
        self.collection.modify(metadata={**SCHEMA, "active": json.dumps(versions)})
        self.active = versions

    def replace(self, key: str, version: str, items: Iterable[EmbeddedChunk]) -> int:
        # Незавершённые партии невидимы для поиска даже после прерывания процесса.
        try:
            count = self._write_batches(key, version, items)
            self._publish({**self.active, key: version})
        finally:
            # При обычной ошибке убираем неполную запись, при успехе — старые партии.
            active = self.active.get(key)
            if active is None:
                self.collection.delete(where={"version": version})
            else:
                self.collection.delete(where={"$and": [
                    {"source": key}, {"version": {"$ne": active}},
                ]})
        return count

    def _write_batches(self, key: str, version: str, items: Iterable[EmbeddedChunk]) -> int:
        count = 0
        for batch in batched(items, 32):
            self.collection.upsert(
                ids=[f"{version}:{i.chunk.number}" for i in batch],
                embeddings=[list(i.vector) for i in batch],
                documents=[i.chunk.text for i in batch],
                metadatas=[_metadata(i, key, version) for i in batch],
            )
            count += len(batch)
        if not count:
            raise ValueError("Нет фрагментов для записи.")
        return count

    def remove(self, key: str) -> None:
        if key not in self.active:
            raise ValueError("Документа нет в индексе. Проверьте путь.")
        self._publish({k: v for k, v in self.active.items() if k != key})
        self.collection.delete(where={"source": key})

    def document_counts(self) -> dict[str, int]:
        """Считаем только ID вида версия:номер, без текста и векторов."""
        counts: Counter[str] = Counter()
        for page in self._pages(None, documents=False):
            counts.update(item.rsplit(":", 1)[0] for item in page["ids"])
        return {key: counts[self.active[key]] for key in sorted(self.active, key=str.casefold)}

    def count(self) -> int:
        return sum(self.document_counts().values())

    def _versions(self, sources: list[str] | None) -> list[str]:
        keys = sources or self.active
        if any(key not in self.active for key in keys):
            raise ValueError("Документа нет в индексе. Проверьте выбранные файлы.")
        return [self.active[key] for key in keys]

    def _pages(self, sources: list[str] | None, documents: bool) -> Iterator[GetResult]:
        versions = self._versions(sources)
        offset = 0
        size = 128 if documents else 2048
        while versions:
            page = self.collection.get(
                where={"version": {"$in": versions}}, limit=size, offset=offset,
                include=["documents"] if documents else [],
            )
            yield page
            if len(page["ids"]) < size:
                break
            offset += size

    def scan(self, sources: list[str] | None) -> Iterator[tuple[str, str]]:
        for page in self._pages(sources, documents=True):
            yield from zip(page["ids"], page["documents"], strict=True)

    def fetch(self, ids: list[str], sources: list[str] | None) -> Iterator[tuple[str, str, Metadata]]:
        if not ids:
            return
        rows = self.collection.get(ids=ids, where={"version": {"$in": self._versions(sources)}},
                                   include=["documents", "metadatas"])
        yield from zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True)

    def query(self, vector: Vector, limit: int, sources: list[str] | None = None) -> QueryResult:
        versions = self._versions(sources)
        return self.collection.query(
            query_embeddings=[list(vector)], n_results=min(limit, self.collection.count()),
            where={"version": {"$in": versions}},
            include=["documents", "metadatas", "distances"],
        )
