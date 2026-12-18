"""Локальная коллекция ChromaDB с активной версией каждого источника."""

import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import batched
from pathlib import Path
from threading import RLock

import chromadb
from chromadb.errors import ChromaError
from chromadb.config import Settings
from chromadb.api.types import GetResult, Metadata, QueryResult

from .embeddings import DIMENSION, EmbeddedChunk, Vector
from .lexical_cache import LexicalCache
from .storage_lock import acquire, release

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


class PublicationUnknown(ValueError):
    """После попытки публикации не удалось подтвердить активную версию."""


class ChromaStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        directory = self.root / "chroma"
        if directory.is_symlink() or directory.is_junction():
            raise ValueError("Используйте обычный каталог data/chroma/ без ссылок.")
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.lexical = LexicalCache()
        self._closed = False
        self._reading = False
        self._count_reads = False
        self.metadata_checks = 0
        self._lease = acquire(directory)
        with self._lease.writer:
            try:
                self.client = chromadb.PersistentClient(
                    path=str(self._lease.directory), settings=Settings(anonymized_telemetry=False),
                )
            except BaseException:
                release(self._lease)
                raise
            try:
                self.collection = self.client.get_or_create_collection(
                    name="docmind_e5_small_v1", embedding_function=None,
                    configuration={"hnsw": {"space": "cosine"}},
                    metadata={**SCHEMA, "active": "{}"},
                )
                self.active = self._metadata_versions(self.collection)
            except BaseException:
                self.close()
                raise

    def _metadata_versions(self, collection: chromadb.Collection) -> dict[str, str]:
        meta = collection.metadata or {}
        if (collection.id != self.collection.id or any(meta.get(k) != v for k, v in SCHEMA.items())
                or (collection.configuration_json.get("hnsw") or {}).get("space") != "cosine"):
            raise ValueError("Индекс изменён или несовместим с E5. Откройте хранилище заново.")
        versions = json.loads(str(meta.get("active", "")))
        if (not isinstance(versions, dict) or not all(isinstance(v, str) and v for v in versions.values())
                or len(set(versions.values())) != len(versions)):
            raise ValueError("Повреждён список документов. Восстановите индекс из копии.")
        return versions

    def _refresh(self) -> None:
        if self._lease.pid != os.getpid():
            raise RuntimeError("После fork откройте базу в новом независимом процессе.")
        if self._closed:
            raise RuntimeError("Хранилище закрыто.")
        # metadata у старого объекта Collection может относиться к моменту открытия.
        self.metadata_checks += 1
        current = self.client.get_collection(self.collection.name, embedding_function=None)
        versions = self._metadata_versions(current)
        if versions != self.active:
            self.lexical.invalidate("external")
            self.active = versions

    def verify_snapshot(self, snapshot: dict[str, str]) -> None:
        self._refresh()
        if self.active != snapshot:
            raise RuntimeError("Коллекция изменилась во время операции. Повторите запрос.")

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        with self.lock:
            if self._reading:
                yield
                return
            self._refresh()
            snapshot = self.active.copy()
            self._reading = True
            try:
                yield
                self.verify_snapshot(snapshot)
            finally:
                self._reading = False

    def lexical_search(self, query: str, limit: int, sources: list[str] | None = None) -> list[str]:
        with self.read_snapshot():
            self._count_reads = True
            try:
                return self.lexical.search(self, query, limit, sources)
            finally:
                self._count_reads = False

    def close(self) -> None:
        with self.lock, self._lease.writer:
            if not self._closed:
                self.lexical.invalidate("close")
                self._closed = True
                self.client.close()
                release(self._lease)

    def _publish(self, versions: dict[str, str]) -> None:
        self.collection.modify(metadata={**SCHEMA, "active": json.dumps(versions)})
        if versions != self.active:
            reason = "replace"
            if len(versions) != len(self.active):
                reason = "add" if len(versions) > len(self.active) else "remove"
            self.lexical.invalidate(reason)
            self.active = versions

    def replace(self, key: str, version: str, items: Iterable[EmbeddedChunk]) -> int:
        with self.lock, self._lease.writer:
            self._refresh()
            if self.active.get(key) == version:
                return 0
            if version in self.active.values():
                raise ValueError("Версия уже принадлежит другому документу.")
            return self._replace(key, version, items)

    def _replace(self, key: str, version: str, items: Iterable[EmbeddedChunk]) -> int:
        snapshot = self.active.copy()
        published = False
        attempted = False
        try:
            count = self._write_batches(key, version, items)
            self.verify_snapshot(snapshot)
            attempted = True
            self._publish({**snapshot, key: version})
            published = True
        finally:
            # При неоднозначном исходе modify сначала перечитываем активные версии.
            # Если проверка недоступна, оставляем записи для восстановления.
            if not published:
                verified = False
                try:
                    self._refresh()
                    verified = True
                except (ChromaError, OSError, RuntimeError, ValueError, TypeError) as exc:
                    if not attempted:
                        raise
                    raise PublicationUnknown(
                        "Результат публикации неизвестен. Файл сохранён. Откройте хранилище "
                        "заново, проверьте список документов и повторите индексацию того же файла."
                    ) from exc
                finally:
                    if attempted and not verified:
                        self.lexical.invalidate("publication_unknown")
                if version not in self.active.values():
                    self.collection.delete(where={"version": version})
        self.collection.delete(where={"$and": [
            {"source": key}, {"version": {"$ne": version}},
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
        with self.lock, self._lease.writer:
            self._refresh()
            if key not in self.active:
                raise ValueError("Документа нет в индексе. Проверьте путь.")
            self._publish({k: v for k, v in self.active.items() if k != key})
            self.collection.delete(where={"source": key})

    def document_counts(self) -> dict[str, int]:
        """Считаем только ID вида версия:номер, без текста и векторов."""
        with self.read_snapshot():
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
            if documents and self._count_reads:
                self.lexical.stats.get_calls += 1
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
