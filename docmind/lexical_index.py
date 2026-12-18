"""Экспериментальный снимок BM25. Не удерживает источник, тексты и векторы."""

import heapq
import math
from array import array
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from sys import getsizeof

from . import lexical

INDEX_BUDGET = 64 * 1024**2
TEMP_BUDGET = 32 * 1024**2
_UINT_MAX = (1 << (8 * array("I").itemsize)) - 1
_STOP = frozenset(lexical.lexical_terms(lexical._STOP))


class IndexBudgetExceeded(RuntimeError):
    """Построение или поиск прерваны без выдачи неполного результата."""


def _check_uint(value: int) -> None:
    if not 0 <= value <= _UINT_MAX:
        raise OverflowError("Значение не помещается в элемент массива индекса.")


def _check_memory(size: int, budget: int) -> None:
    if size > budget:
        raise IndexBudgetExceeded("Превышен бюджет BM25. Сократите область индексации или вопрос.")


@dataclass(frozen=True)
class Result:
    hits: list[tuple[str, float]]
    postings_read: int
    temporary_bytes: int


@dataclass(slots=True)
class _Version:
    number: int
    chunks: int = 0
    length: int = 0


class LexicalIndex:
    """Снимок активных версий. Создавайте через build из (ID чанка, версия, текст)."""

    def __init__(self) -> None:
        self._keys: list[str] = []
        self._lengths = array("I")
        self._owners = array("I")
        self._versions: dict[str, _Version] = {}
        self._postings: dict[str, array] = {}
        self._length = 0
        self._temporary_budget = TEMP_BUDGET
        self.structure_bytes = 0
        self.build_temporary_bytes = 0

    @property
    def chunks(self) -> int:
        return len(self._keys)

    def _containers(self) -> int:
        return sum(map(getsizeof, (self, self.__dict__, self._keys, self._lengths,
                                   self._owners, self._versions, self._postings)))

    @classmethod
    def build(cls, rows: Iterable[tuple[str, str, str]], *,
              budget: int = INDEX_BUDGET, temporary_budget: int = TEMP_BUDGET) -> "LexicalIndex":
        index = cls()
        index._temporary_budget = temporary_budget
        seen: set[str] = set()
        payload = 0
        index.structure_bytes = index._containers()
        _check_memory(index.structure_bytes, budget)
        _check_memory(getsizeof(seen), temporary_budget)
        for row in rows:
            if not isinstance(row, tuple) or len(row) != 3:
                raise ValueError("Ожидаются ID чанка, версия и текст.")
            key, version, text = row
            if (not isinstance(key, str) or not key.strip() or not isinstance(version, str)
                    or not version.strip() or not isinstance(text, str) or key in seen):
                raise ValueError("Некорректный чанк или повторный ID.")
            seen.add(key)
            number = index.chunks
            _check_uint(number)
            owner = index._versions.get(version)
            if owner is None:
                _check_uint(len(index._versions))
                owner = _Version(len(index._versions))
                index._versions[version] = owner
                payload += getsizeof(version) + getsizeof(owner) + 3 * getsizeof(0)
            # Не передаём токенизатору аномально длинную строку без запаса на разбор.
            _check_memory(getsizeof(seen) + getsizeof(text) + 128 * len(text), temporary_budget)
            words = lexical.lexical_terms(text)
            length = len(words)
            _check_uint(length)
            tf = Counter(words)
            scratch = (getsizeof(seen) + getsizeof(text) + getsizeof(words) + sum(map(getsizeof, words))
                       + getsizeof(tf) + sum(map(getsizeof, tf.values())))
            _check_memory(scratch, temporary_budget)
            index.build_temporary_bytes = max(index.build_temporary_bytes, scratch)
            index._keys.append(key)
            payload += getsizeof(key)
            index._lengths.append(length)
            index._owners.append(owner.number)
            index._length += length
            owner.chunks += 1
            owner.length += length
            for pos, (term, freq) in enumerate(tf.items()):
                if pos % 256 == 0:
                    _check_memory(index._containers() + payload, budget)
                posting = index._postings.get(term)
                if posting is None:
                    posting = array("I")
                    index._postings[term] = posting
                    payload += getsizeof(term)
                else:
                    payload -= getsizeof(posting)
                # TF не превосходит уже проверенную длину чанка.
                posting.append(number)
                posting.append(freq)
                payload += getsizeof(posting)
            index.structure_bytes = index._containers() + payload
            _check_memory(index.structure_bytes, budget)
            del words, tf
        return index

    def search(self, query: str, limit: int, versions: Iterable[str] | None = None) -> Result:
        """None означает весь снимок, явное пустое подмножество не содержит чанков."""
        budget = self._temporary_budget
        _check_memory(getsizeof(query) + 128 * len(query), budget)
        terms = sorted(set(lexical.lexical_terms(query)) - _STOP)
        base = getsizeof(terms) + sum(map(getsizeof, terms))
        selected = None
        count, length = self.chunks, self._length
        if versions is not None:
            selected = set()
            count = length = 0
            for version in versions:
                owner = self._versions.get(version)
                if owner is None:
                    raise ValueError("Версия отсутствует в снимке индекса.")
                if owner.number not in selected:
                    selected.add(owner.number)
                    _check_memory(base + getsizeof(selected), budget)
                    count += owner.chunks
                    length += owner.length
            base += getsizeof(selected)
        _check_memory(base, budget)
        if not count or not length or limit <= 0 or not terms:
            return Result([], 0, base)

        average = length / count
        scores: dict[int, float] = {}
        visits = 0
        pair_bytes = getsizeof(0) + getsizeof(0.)
        for term in terms:
            posting = self._postings.get(term)
            if posting is None:
                continue
            df = len(posting) // 2
            if selected is not None:
                visits += df
                df = sum(self._owners[posting[j]] in selected for j in range(0, len(posting), 2))
            if not df:
                continue
            weight = math.log1p((count - df + .5) / (df + .5))
            visits += len(posting) // 2
            for j in range(0, len(posting), 2):
                number = posting[j]
                if selected is not None and self._owners[number] not in selected:
                    continue
                freq = posting[j + 1]
                norm = 1.2 * (.25 + .75 * self._lengths[number] / average)
                scores[number] = scores.get(number, 0.) + weight * freq * 2.2 / (freq + norm)
                if len(scores) % 256 == 0:
                    _check_memory(base + getsizeof(scores) + pair_bytes * len(scores), budget)
        scratch = base + getsizeof(scores) + pair_bytes * len(scores) + 256 * min(limit, len(scores))
        _check_memory(scratch, budget)
        best = heapq.nsmallest(limit, ((-value, self._keys[i]) for i, value in scores.items()))
        return Result([(key, -value) for value, key in best], visits, scratch)
