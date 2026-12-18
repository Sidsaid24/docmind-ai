"""Экспериментальный BM25 без повторного чтения чанков."""

import heapq
import math
import sys
from collections import Counter
from collections.abc import Callable, Iterator

from . import lexical

# Часть запаса до целевого RSS 1300 МиБ. Ограничиваем только буфер совпадений.
MATCH_BUDGET = 32 * 1024**2


class MatchBudgetExceeded(RuntimeError):
    """Результатов нет. Для потокового поиска нужен новый источник данных."""


def bm25_single_pass(
    query: str, scan: Callable[[], Iterator[tuple[str, str]]], limit: int,
    *, budget_bytes: int = MATCH_BUDGET,
) -> list[str]:
    terms = sorted(set(lexical.lexical_terms(query)) - set(lexical.lexical_terms(lexical._STOP)))
    if not terms:
        return []
    positions = {term: i for i, term in enumerate(terms)}
    df: Counter[int] = Counter()
    matches: list[tuple[str, int, tuple[tuple[int, int], ...]]] = []
    used = count = length = 0
    for key, text in scan():
        words = lexical.lexical_terms(text)
        size = len(words)
        count += 1
        length += size
        tf = Counter(positions[word] for word in words if word in positions)
        if not tf:
            continue
        df.update(tf.keys())
        # Порядок слагаемых совпадает с sorted(terms) эталона.
        pairs = tuple(sorted(tf.items()))
        row = (key, size, pairs)
        # Индексы терминов общие. Повторно используемые int считаем с запасом.
        used += (sys.getsizeof(row) + sys.getsizeof(key) + sys.getsizeof(size)
                 + sys.getsizeof(pairs) + sum(sys.getsizeof(p) + sys.getsizeof(p[1]) for p in pairs))
        matches.append(row)
        if used + sys.getsizeof(matches) > budget_bytes:
            raise MatchBudgetExceeded("Превышен бюджет совпадений BM25. Сузьте выбор документов.")

    if not matches:
        return []
    average = length / count
    weights = {i: math.log1p((count - n + .5) / (n + .5)) for i, n in df.items()}

    def scores() -> Iterator[tuple[float, str]]:
        for key, size, pairs in matches:
            norm = 1.2 * (.25 + .75 * size / average)
            score = sum(weights[i] * freq * 2.2 / (freq + norm) for i, freq in pairs)
            yield -score, key

    return [key for _, key in heapq.nsmallest(limit, scores())]
