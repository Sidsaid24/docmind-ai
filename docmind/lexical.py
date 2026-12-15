"""BM25 по чанкам. В памяти только частоты слов запроса и лучшие ID."""

import heapq
import math
import re
from collections import Counter
from collections.abc import Callable, Iterator
from unicodedata import normalize

_TOKEN = re.compile(r"\w+(?:[-./]\w+)*(?:\+\+|#)?")
_STOP = "и в на для по как что какое какая какой сколько где из с the a an of is in for how what to"


def tokens(text: str) -> list[str]:
    text = normalize("NFKC", text).casefold().replace("ё", "е")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return _TOKEN.findall(text)


def lexical_terms(text: str) -> list[str]:
    """Сводим распространённые окончания существительных к общей основе.

    Для цитат остаётся строгая токенизация. Цифры, коды и латиницу не меняем.
    """
    return [word[:-1] if re.fullmatch(r"[а-я]{3,}[аыяи]", word) else word
            for word in tokens(text)]


def bm25(query: str, scan: Callable[[], Iterator[tuple[str, str]]], limit: int) -> list[str]:
    terms = sorted(set(lexical_terms(query)) - set(lexical_terms(_STOP)))
    if not terms:
        return []
    frequencies: Counter[str] = Counter()
    count = length = 0
    for _, text in scan():
        words = lexical_terms(text)
        count += 1
        length += len(words)
        frequencies.update(set(words).intersection(terms))
    if not frequencies:
        return []
    average = length / count
    weights = {t: math.log1p((count - n + .5) / (n + .5)) for t, n in frequencies.items()}

    def scores() -> Iterator[tuple[float, str]]:
        for key, text in scan():
            words = lexical_terms(text)
            tf = Counter(words)
            norm = 1.2 * (.25 + .75 * len(words) / average)
            score = sum(weights[t] * tf[t] * 2.2 / (tf[t] + norm)
                        for t in terms if t in tf and t in weights)
            if score:
                yield -score, key

    return [key for _, key in heapq.nsmallest(limit, scores())]


def fuse(semantic: list[str], lexical: list[str], limit: int) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion. При равенстве приоритет у точного совпадения BM25."""
    scores: dict[str, float] = {}
    for ranking in (lexical, semantic):
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.) + 1 / (10 + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])[:limit]
