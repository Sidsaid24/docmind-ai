"""Точные технические обозначения и их локальный контекст."""

import re
from collections.abc import Iterator

from .lexical import _STOP, lexical_terms, tokens

_CODE = re.compile(r"[a-zа-я]+(?:-[a-zа-я0-9]+)+")
_STOP_WORDS = set(lexical_terms(_STOP))


def identifiers(text: str) -> set[str]:
    return {word for word in tokens(text) if _CODE.fullmatch(word) and any(c.isdigit() for c in word)}


def passages(text: str) -> Iterator[str]:
    """Не связываем код с характеристикой из другого предложения или строки."""
    yield from re.split(r"[\n;]|(?<=[.!?])\s+", text)


def subject_terms(query: str, codes: set[str]) -> set[str]:
    return {word for word in lexical_terms(query)
            if len(word) > 2 and word not in codes and word not in _STOP_WORDS}


def support(text: str, codes: set[str], terms: set[str]) -> dict[str, int]:
    """Одного упоминания недостаточно, если вопрос содержит предметные слова."""
    result = {}
    for part in passages(text):
        if "-" not in part:
            continue
        words = set(lexical_terms(part))
        matched = codes & words
        if not matched:
            continue
        overlap = len(terms & words)
        if 2 * overlap < len(terms):
            continue
        for code in matched:
            result[code] = max(result.get(code, 0), 1 + overlap)
    return result


# Числа внутри кодов не являются измерениями. Единицы не переводим и не пересчитываем.
_MEASURE = re.compile(
    r"(?<!\d[.,])(?<!\w)([+−-]?\d+(?:[.,]\d+)?)\s*"
    r"(%|°[a-zа-я]|[a-zа-я]+(?:[/·][a-zа-я]+)*[²³]?)?", re.I,
)
Measurement = tuple[str, str]


def measurements(text: str) -> list[Measurement]:
    clean = _CODE.sub(lambda m: " " if identifiers(m[0]) else m[0], text.casefold())
    return [(number.replace(",", ".").replace("−", "-"), unit)
            for number, unit in _MEASURE.findall(clean)]


def supported_values(question: str, answer: str, facts: dict[str, set[Measurement]]) -> bool:
    """Сверяем каждое значение со своим объектом, включая совпадающие значения."""
    values = measurements(answer)
    if not values:
        return not any(facts.values()) and not re.search(r"\d", _CODE.sub("", answer.casefold()))
    if not all(facts.values()):
        return False
    if len(facts) == 1:
        return set(values) <= next(iter(facts.values()))

    labels = [m for m in _CODE.finditer(answer.casefold()) if m[0] in facts]
    if not labels:
        # Перечень в порядке вопроса или одно общее значение для всех объектов.
        order = list(dict.fromkeys(t for t in tokens(question) if t in facts))
        if len(values) == 1:
            return all(values[0] in proof for proof in facts.values())
        return len(values) == len(order) and all(v in facts[c] for c, v in zip(order, values))
    if measurements(answer[:labels[0].start()]) or {m[0] for m in labels} != facts.keys():
        return False
    for i, label in enumerate(labels):
        end = labels[i+1].start() if i+1 < len(labels) else len(answer)
        claimed = measurements(answer[label.end():end])
        if not claimed or not set(claimed) <= facts[label[0]]:
            return False
    return True
