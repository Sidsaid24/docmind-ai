"""Проверка составных запросов об одном свойстве технических объектов."""

import re
from dataclasses import dataclass

from .identifiers import Measurement, identifiers, measurements, passages, supported_values
from .named import Scope
from .search import SearchResult

# Только известные формы свойств. Непонятную связь не угадываем.
_ATTRIBUTES = {
    "pressure": r"давлени[еяй]|pressure",
    "power": r"мощност[ьи]|power",
    "price": r"стоимост[ьи]|цен[ауые]|cost|price",
    "duration": r"продолжительност[ьи]|длительност[ьи]|duration",
    "date": r"дат[ауы]|dates?",
    "protocol": r"протокол[аы]?|protocols?",
    "temperature": r"температур[ауы]|temperature",
    "speed": r"скорост[ьи]|speed",
}
_CODE = re.compile(r"\b[a-zа-я]+(?:-[a-zа-я0-9]+)+\b", re.I)
_RESERVE = r"\b(?:резерв\w*|backup|reserve|standby)\b"
_WORK = r"\b(?:рабоч\w*|operating|working)\b"
_VALUE = re.compile(r"([+−-]?\d+(?:[.,]\d+)?)\s*(%|°?[a-zа-я]+(?:[/·][a-zа-я]+)*[²³]?)?", re.I)


@dataclass(frozen=True)
class Fact:
    entity: str
    attribute: str
    value: str
    unit: str
    evidence: str
    clause: str
    source: SearchResult
    heading: SearchResult | None = None

    @property
    def display(self) -> str:
        return f"{self.value} {self.unit}".strip()


def attributes(text: str) -> set[str]:
    return {key for key, pattern in _ATTRIBUTES.items()
            if re.search(rf"\b(?:{pattern})\b", text, re.I)}


def _clauses(passage: str) -> list[str]:
    return re.split(r",\s+|\s+(?:и|and)\s+", passage, flags=re.I)


def _parse(question: str, attr: str, code: str, passage: str, hit: SearchResult,
           used: list[tuple[str, SearchResult]]) -> Fact | None:
    if re.search(r"\b(?:не|нет|not|no|ignore|игнорируй|вместо|instead)\b", passage, re.I):
        return None
    heading = None
    if not identifiers(passage):
        heading = next((h for t, h in used if h.path == hit.path and h.document_id == hit.document_id
                        and h.number + 1 == hit.number and identifiers(t) == {code}), None)
        if heading is None:
            return None
    # Внутри предложения запятая разделяет характеристики, но не десятичную дробь.
    clauses = _clauses(passage)
    relevant = [c for c in clauses if attr in attributes(c) and _relevant(question, c)]
    if len(relevant) != 1:
        return None
    clause = relevant[0]
    if not identifiers(clause) and heading is None and not identifiers(clauses[0]):
        return None
    if any(c != clause and measurements(c) and not attributes(c)
           and not re.search(_RESERVE, c, re.I) for c in clauses):
        return None
    # Разрешаем только короткие декларативные конструкции, без произвольного текста.
    body = _CODE.sub(lambda m: " " if m[0].casefold() == code else m[0], clause)
    body = re.sub(rf"\b(?:{_ATTRIBUTES[attr]})\b", " ", body, flags=re.I)
    for mode in _modes(clause):
        body = re.sub(_MODES[mode], " ", body, flags=re.I)
    body = re.sub(r"\b(?:станци[яи]|насос[а]?|курс[а]?|устройства?|модел[ьи]|датчик[а]?|"
                  r"его|ее|её|у|составляет|равна?|равно|its|of|the|is|station|pump|course|device)\b",
                  " ", body, flags=re.I)
    body = body.strip(" :—=\t").removesuffix(".").strip()
    unit = ""
    if attr == "protocol":
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9.+]{1,19}", body):
            return None
        value = body
    elif attr == "date":
        if not re.fullmatch(r"\d{4}-\d\d-\d\d|\d\d\.\d\d\.\d{4}", body):
            return None
        value = body
    else:
        match = _VALUE.fullmatch(body)
        if not match or not match[2]:
            return None
        value, unit = match.groups()
    return Fact(code, attr, value, unit, passage, clause, hit, heading)


def _supports(fact: Fact, quote: str) -> bool:
    """Совпасть должны и цитата, и позиция значения внутри нужного свойства."""
    pattern = re.compile(r"(?<!\w)" + re.escape(quote) + r"(?!\w)")
    literal = re.escape(fact.value) + r"\s*" + re.escape(fact.unit)
    value = re.search(r"(?<![\w.,+−-])" + literal + r"(?!\w)", fact.clause)
    if not value:
        return False
    offset = fact.evidence.index(fact.clause)
    return any(m.start() <= offset + value.start() and m.end() >= offset + value.end()
               for m in pattern.finditer(fact.evidence))


def verify(question: str, text: str, quotes: list[str], used: list[tuple[str, SearchResult]],
           proofs: list[tuple[str, str, SearchResult]]) -> list[Fact]:
    attrs = attributes(question)
    if len(attrs) != 1 or not matches_property(question, text):
        return []
    attr = next(iter(attrs))
    candidates = []
    for code, passage, hit in proofs:
        if attr not in attributes(passage):
            continue
        fact = _parse(question, attr, code, passage, hit, used)
        if fact:
            candidates.append(fact)
    selected: dict[str, Fact] = {}
    for quote in quotes:
        matches = [f for f in candidates if _supports(f, quote)]
        if not matches:
            return []
        for f in matches:
            if attr in {"date", "protocol"} and any(
                other.entity == f.entity and other.display != f.display for other in candidates
            ):
                return []
            selected.setdefault(f.entity, f)
    labels = identifiers(text)
    requested = identifiers(question)
    if labels - selected.keys() or (requested - selected.keys()) & {f.entity for f in candidates}:
        return []
    if len(selected) == 1 and len(requested) > 1 and not labels:
        return []
    if attr in {"date", "protocol"}:
        for f in selected.values():
            if not any(f.entity in identifiers(q) and f.value in q for q in quotes):
                return []
        for claim in re.split(r"[,;\n]|\s+(?:и|and)\s+", text):
            codes = identifiers(claim)
            if len(codes) != 1:
                return []
            key = next(iter(codes))
            value = selected[key].value
            if not re.fullmatch(rf"{re.escape(key)}\s*[:—-]?\s*{re.escape(value)}\.?",
                                claim.strip(), re.I):
                return []
    else:
        facts = {k: set(measurements(f.display)) for k, f in selected.items()}
        if labels:
            if re.search(r"\b(?:соответственно|respectively)\b", text, re.I):
                order = [m[0].casefold() for m in _CODE.finditer(text) if m[0].casefold() in labels]
                values = measurements(text)
                if len(order) != len(values) or any(v not in facts[k] for k, v in zip(order, values)):
                    return []
            elif not supported_values(question, text, {k: facts[k] for k in labels}):
                return []
            if labels != selected.keys() and not attributes(text):
                return []
        elif not measurements(text) or not set(measurements(text)) <= set.union(*facts.values()):
            return []
    if numeric_attribute(question):
        safe = [f for f in selected.values() if consistent(
            question, f.entity, measurements(f.display)[0], used, proofs, quotes, f.source
        )]
        if len(safe) != len(selected) and not labels:
            return []
        return safe
    return list(selected.values())


def render(question: str, verified: list[Fact]) -> tuple[str, tuple[SearchResult, ...]]:
    russian = bool(re.search("[а-яё]", question, re.I))
    requested = identifiers(question)
    lines = []
    if not requested:
        lines.append("По найденным фрагментам" if russian else "From the retrieved fragments")
    sources: list[SearchResult] = []
    for fact in verified:
        refs = []
        for hit in (fact.heading, fact.source):
            if hit:
                if hit not in sources:
                    sources.append(hit)
                refs.append(f"[{sources.index(hit)+1}]")
        lines.append(f"- {fact.entity.upper()} — {fact.display} {' '.join(refs)}")
    missing = requested - {f.entity for f in verified}
    if missing:
        label = "Нет подтверждения для " if russian else "No evidence for "
        lines.append(label + ", ".join(sorted(c.upper() for c in missing)))
    return "\n".join(lines), tuple(sources)


_MODES = {
    "reserve": _RESERVE,
    "working": _WORK,
    "main": r"\b(?:основн\w*|main|primary)\b",
    "maximum": r"\b(?:максимальн\w*|пиков\w*|max(?:imum)?|peak)\b",
    "minimum": r"\b(?:минимальн\w*|min(?:imum)?)\b",
    "rated": r"\b(?:номинальн\w*|rated|nominal)\b",
}


def _modes(text: str) -> set[str]:
    return {key for key, pattern in _MODES.items() if re.search(pattern, text, re.I)}


def numeric_attribute(question: str) -> str | None:
    attrs = attributes(question)
    if len(attrs) == 1 and not attrs.intersection({"date", "protocol"}):
        return next(iter(attrs))
    return None


def _relevant(question: str, clause: str) -> bool:
    wanted, actual = _modes(question), _modes(clause)
    if not wanted:
        return not actual or bool(actual & {"main", "working"})
    return bool(actual & wanted) or (not actual and wanted == {"main"})


def matches_property(question: str, text: str) -> bool:
    modes = _modes(text)
    return (not attributes(text) - attributes(question)
            and (not modes or (len(modes) == 1 and _relevant(question, text))))


def consistent(question: str, entity: str, value: Measurement,
               used: list[tuple[str, SearchResult]], proofs: list[tuple[str, str, SearchResult]],
               quotes: list[str], source: SearchResult, scope: Scope | None = None) -> bool:
    """Слабые свидетельства могут запретить ответ, но не подтверждают его."""
    attr = numeric_attribute(question)
    if not attr:
        return True
    # Слабая проверка учитывает даже обрезанные фрагменты и несколько кодов.
    linked = {sentence for code, p, _ in proofs if code == entity for sentence in passages(p)}
    for part, hit in used:
        if hit == source and part != hit.block.text.strip():
            return False
        for sentence in passages(part):
            if scope and scope.foreign(sentence):
                continue
            owners = identifiers(sentence)
            if not scope and entity and entity not in owners and (owners or sentence not in linked):
                continue
            relevant = False
            for clause in _clauses(sentence):
                codes = identifiers(clause)
                if codes:
                    owners = codes
                if entity and owners and entity not in owners:
                    relevant = False
                    continue
                # «power 35 W and 55 W» сохраняет предмет до смены свойства.
                attrs = attributes(clause)
                if attrs or codes:
                    relevant = attr in attrs and _relevant(question, clause)
                elif _modes(clause):
                    relevant = relevant and _relevant(question, clause)
                if not relevant:
                    continue
                values = measurements(clause)
                if any(v != value for v in values) or (values and len(_modes(clause)) > 1):
                    return False

    # Положительное доказательство требует точного попадания цитаты в нужную часть.
    for code, passage, hit in proofs:
        if code != entity or hit != source:
            continue
        for clause in _clauses(passage):
            if attr not in attributes(clause):
                # Сохраняем короткие записи вида «AB-125: 75 Вт».
                if not entity or not re.fullmatch(
                    rf"{re.escape(entity)}\s*:\s*{_VALUE.pattern}\.?", clause.strip(), re.I
                ):
                    continue
            if not _relevant(question, clause) or len(_modes(clause)) > 1:
                continue
            if attributes(clause) - {attr} or re.search(r"\b(?:не|нет|no|not|ignore|игнорируй)\b", clause, re.I):
                continue
            if set(measurements(clause)) != {value}:
                continue
            for match in _VALUE.finditer(clause):
                if measurements(match[0]) != [value]:
                    continue
                fact = Fact(code, attr, match[1], match[2] or "", passage, clause, hit)
                if any(_supports(fact, q) for q in quotes):
                    return True
    return False
