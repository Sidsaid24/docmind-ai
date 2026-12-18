"""Явное название после типа объекта. Область действия ограничена предложением."""

import re
from dataclasses import dataclass

from .identifiers import identifiers, passages
from .search import SearchResult

_TYPES = {
    "course": r"курс(?:а|у|ом|е)?|course",
    "program": r"программ(?:а|ы|е|у|ой|ою)|program(?:me)?",
    "project": r"проект(?:а|у|ом|е)?|project",
    "station": r"станци(?:я|и|ю|ей|ею)|station",
    "module": r"модул(?:ь|я|ю|ем|е)|module",
    "device": r"устройств(?:о|а|у|ом|е)|device",
    "model": r"модел(?:ь|и|ью)|model",
    "pump": r"насос(?:а|у|ом|е)?|pump",
}
_NAME = re.compile(
    r"\b(?:" + "|".join(f"(?P<{key}>{pattern})" for key, pattern in _TYPES.items())
    + r')\s*(?:[a-zа-я]+-[a-zа-я0-9-]*\d[a-zа-я0-9-]*\s+)?'
    + r'(?P<title>«[^»\n]+»|„[^“\n]+“|“[^”\n]+”|"[^"\n]+")', re.I,
)
Name = tuple[str, str]


def names(text: str) -> set[Name]:
    result = set()
    for match in _NAME.finditer(text):
        kind = next(key for key in _TYPES if match[key])
        title = " ".join(match["title"][1:-1].casefold().split())
        if title:
            result.add((kind, title))
    return result


@dataclass(frozen=True)
class Scope:
    target: Name
    codes: set[str]

    def belongs(self, sentence: str) -> bool:
        if names(sentence) != {self.target}:
            return False
        # Второе название без повторения типа оставляет владельца неясным.
        if re.search(r'(?:и|and|или|or|,)\s*[«„“"]', _NAME.sub("", sentence), re.I):
            return False
        return not self.codes or identifiers(sentence) == self.codes

    def foreign(self, sentence: str) -> bool:
        found = names(sentence)
        return bool(found) and self.target not in found and not self.codes.intersection(identifiers(sentence))

    def contradicts(self, sentence: str) -> bool:
        found = names(sentence)
        codes = identifiers(sentence)
        return bool(self.codes and found and codes and (
            (self.target in found and codes != self.codes)
            or (self.codes & codes and found != {self.target})
        ))

    def evidence(self, used: list[tuple[str, SearchResult]]) -> list[tuple[str, SearchResult]]:
        return [(s, hit) for part, hit in used for s in passages(part) if self.belongs(s)]
