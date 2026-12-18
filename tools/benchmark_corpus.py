"""Детерминированные учебные документы. Никаких внешних данных и шрифтов."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from random import Random
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject

SEED = 42
SIZES = (3, 10, 50, 100)
FORMATS = ("txt", "docx", "pdf", "txt", "docx", "pdf", "txt", "docx", "pdf", "txt")


@dataclass(frozen=True)
class Case:
    question: str
    expected: str
    source: str
    coordinate: str
    number: int


def _docx(path: Path, lines: list[str]) -> None:
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Единица измерения"
    table.cell(0, 1).text = "kPa"
    buffer = BytesIO()
    document.save(buffer)
    # python-docx записывает время создания ZIP. Фиксируем время всех частей.
    with ZipFile(buffer) as src, ZipFile(path, "x") as dest:
        for name in sorted(src.namelist()):
            dest.writestr(ZipInfo(name), src.read(name), compress_type=ZIP_DEFLATED)


def _pdf(path: Path, lines: list[str]) -> None:
    """Текстовый слой Win-1251 с именами кириллических глифов Adobe."""
    writer = PdfWriter()
    # После Я (10049) идут строчные буквы, пропускаем ё (10071).
    names = [NameObject(f"/afii{i}") for i in (*range(10017, 10050), *range(10065, 10098)) if i not in (10023, 10071)]
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
        NameObject("/Encoding"): DictionaryObject({
            NameObject("/BaseEncoding"): NameObject("/WinAnsiEncoding"),
            NameObject("/Differences"): ArrayObject([NumberObject(192), *names]),
        }),
    })
    for offset in range(0, len(lines), 10):
        page = writer.add_blank_page(950, 600)
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        stream = DecodedStreamObject()
        body = "".join(f"<{line.encode('cp1251').hex()}> Tj T*\n" for line in lines[offset:offset+10])
        stream.set_data(f"BT /F1 9 Tf 20 565 Td 19 TL\n{body}ET".encode())
        page.replace_contents(stream)
    with path.open("xb") as file:
        writer.write(file)


def create_document(directory: Path, number: int, *, small: bool) -> tuple[Path, Case]:
    """Содержимое зависит от номера и профиля, но не от размера набора."""
    if not 1 <= number <= max(SIZES):
        raise ValueError("Номер документа вне диапазона корпуса.")
    rng = Random(SEED + number)
    fmt = FORMATS[(number - 1) % len(FORMATS)]
    path = directory / f"station-{number:03}.{fmt}"
    code = f"RX-{4000 + number}"
    pressure = rng.randint(120, 390)
    lines = [
        f"Рабочее давление станции {code} составляет {pressure} кПа.",
        f"Station {code}. Calibration date: 2025-{rng.randint(1,12):02}-{rng.randint(1,28):02}.",
        f"Система контроля расхода воды {code}",
        "наименование темы",
        "Повторная калибровка не требуется. Remote access is not allowed.",
        f"Резервный контур BX-{number:03}: {pressure + 40} кПа. Протокол MQTT.",
    ]
    for i in range(0 if small else 108):
        lines.append(
            f"Проверка {i+1:03}. Контур {code}, температура {rng.randint(10, 40)} C, "
            f"расход {rng.randint(20, 90)} л/мин. Sensor TX-{rng.randrange(100,999)} "
            f"records a sample every {rng.randint(1,9)} seconds."
        )
    if fmt == "txt":
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines))
    elif fmt == "docx":
        _docx(path, lines)
    else:
        _pdf(path, lines)
    coordinate = {"txt": "line", "docx": "paragraph", "pdf": "page"}[fmt]
    return path, Case(f"Какое рабочее давление у станции {code}?", str(pressure),
                      path.name, coordinate, 1)
