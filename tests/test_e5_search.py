"""Явная проверка E5 на вымышленных документах в отдельных процессах."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.getenv("DOCMIND_TEST_E5") != "1", reason="Нужны локальные веса E5")
def test_russian_search(tmp_path: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
               PYTHONUTF8="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               OTEL_SDK_DISABLED="true")

    def run(*args: str) -> str:
        return subprocess.run(
            [sys.executable, "-m", "docmind", *args], cwd=tmp_path, env=env,
            capture_output=True, check=True, encoding="utf-8", timeout=180,
        ).stdout

    data = tmp_path / "data"
    data.mkdir()
    for name, text in [
        ("погода.txt", "Синоптики обещают ливни и грозы во вторник."),
        ("книги.txt", "Читатели могут брать книги в библиотеке на тридцать дней."),
    ]:
        path = data / name
        path.write_text(text, encoding="utf-8")
        assert "Записано чанков: 1" in run("index", str(path))
    assert "Документов: 2 | Чанков: 2" in run("stats")
    for question, source in [
        ("Когда ожидаются осадки?", "погода.txt"),
        ("На какой срок выдают литературу?", "книги.txt"),
    ]:
        result = run("search", question, "--top-k", "1")
        print(result)
        assert f"1. {source} | Строка 1" in result
