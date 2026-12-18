"""Межпроцессные проверки с изолированной локальной ChromaDB."""
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("chromadb")

from docmind.storage import ChromaStore
from tests.probe_concurrent_write import attempt, probe


def test_publication_race() -> None:
    probe()


def test_last_close_and_independent_database(tmp_path: Path) -> None:
    root = tmp_path / "first"
    with closing(ChromaStore(root)) as first, closing(ChromaStore(root)) as second:
        first.close()
        first.close()
        assert attempt(root) == 2
        assert attempt(tmp_path / "second") == 0
        assert second.count() == 0
    assert attempt(root) == 0


def test_crash_releases_lock(tmp_path: Path) -> None:
    result = subprocess.run([sys.executable, "-B", "-c", """
import os, sys
from pathlib import Path
from docmind.storage import ChromaStore
from tests.probe_concurrent_write import add
db = ChromaStore(Path(sys.argv[1]))
add(db, "saved.txt")
os._exit(47)
""", str(tmp_path)], timeout=20)
    assert result.returncode == 47
    with closing(ChromaStore(tmp_path)) as db:
        assert db.document_counts() == {"saved.txt": 1}
        assert db.lexical_search("saved.txt", 1)


def test_relative_and_link(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with closing(ChromaStore(root)):
        assert attempt(Path(os.path.relpath(root, Path(__file__).resolve().parents[1]))) == 2
        alias = tmp_path / "alias"
        try:
            alias.symlink_to(root, target_is_directory=True)
        except OSError:
            pytest.skip("Нет прав на создание ссылки")
        assert attempt(alias) == 2
        with closing(ChromaStore(alias)) as local:
            assert local.count() == 0


@pytest.mark.parametrize("target", ["docmind.storage.chromadb.PersistentClient",
                                    "docmind.storage.ChromaStore._metadata_versions"])
def test_failed_open_releases_lock(tmp_path: Path, target: str) -> None:
    with patch(target, side_effect=RuntimeError("open failed")), pytest.raises(RuntimeError):
        ChromaStore(tmp_path)
    assert attempt(tmp_path) == 0


def test_busy_cli(tmp_path: Path) -> None:
    with closing(ChromaStore(tmp_path / "data")):
        result = subprocess.run([sys.executable, "-B", "-m", "docmind", "list"], cwd=tmp_path,
                                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                                         PYTHONIOENCODING="utf-8"),
                                capture_output=True, encoding="utf-8", timeout=20)
        assert result.returncode != 0
        assert "занята другим процессом" in result.stdout + result.stderr


def test_lock_file_link_refused(tmp_path: Path) -> None:
    directory = tmp_path / "chroma"
    directory.mkdir()
    target = tmp_path / "other"
    target.write_bytes(b"untouched")
    try:
        (directory / ".docmind.lock").symlink_to(target)
    except OSError:
        pytest.skip("Нет прав на создание ссылки")
    with pytest.raises(ValueError, match="ссылка"):
        ChromaStore(tmp_path)
    assert target.read_bytes() == b"untouched"
