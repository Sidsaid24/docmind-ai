"""Исходное окно гонки R01 и безопасная повторная запись после закрытия."""
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from docmind.embeddings import Embedder
from docmind.indexing import index_document
from docmind.storage import ChromaStore
from docmind.storage_lock import StorageBusy
from tools.benchmark import ArtificialEncoder


def add(store: ChromaStore, name: str) -> None:
    path = store.root / name
    with path.open("x", encoding="utf-8") as file:
        file.write("synthetic " + name)
    index_document(path, store, Embedder(ArtificialEncoder()))


def child(root: Path) -> int:
    try:
        with closing(ChromaStore(root)) as db:
            add(db, "child.txt")
            assert db.lexical_search("child.txt", 1)
    except StorageBusy as exc:
        print(exc)
        return 2
    return 0


def attempt(root: Path) -> int:
    code = "from tests.probe_concurrent_write import child, Path, sys; sys.exit(child(Path(sys.argv[1])))"
    return subprocess.run([sys.executable, "-B", "-c", code, str(root)],
                          timeout=20, cwd=Path(__file__).resolve().parents[1]).returncode


def probe() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with closing(ChromaStore(root)) as store:
            add(store, "base.txt")
            publish = store._publish

            def interleave(versions: dict[str, str]) -> None:
                # После verify_snapshot, до записи уже собранного словаря.
                assert attempt(root) == 2
                assert not (root / "child.txt").exists()
                publish(versions)

            with patch.object(store, "_publish", interleave):
                add(store, "parent.txt")
        assert attempt(root) == 0
        with closing(ChromaStore(root)) as reopened:
            assert reopened.document_counts() == {"base.txt": 1, "parent.txt": 1, "child.txt": 1}
            assert reopened.collection.count() == 3
            print("R01: повтор успешен", sorted(reopened.active), "physical chunks", 3)


if __name__ == "__main__":
    probe()
