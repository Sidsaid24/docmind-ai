from pathlib import Path
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("chromadb")

from docmind.documents import MAX_BYTES, DocumentError
from docmind.uploads import index_upload, upload_name


@pytest.mark.parametrize("name", [
    "../x.txt", "a/b.pdf", r"..\x.txt", r"C:\x.docx", "/tmp/file.txt",
    "CON.txt", "file:stream.txt", "x.exe", ".env.txt", "x\x00.txt", "x\u202e.txt",
    "x.txt ", "я" * 130 + ".pdf",
])
def test_bad_names(name: str) -> None:
    with pytest.raises(DocumentError):
        upload_name(name)


@pytest.mark.parametrize("suffix", ["PDF", "docx", "txt"])
def test_name(suffix: str) -> None:
    name = f"Мой документ.{suffix}"
    assert upload_name(name) == name


def test_reupload(tmp_path: Path) -> None:
    store = Mock(root=tmp_path, active={})
    model = Mock()
    path = tmp_path / "uploads" / "test.txt"
    with patch("docmind.uploads.index_document", side_effect=[1, 0]) as index:
        assert index_upload("test.txt", b"first", store, model) == 1
        assert index_upload("test.txt", b"first", store, model) == 0
        with pytest.raises(DocumentError, match="занято"):
            index_upload("test.txt", b"other", store, model)
        assert path.read_bytes() == b"first" and index.call_count == 2


def test_limit_and_cleanup(tmp_path: Path) -> None:
    store = Mock(root=tmp_path, active={})
    with patch("docmind.uploads.index_document", side_effect=DocumentError("Повреждён")) as index:
        for content in (b"", bytes(MAX_BYTES + 1)):
            with pytest.raises(DocumentError, match="20 МиБ"):
                index_upload("file.pdf", content, store, Mock())
        index.assert_not_called()
        with pytest.raises(DocumentError, match="Повреждён"):
            index_upload("file.pdf", bytes(MAX_BYTES), store, Mock())
        assert not (tmp_path / "uploads/file.pdf").exists()


def test_link(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    try:
        (tmp_path / "uploads").symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("ОС не разрешает создание символических ссылок")
    with pytest.raises(DocumentError, match="ссылок"):
        index_upload("file.txt", b"abc", Mock(root=tmp_path, active={}), Mock())
    assert not list(other.iterdir())
