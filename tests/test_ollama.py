import json
from unittest.mock import Mock, patch

import pytest

from docmind import ollama


@pytest.fixture
def connection(monkeypatch: pytest.MonkeyPatch) -> Mock:
    factory = Mock()
    monkeypatch.setattr(ollama, "HTTPConnection", factory)
    return factory.return_value


def response(payload: object, status: int = 200) -> Mock:
    return Mock(status=status, read=Mock(return_value=json.dumps(payload).encode()))


def test_local_request(connection: Mock) -> None:
    connection.getresponse.side_effect = [
        response({"model_info": {"architecture": "qwen2"}}),
        response({"message": {"content": "ok"}}),
    ]
    assert ollama.generate("rules", "facts", {}, "local:3b") == "ok"
    args = connection.request.call_args.args
    assert args[:2] == ("POST", "/api/chat")
    body = json.loads(args[2])
    assert body["model"] == "local:3b"
    assert body["options"]["num_ctx"] == 4096
    assert body["options"]["num_predict"] == 384
    assert body["messages"][0]["role"] == "system"
    assert connection.close.call_count == 2


@pytest.mark.parametrize("error,expected", [
    (ConnectionRefusedError(), "недоступна"), (TimeoutError(), "90 с"),
])
def test_network(connection: Mock, error: OSError, expected: str) -> None:
    connection.request.side_effect = error
    with pytest.raises(ollama.OllamaError, match=expected):
        ollama.generate("rules", "facts", {})
    connection.close.assert_called_once()


@pytest.mark.parametrize("status", [404, 500, 302])
def test_status(connection: Mock, status: int) -> None:
    connection.getresponse.return_value = response({}, status)
    with pytest.raises(ollama.OllamaError, match="не найдена" if status == 404 else "HTTP"):
        ollama.generate("rules", "facts", {})
    assert connection.request.call_count == 1


def test_remote_alias(connection: Mock) -> None:
    connection.getresponse.return_value = response({"remote_host": "example", "model_info": {"a": 1}})
    with pytest.raises(ollama.OllamaError, match="локальную"):
        ollama.generate("rules", "private", {})
    assert connection.request.call_count == 1
    assert b"private" not in connection.request.call_args.args[2]


def test_length_limit() -> None:
    with patch.object(ollama, "_post", side_effect=[
        {"model_info": {"name": "local"}}, {"done_reason": "length"},
    ]), pytest.raises(ollama.OllamaError, match="лимит"):
        ollama.generate("rules", "facts", {})
