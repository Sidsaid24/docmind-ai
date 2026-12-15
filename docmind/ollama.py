"""Локальный HTTP-клиент без прокси, перенаправлений и загрузки моделей."""

import json
from http.client import HTTPConnection, HTTPException

DEFAULT_MODEL = "qwen2.5:3b"


class OllamaError(Exception):
    """Ошибка локальной генерации, безопасная для показа пользователю."""


def _post(endpoint: str, payload: dict[str, object], timeout: int = 90) -> dict[str, object]:
    connection = HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        connection.request("POST", "/api/" + endpoint, json.dumps(payload).encode(),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status == 404:
            raise OllamaError("Модель не найдена. Проверьте ollama list и укажите --model.")
        if response.status != 200:
            raise OllamaError(f"Ollama вернула HTTP {response.status}. Проверьте модель и память.")
        result = json.loads(response.read())
    except TimeoutError as exc:
        raise OllamaError(f"Ollama не ответила за {timeout} с. Сократите запрос или повторите позже.") from exc
    except (OSError, HTTPException) as exc:
        raise OllamaError("Ollama недоступна. Запустите Ollama на порту 11434.") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OllamaError("Некорректный JSON от Ollama. Проверьте локальный API.") from exc
    finally:
        connection.close()
    if not isinstance(result, dict):
        raise OllamaError("Некорректный ответ Ollama. Проверьте локальный API.")
    return result


def check_model(model: str = DEFAULT_MODEL, timeout: int = 3) -> None:
    """Проверить наличие модели без запуска генерации."""
    model = model.strip()
    if not model or "cloud" in model.lower() or "://" in model:
        raise OllamaError("Укажите локальную модель из ollama list.")
    # Проверяем тип модели до передачи вопроса и фрагментов.
    info = _post("show", {"model": model}, timeout)
    if info.get("remote_model") or info.get("remote_host") or not info.get("model_info"):
        raise OllamaError("Не удалось подтвердить локальную модель. Проверьте ollama list.")


def generate(system: str, prompt: str, schema: dict[str, object],
             model: str = DEFAULT_MODEL) -> str:
    model = model.strip()
    check_model(model, timeout=90)
    result = _post("chat", {
        "model": model, "stream": False, "format": schema,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "options": {"num_ctx": 4096, "num_predict": 384, "temperature": 0},
    })
    message = result.get("message")
    if result.get("done_reason") == "length":
        raise OllamaError("Ответ превысил лимит. Задайте более узкий вопрос.")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise OllamaError("Ollama не вернула текст. Проверьте поддержку чата моделью.")
    return message["content"]
