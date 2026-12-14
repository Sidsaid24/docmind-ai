"""Явная загрузка фиксированной версии E5 через curl (Windows 10/11)."""

import hashlib
import json
import subprocess
from pathlib import Path

REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
REPO = "intfloat/multilingual-e5-small"
TARGET = Path(__file__).resolve().parents[1] / "models" / "multilingual-e5-small"
FILES = (
    "config.json", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json",
    "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model",
    "tokenizer.json", "model.safetensors",
)


def main() -> None:
    curl = ["curl", "-fsSL", "--retry", "3", "--connect-timeout", "30"]
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    info = json.loads(subprocess.check_output([*curl, url]))
    files = {f["rfilename"]: f for f in info["siblings"]}
    for name in FILES:
        target = TARGET / name
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = files[name]
        temp = target.with_suffix(target.suffix + ".part")
        if not target.exists():
            print(name, flush=True)
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
            subprocess.run([*curl, url, "-o", str(temp)], check=True)
        path = target if target.exists() else temp
        size = path.stat().st_size
        if "lfs" in meta:
            with path.open("rb") as stream:
                valid = hashlib.file_digest(stream, "sha256").hexdigest() == meta["lfs"]["sha256"]
        else:
            blob = f"blob {size}\0".encode() + path.read_bytes()
            valid = hashlib.sha1(blob).hexdigest() == meta["blobId"]
        if size != meta["size"] or not valid:
            raise SystemExit(f"Ошибка проверки файла {path}. Проверьте его и повторите загрузку.")
        if path == temp:
            temp.replace(target)
    print("OK", sum(files[name]["size"] for name in FILES), "bytes")


if __name__ == "__main__":
    main()
