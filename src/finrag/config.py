import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path(os.getenv("FINRAG_DATA", "data"))
EMBED = os.getenv("FINRAG_EMBED", "BAAI/bge-small-en-v1.5")
LLM = os.getenv("FINRAG_LLM", "qwen2.5:3b")
OLLAMA = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
HEADING_RATIO = float(os.getenv("FINRAG_HEADING_RATIO", "1.15"))
BOLD_HEADINGS = os.getenv("FINRAG_BOLD_HEADINGS", "1") == "1"
TEXT_TABLES = os.getenv("FINRAG_TEXT_TABLES", "0") == "1"
RERANK = os.getenv("FINRAG_RERANK", "0") == "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"


@contextmanager
def atomic_path(destination):
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pdf_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_chunks(directory):
    with (directory / "chunks.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]
