import json
import re
import sys
from urllib.parse import urlsplit

import requests

from . import config
from .retrieve import page_label

SYSTEM = (
    "Answer only from the provided context. Cite sources as [chunk_id, p.N]. "
    "If the context does not contain the answer, say so. Do not guess numbers. "
    "If a number is needed, quote it exactly as written in the context together with its unit and year."
)
CITATION = re.compile(r"\[(c\d+),\s*p\.(\d+)(?:[–-](\d+))?\]")


def stream(question, evidence, structured=False):
    url = urlsplit(config.OLLAMA)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("OLLAMA_HOST must point to a local HTTP loopback address.")
    system = SYSTEM
    if structured:
        system += " Phrase the verified figures and precomputed result. Copy them exactly. Do not perform arithmetic."
    payload = {
        "model": config.LLM, "stream": True, "keep_alive": 0,
        "options": {"num_ctx": 4096, "temperature": .1, "num_gpu": 0, "num_predict": 512},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": f"Question: {question}\n\nContext:\n{evidence}"}],
    }
    parts = []
    with requests.Session() as session:
        session.trust_env = False
        with session.post(config.OLLAMA + "/api/chat", json=payload, stream=True,
                          timeout=(5, 120), allow_redirects=False) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    event = json.loads(line)
                    if "error" in event:
                        raise ValueError(event["error"])
                    part = event.get("message", {}).get("content", "")
                    print(part, end="", flush=True)
                    parts.append(part)
    print(file=sys.stdout)
    return "".join(parts)


def sources(text, chunks):
    seen = set()
    for identifier, start, end in CITATION.findall(text):
        chunk = chunks.get(identifier)
        if (chunk and identifier not in seen
                and chunk["page_start"] <= int(start) <= int(end or start) <= chunk["page_end"]):
            seen.add(identifier)
            print(f'[{identifier}, p.{page_label(chunk)}] ' + " > ".join(chunk["section_path"]))
