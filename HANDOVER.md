# HANDOVER: Local Financial-Report RAG with Graph (Windows, CPU-only)

You are implementing this project from scratch. Read this whole file first, then work **phase by phase**. After each phase: run its acceptance checks, commit, and report what passed/failed before starting the next one. Do not add features that are not in this document.

---

## 1. Goal

Input: a PDF of an annual financial report (100-300 pages, text-based, with many tables).
Output: a fully local system that
1. parses the PDF into structure-aware **semantic chunks**,
2. builds a **retrieval index** (dense + BM25) over those chunks,
3. builds a **graph** of connected information on top of the chunks (hierarchy, note cross-references, shared entities, similarity),
4. answers questions through **hybrid retrieval + graph expansion + a small local LLM**, with citations (chunk id + page).

## 2. Hard constraints (do not violate)

- **Everything runs locally and offline** after first model download. No cloud APIs, no telemetry.
- **Target machine:** Windows 10/11, 7th-gen Intel i7 (4C/8T), 16 GB RAM, assume **no usable GPU**. Everything must run on CPU.
- **RAM budget:** whole pipeline under ~10 GB peak (leave room for the OS and the LLM). Never load more than one large model at a time.
- **LLM budget:** 3-4B model at Q4 only (about 4-8 tokens/s). The LLM must **never** be run over every chunk in the default pipeline. Indexing must finish in a few minutes for a 150-page report without the LLM.
- **Numbers:** small LLMs misread financial figures. Numeric questions must be answered from structured table data in code (Phase 5), not by the LLM reading markdown tables.
- Every stage is **idempotent and cached** by PDF content hash. Re-running does not redo finished work.
- Python code must be UTF-8 safe on Windows (`encoding="utf-8"` on every file open).

## 3. Environment setup (Windows, venv, primary path)

Use a venv. Native Windows Python + native Ollama is the lightest option on 16 GB RAM. Docker is optional (section 4).

### 3.1 Prerequisites (PowerShell)

```powershell
winget install Python.Python.3.11
winget install Ollama.Ollama
# restart the terminal after installing
```
(If winget is unavailable, use the python.org and ollama.com installers.)

### 3.2 Project + venv

```powershell
mkdir local-fin-rag ; cd local-fin-rag
py -3.11 -m venv .venv
# if activation is blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m spacy download en_core_web_sm
ollama pull qwen2.5:3b
```

### 3.3 requirements.txt (create this; pin exact versions with `pip freeze` once everything works)

```
pymupdf
pdfplumber
sentence-transformers
numpy
pandas
rank-bm25
networkx
spacy
typer
requests
pytest
pyyaml
```

(`torch` is installed separately above so that the CPU wheel is used. No faiss: brute-force numpy cosine is enough for a few thousand chunks and avoids Windows build problems.)

### 3.4 Environment variables (put in `.env` or set in the shell, and document in README)

```
PYTHONUTF8=1
HF_HUB_DISABLE_SYMLINKS_WARNING=1
OLLAMA_HOST=http://127.0.0.1:11434
FINRAG_LLM=qwen2.5:3b
FINRAG_EMBED=BAAI/bge-small-en-v1.5
FINRAG_DATA=./data
# after models are downloaded once:
# HF_HUB_OFFLINE=1
```

### 3.5 Windows gotchas to handle

- Enable long paths if the repo is deep (`LongPathsEnabled`), or keep the repo near the drive root.
- Use `pathlib` everywhere; never hard-code `/` or `\`.
- First run of sentence-transformers downloads about 130 MB to the HF cache. Print a clear message so it does not look hung.
- Ollama runs as a background service on Windows; check with `ollama list`. If the API is unreachable, `ollama serve` in another terminal.
- Set Ollama context to `num_ctx: 4096` in API calls. Larger contexts make CPU inference much slower.

## 4. Docker (optional, only if the user asks for it)

Not recommended as the default: Docker Desktop + WSL2 can reserve up to half of the 16 GB RAM. If used, containerize **only the Python app**; keep Ollama on the Windows host.

`Dockerfile`:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUTF8=1 PIP_NO_CACHE_DIR=1
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt && python -m spacy download en_core_web_sm
COPY src ./src
ENV PYTHONPATH=/app/src OLLAMA_HOST=http://host.docker.internal:11434
ENTRYPOINT ["python", "-m", "finrag.cli"]
```

Run (PowerShell):
```powershell
docker build -t finrag .
docker run --rm -v ${PWD}/data:/app/data finrag ingest /app/data/raw/report.pdf
docker run --rm -it -v ${PWD}/data:/app/data finrag ask "What are the main risks?"
```

Notes:
- The container can only reach Ollama if Ollama listens beyond localhost: set the Windows env var `OLLAMA_HOST=0.0.0.0:11434` and restart Ollama.
- Cap WSL2 memory in `%UserProfile%\.wslconfig`: `[wsl2]` then `memory=6GB`.
- Bake the HF model cache into a volume so it is not re-downloaded.

## 5. Repository layout

```
local-fin-rag/
  HANDOVER.md
  README.md                 # you write: setup + usage, kept short
  requirements.txt
  Dockerfile  .dockerignore # only if Docker is requested
  src/finrag/
    __init__.py
    config.py               # paths, model names, thresholds (read env vars)
    parse_chunk.py          # Phase 1 (ALREADY WRITTEN, see section 6)
    index.py                # Phase 2
    graph.py                # Phase 3
    retrieve.py             # Phase 4
    answer.py               # Phase 4
    tables.py               # Phase 5
    cli.py                  # typer CLI: ingest | inspect | ask | eval
  data/
    raw/                    # input PDFs (gitignored)
    processed/<doc_hash>/   # chunks.jsonl, embeddings.npy, bm25.pkl, graph.json, tables.sqlite
  eval/questions.yaml       # Phase 6, written with the user
  tests/
```

`data/` and `.venv/` go in `.gitignore`.

## 6. Phase 1: Parsing and chunking (code already exists)

The user has `parse_chunk.py` from the previous step. **Move it to `src/finrag/parse_chunk.py`** and wrap it, do not rewrite it. It does:
- PyMuPDF text with font sizes; heading detection (size ratio 1.15 over body size, or short bold lines); running header/footer removal.
- pdfplumber tables, converted to markdown, each table as its own chunk (long tables split by 60 rows with header repeated).
- Text grouped under headings; sections over 300 words are split at the weakest sentence-embedding boundaries (bge-small), minimum 60 words.

### Chunk schema (contract; every later stage depends on it)

One JSON object per line in `chunks.jsonl`:
```json
{
  "id": "c0042",
  "type": "text | table",
  "section_path": ["Notes to Financial Statements", "12. Revenue"],
  "page_start": 87, "page_end": 88,
  "text": "...",
  "refs": ["14", "3"],
  "note_id": "12",
  "rows": [["col1","col2"], ["..",".."]]
}
```
`rows` exists only for tables; `note_id` only when the section heading looks like a numbered note.

### Tasks
1. Add `cli.py ingest <pdf>`: hash the PDF, create `data/processed/<hash>/`, run parse + chunk, write `chunks.jsonl`. Skip if it already exists.
2. Make heading-detection thresholds configurable in `config.py`.
3. Improve `refs` extraction: also catch "Notes 12 and 13", "Note 12(a)", "(see note 12)".
4. Add `cli.py inspect <hash> --sections` to print the section tree with chunk counts, and `--sample 5` to print random chunks.
5. Tests: on a small sample PDF, assert chunk schema validity, no empty text, no chunk over about 400 words (tables excepted), page ranges valid.

### Acceptance
- On the user's real report: section tree looks like the report's table of contents (user will eyeball it); tables are separate chunks with the right heading path; running time under 5 minutes.
- **Stop and ask the user** to review `inspect --sections` output before moving on. Heading detection on real reports is the most likely thing to need tuning (size ratio, bold rule, borderless tables via pdfplumber text strategy: `{"vertical_strategy": "text", "horizontal_strategy": "text"}`).
- If the PDF has no text layer (scanned), do not try to fix it here. Report it and stop. OCR is out of scope.

## 7. Phase 2: Retrieval index (`index.py`)

Build two indexes over the same chunk ids:
- **Dense:** embed with `BAAI/bge-small-en-v1.5` (CPU, batch 32, normalized). Embed text as `"{' > '.join(section_path)}\n{text}"` so the section context is part of the vector. For queries, prepend `"Represent this sentence for searching relevant passages: "`. Save `embeddings.npy` (float32) plus an id-order list.
- **Sparse:** BM25 via `rank-bm25` over tokenized chunk text (lowercase, keep numbers and currency symbols as tokens because financial queries depend on them). Pickle to `bm25.pkl`.
- `search(query, k)`: run both, fuse with **reciprocal rank fusion** (k=60), return top-k chunk ids with scores.

### Acceptance
- Index build for a 150-page report: under 3 minutes on the target laptop.
- `cli.py ask --retrieve-only "<question>"` prints the top 5 chunks (id, page, section path, first 150 chars).
- Test: a handful of known queries return the expected chunk in top 5.

## 8. Phase 3: Graph (`graph.py`)

Build with **networkx** (MultiDiGraph), persist as `graph.json` (node-link format). **No LLM in this phase.** Reuse `embeddings.npy` for similarity edges.

### Nodes
| type | id | attrs |
|---|---|---|
| `doc` | `doc` | pdf hash, title |
| `section` | `s:<hash of section_path>` | title, level, path |
| `chunk` | chunk id | type, page_start, page_end, note_id |
| `entity` | `e:<kind>:<normalized name>` | kind, name |

### Edges
| edge | from, to | how |
|---|---|---|
| `CHILD_OF` | section, parent section | from `section_path` |
| `CONTAINS` | section, chunk | chunk's last path element |
| `NEXT` | chunk, chunk | reading order within the document |
| `REFERS_TO` | chunk, chunk(s) | chunk.refs matched against other chunks' `note_id` |
| `DESCRIBES` | text chunk, table chunk | text chunk directly before a table in the same section |
| `SIMILAR_TO` | chunk, chunk | kNN from embeddings: k=5, cosine ≥ 0.75, skip pairs already linked by NEXT, store `weight` |
| `MENTIONS` | chunk, entity | spaCy NER (`ORG`) + a metric dictionary (revenue, net profit, EBITDA, total assets, total equity, EPS, cash flow, dividend, etc.) + segment names found in segment-reporting sections |

Keep the metric dictionary in a YAML file so the user can extend it. Skip plain years as entities (too noisy).

### Acceptance
- `cli.py inspect <hash> --graph` prints node/edge counts per type and 5 random `REFERS_TO` links with both endpoints' section titles, so a human can verify they make sense.
- Graph build under 2 minutes, no LLM calls.
- Test: every `refs` value with a matching `note_id` produced at least one `REFERS_TO` edge; unresolved refs are logged, not silently dropped.

## 9. Phase 4: Hybrid retrieval + graph expansion + answer (`retrieve.py`, `answer.py`)

### Retrieval flow
1. Hybrid search, top 8 chunks (seeds).
2. **Graph expansion** from the seeds, 1 hop, priority order: `REFERS_TO` > `DESCRIBES` (text↔table) > `CONTAINS` siblings (same section, nearest by page) > `SIMILAR_TO`. Add at most 6 chunks; dedupe.
3. Optional rerank of the combined set with `BAAI/bge-reranker-base`, behind a config flag (off by default; it is slow on this CPU). Keep the top 5.
4. Trim context to about 2,500 tokens total. Always include section path and page above each chunk.

### Answering
- Call Ollama `/api/chat` with `model=FINRAG_LLM`, `options: {num_ctx: 4096, temperature: 0.1}`, streaming to the terminal.
- System prompt (keep it strict):
  > Answer only from the provided context. Cite sources as [chunk_id, p.N]. If the context does not contain the answer, say so. Do not guess numbers. If a number is needed, quote it exactly as written in the context together with its unit and year.
- `cli.py ask "<question>"` prints the answer, then the list of cited chunks with pages. `--debug` also prints seeds vs expanded chunks, so the graph's contribution is visible.

### Acceptance
- A narrative question ("What are the main risks?", "How did the company explain the margin change?") returns a cited, grounded answer in under about 60 seconds on the laptop.
- With `--debug`, expanded chunks are visibly relevant (e.g., the referenced note appears when a chunk says "see Note 14").

## 10. Phase 5: Structured tables for numeric questions (`tables.py`)

- From every `type == "table"` chunk, load `rows` into SQLite (`tables.sqlite`): table id, chunk id, page, section path, caption (heading), row label, column header, raw cell, parsed value, unit/scale, year (if found in the column header).
- Number parsing: `(1,234)` is negative; strip `Rs.`, `$`, `%`, commas; detect scale from nearby text ("in thousands", "in millions", "Rs. in 000").
- Simple routing in `ask`: if the question is numeric (contains how much, total, ratio, growth, % change, a metric name + year), first look up matching rows (fuzzy match on row label + year column) and compute in Python. Pass the exact retrieved figures plus the computation into the LLM prompt for phrasing only. The LLM must not do arithmetic.
- If no confident match, fall back to the Phase 4 path and say that the answer came from text, not a verified table cell.

### Acceptance
- On 10 numeric questions the user provides (e.g., "Total revenue 2023?", "Net profit growth vs 2022?"), answers match the report exactly, with page citations.

## 11. Phase 6: Evaluation (`eval/questions.yaml`, `cli.py eval`)

- Ask the user for 15-20 questions about their report, each with the page where the answer is, and for numeric ones, the expected value.
- `cli.py eval` reports, per question: was a gold page in the top 5 seeds, and in the final context? Run it with and without graph expansion and print the difference. This is how we find out whether the graph helps.
- Keep the results as a small markdown table in `eval/results.md`.

## 12. Phase 7 (optional, only if the user asks): LLM relation extraction

Overnight batch, **not** part of the default pipeline.
- Only on selected sections (related-party transactions, segment reporting, risk factors, subsidiaries).
- Per chunk, ask the Ollama model for JSON triples `{subject, relation, object}` with the source chunk id; validate JSON, retry once, skip on failure.
- Checkpoint to `relations.jsonl` after each chunk so it can resume. Add results to the graph as `RELATION` edges carrying provenance (`chunk_id`).
- Expect about 20-60 seconds per chunk on this CPU. Print an ETA at the start.

## 13. Working rules for you, the agent

1. Work in the phase order above. One phase at a time, commit after each, then stop and report: what you built, how to run it, test results, any deviations.
2. Do not change the chunk schema in section 6 without telling the user and updating this file.
3. Do not add new dependencies without saying why. No faiss, no cloud SDKs, no heavy graph databases unless asked.
4. Log timings per stage. Anything slower than the budgets above is a bug to report, not to ignore.
5. Prefer simple, readable code over abstractions. Type hints, small functions, docstrings only where behavior is non-obvious.
6. If real-report behavior differs from what this document assumes (heading detection wrong, tables missed, scanned pages), stop and show the user concrete examples instead of silently working around it.
7. Keep README short: setup, the four CLI commands, and the data layout.

## 14. Inputs you need from the user

- The annual report PDF placed at `data/raw/`.
- Confirmation of Python 3.11 installed and Ollama running (`ollama list` shows `qwen2.5:3b`).
- After Phase 1: the user's review of the section tree.
- Before Phase 6: the question list.

## 15. Definition of done (MVP)

`ingest` then `ask` works end to end on the user's report: structured chunks, hybrid retrieval, graph expansion that demonstrably surfaces linked notes and tables, cited narrative answers from the local 3B model, exact figures for numeric questions from table data, and an eval table showing retrieval quality with and without the graph.
