# Windows setup and acceptance checks

Run from the repository root in PowerShell on Windows 10 or 11. Use a text-based annual report. Citations use one-based PDF pages, which can differ from printed page numbers.

## Install when ready

Install Python 3.11 and Ollama if missing. Open a new terminal afterward and return to the repository root.

~~~powershell
winget install Python.Python.3.11
winget install Ollama.Ollama
~~~

Use the Python and Ollama installers if winget is unavailable. Keeping the repo near the drive root helps avoid Windows path length issues.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip wheel
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
ollama pull qwen2.5:3b
ollama list
~~~

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry. If Ollama is unreachable, run `ollama serve` in another terminal. The default model is the 3B Q4 variant. After a successful install, run `python -m pip freeze` to record the resolved versions.

## Configure the PowerShell session

~~~powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'src')
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:FINRAG_LLM = 'qwen2.5:3b'
$env:FINRAG_EMBED = 'BAAI/bge-small-en-v1.5'
$env:FINRAG_DATA = './data'
New-Item -ItemType Directory -Force data/raw
~~~

Copy your report to `data/raw/report.pdf` or substitute its filename below. The first embedding model load downloads about 130 MB. The app disables Hugging Face telemetry. After a full ingest has cached the model, set `$env:HF_HUB_OFFLINE = '1'` for offline use. If you enable the optional CPU reranker with `$env:FINRAG_RERANK = '1'`, cache it with an online query first. Repeat the environment settings in new terminals.

## Review and ingest the report

~~~powershell
python -m pytest
python -m finrag.cli ingest data/raw/report.pdf --chunks-only
$reportHash = '<paste the hash printed by ingest>'
python -m finrag.cli inspect $reportHash --sections --sample 5
~~~

Compare the section tree with the report and check that tables have the expected heading and page. The parsing target is under five minutes, excluding model download. A scanned PDF requires a text-based copy.

To tune the parser, adjust `FINRAG_HEADING_RATIO` (default 1.15), set `FINRAG_BOLD_HEADINGS` to 0, or set `FINRAG_TEXT_TABLES` to 1 for borderless tables. Use syntax such as `$env:FINRAG_HEADING_RATIO = '1.20'`. The cache is keyed by PDF content. For a tuning run, point `FINRAG_DATA` at a fresh directory under data, such as `./data/tuning`, and pass the same PDF path.

~~~powershell
python -m finrag.cli ingest data/raw/report.pdf
python -m finrag.cli ask --retrieve-only "What are the main risks?"
python -m finrag.cli inspect $reportHash --graph
python -m finrag.cli ask --debug "What are the main risks?"
python -m finrag.cli ask "Total revenue 2023?"
python -m finrag.cli ask "Net profit growth from 2022 to 2023?"
~~~

Full ingest reuses reviewed chunks. For a 150-page report, aim for under three minutes for indexing and under two minutes for the graph. Check that a known answer appears in the top five results and that sampled note links land in the intended sections. Verify narrative citations and graph expansion, and aim for about 60 seconds for a narrative answer. Check ten numeric answers against the source cells, including years, units, and pages. The CLI prints verified figures and Python calculations alongside the Ollama answer.

Use `--doc $reportHash` with `ask` or `eval` to select an earlier report. Use trusted local caches because BM25 uses Python pickle.

## Evaluate retrieval

Add 15–20 questions and their gold PDF pages to `eval/questions.yaml`. Include quoted `expected_value` strings for numeric questions so the formatting and units survive YAML parsing.

~~~powershell
python -m finrag.cli eval
~~~

The command reports top-five seed hits and final-context hits with and without graph expansion. It saves the same comparison to `eval/results.md`. Use the expected values to check numeric answers against the report.
