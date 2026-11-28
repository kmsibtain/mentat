# mentat

Mentat answers questions about text-based annual reports locally on a CPU. It combines dense retrieval, BM25, and a graph of report sections and note references. SQLite supplies verified table figures and Python computes supported comparisons.

See [Windows setup and acceptance checks](README-SETUP.md) for installation, model downloads, and validation.

| CLI subcommand | Purpose |
| --- | --- |
| ingest | Parse and cache a PDF, its retrieval index, graph, and tables |
| inspect | Review sections, sample chunks, and graph links |
| ask | Answer a question about the most recently ingested report |
| eval | Compare gold-page retrieval with and without graph expansion |

Invoke each command with `python -m finrag.cli` after configuring the environment. Place PDFs in `data/raw/`. The pipeline stores generated artifacts under `data/processed/<pdf-sha256>/`.
