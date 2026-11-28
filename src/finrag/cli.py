import logging
import random
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Optional

import requests
import typer
import yaml

from . import answer, config, graph, index, parse_chunk, retrieve, tables

app = typer.Typer(no_args_is_help=True)


def fail(message):
    typer.echo(message, err=True)
    raise typer.Exit(1)


@contextmanager
def timed(stage):
    start = perf_counter()
    yield
    typer.echo(f"{stage} finished in {perf_counter() - start:.1f}s.")


def document_directory(identifier=None, required=("chunks.jsonl",)):
    root = config.DATA / "processed"
    if identifier is None:
        latest = config.DATA / "latest.json"
        if not latest.is_file():
            fail("No report selected. Run ingest first or pass --doc.")
        identifier = config.read_json(latest)["hash"]
    if not re.fullmatch(r"[0-9a-fA-F]{1,64}", identifier):
        fail("Pass a PDF hash or its unique prefix.")
    matches = [path for path in root.glob(identifier.lower() + "*") if path.is_dir()]
    if len(matches) != 1:
        fail(f"Document hash {identifier} did not identify exactly one report.")
    missing = [name for name in required if not (matches[0] / name).is_file()]
    if missing:
        fail("Run ingest to finish building this report. Missing " + ", ".join(missing))
    return matches[0]


@app.command()
def ingest(pdf: Path, chunks_only: bool = typer.Option(False, help="Stop after parsing for section review.")):
    """Build cached artifacts for a report."""
    if not pdf.is_file():
        fail(f"PDF not found: {pdf}")
    identifier = config.pdf_hash(pdf)
    directory = config.DATA / "processed" / identifier
    directory.mkdir(parents=True, exist_ok=True)
    model = None

    def get_model():
        nonlocal model
        if model is None:
            model = index.encoder()
        return model

    try:
        if not (directory / "chunks.jsonl").is_file():
            with timed("Parsing and chunking"):
                parse_chunk.build(pdf, directory, get_model)
        if not chunks_only:
            chunks = config.load_chunks(directory)
            if any(not (directory / name).exists() for name in ("embeddings.npy", "embedding_ids.json", "bm25.pkl")):
                with timed("Dense and BM25 indexing"):
                    index.build(directory, chunks, model)
            model = None
            if not (directory / "graph.json").is_file():
                with timed("Graph building"):
                    graph.build(directory, chunks)
            if not (directory / "tables.sqlite").is_file():
                with timed("Table indexing"):
                    tables.build(directory, chunks)
            config.save_json(config.DATA / "latest.json", {"hash": identifier})
    except (OSError, ValueError, RuntimeError) as error:
        fail(str(error))
    typer.echo(identifier)


@app.command()
def inspect(identifier: str, sections: bool = False, sample: int = typer.Option(0, min=0),
            graph_summary: bool = typer.Option(False, "--graph")):
    """Review section paths, sampled chunks, or graph edges."""
    directory = document_directory(identifier)
    chunks = config.load_chunks(directory)
    by_id = {chunk["id"]: chunk for chunk in chunks}
    if sections or not (sample or graph_summary):
        counts = Counter()
        for chunk in chunks:
            path = chunk["section_path"]
            for length in range(1, len(path) + 1):
                counts[tuple(path[:length])] += 1
        for path, count in sorted(counts.items()):
            typer.echo("  " * (len(path) - 1) + f"{path[-1]} ({count})")
    for chunk in random.sample(chunks, min(sample, len(chunks))):
        typer.echo(f'{chunk["id"]} p.{retrieve.page_label(chunk)} ' + " > ".join(chunk["section_path"]))
        typer.echo(chunk["text"])
    if graph_summary:
        if not (directory / "graph.json").exists():
            fail("Run full ingest before inspecting the graph.")
        network = graph.load(directory)
        typer.echo(f'Nodes: {dict(Counter(attrs["kind"] for _, attrs in network.nodes(data=True)))}')
        typer.echo(f'Edges: {dict(Counter(kind for _, _, kind in network.edges(keys=True)))}')
        refs = [(start, end) for start, end, kind in network.edges(keys=True) if kind == "REFERS_TO"]
        for start, end in random.sample(refs, min(5, len(refs))):
            typer.echo(f'{start} ({by_id[start]["section_path"][-1]}) -> '
                       f'{end} ({by_id[end]["section_path"][-1]})')


INDEX_FILES = ("chunks.jsonl", "embedding_ids.json", "embeddings.npy", "bm25.pkl")


@app.command()
def ask(question: str, doc: Optional[str] = typer.Option(None), retrieve_only: bool = False,
        debug: bool = False):
    """Ask about the latest fully ingested report or select one with --doc."""
    required = INDEX_FILES if retrieve_only else (*INDEX_FILES, "graph.json", "tables.sqlite")
    directory = document_directory(doc, required)
    chunks = {chunk["id"]: chunk for chunk in config.load_chunks(directory)}
    evidence = None
    numeric = not retrieve_only and tables.is_numeric(question)
    if numeric:
        evidence = tables.lookup(directory, question)
    selected = list(chunks.values())
    if evidence is None:
        with timed("Retrieval"):
            search = index.Index(directory)
            seeds = [identifier for identifier, _ in search.search(question, 8)]
            del search
            if retrieve_only:
                for identifier in seeds[:5]:
                    chunk = chunks[identifier]
                    typer.echo(f'{identifier} p.{retrieve.page_label(chunk)} '
                               + " > ".join(chunk["section_path"]) + " | " + chunk["text"][:150])
                return
            expanded = retrieve.expand(graph.load(directory), seeds)
            evidence, selected = retrieve.select(question, seeds, expanded, chunks)
        if debug:
            typer.echo(f"Seeds: {', '.join(seeds)}")
            typer.echo(f"Expanded: {', '.join(expanded)}")
            typer.echo("Context: " + ", ".join(chunk["id"] for chunk in selected))
        if numeric:
            typer.echo("Answer based on retrieved context. No matching table cell could be verified.")
        structured = False
    else:
        structured = True
        typer.echo("Verified table values")
        typer.echo(evidence)
        if debug:
            typer.echo("Structured table lookup supplied the context.")
    try:
        with timed("Ollama answer"):
            response = answer.stream(question, evidence, structured)
    except (requests.RequestException, ValueError) as error:
        message = f"Ollama answer unavailable. Check that Ollama is running with {config.LLM}. {error}"
        if not structured:
            fail(message)
        typer.echo(message, err=True)
        response = evidence
    typer.echo("Sources")
    answer.sources(evidence if structured else response, {chunk["id"]: chunk for chunk in selected})


def page_hit(chunks, pages):
    return any(chunk["page_start"] <= page <= chunk["page_end"] for chunk in chunks for page in pages)


@app.command("eval")
def evaluate(doc: Optional[str] = typer.Option(None), questions: Path = Path("eval/questions.yaml"),
             output: Path = Path("eval/results.md")):
    """Compare gold-page recall with and without graph expansion."""
    directory = document_directory(doc, (*INDEX_FILES, "graph.json"))
    if not questions.is_file():
        fail(f"Question file not found: {questions}")
    items = yaml.safe_load(questions.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        fail("Add report-specific questions and PDF page numbers to the YAML file first.")
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("question"), str)
                or not item["question"].strip() or not isinstance(item.get("pages"), list)
                or not item["pages"] or any(type(page) is not int or page < 1 for page in item["pages"])):
            fail("Each question needs a question string and a nonempty list of positive PDF pages.")
    chunks = {chunk["id"]: chunk for chunk in config.load_chunks(directory)}
    network = graph.load(directory)
    with timed("Evaluation retrieval"):
        search = index.Index(directory)
        seed_lists = [[identifier for identifier, _ in search.search(item["question"], 8)] for item in items]
        del search
    reranker = None
    if config.RERANK:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder("BAAI/bge-reranker-base", device="cpu")
    lines = ["| Question | Gold pages | Top 5 seeds | Without graph | With graph | Expected value |",
             "| --- | --- | --- | --- | --- | --- |"]
    totals = [0, 0, 0]
    for item, seeds in zip(items, seed_lists, strict=True):
        question, pages = item["question"], item["pages"]
        _, without = retrieve.select(question, seeds, [], chunks, reranker)
        _, with_graph = retrieve.select(question, seeds, retrieve.expand(network, seeds), chunks, reranker)
        hits = [page_hit([chunks[identifier] for identifier in seeds[:5]], pages),
                page_hit(without, pages), page_hit(with_graph, pages)]
        totals = [total + hit for total, hit in zip(totals, hits)]
        label = " ".join(question.split()).replace("|", r"\|")
        expected = str(item.get("expected_value", "")).replace("|", r"\|").replace("\n", " ")
        results = " | ".join("yes" if hit else "no" for hit in hits)
        lines.append(f"| {label} | {', '.join(map(str, pages))} | {results} | {expected} |")
    counts = " | ".join(f"{total}/{len(items)}" for total in totals)
    lines.append(f"| **Total** | | {counts} | |")
    lines.extend(["", f"Graph delta: {totals[2] - totals[1]:+d} of {len(items)} questions."])
    output.parent.mkdir(parents=True, exist_ok=True)
    result = "\n".join(lines) + "\n"
    with config.atomic_path(output) as temporary:
        temporary.write_text(result, encoding="utf-8")
    typer.echo(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    app()
