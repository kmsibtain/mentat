import hashlib
import logging
import re
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import yaml

from . import config


def metrics():
    path = Path(__file__).with_name("metrics.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save(graph, path):
    config.save_json(path, nx.node_link_data(graph, edges="edges"))


def load(directory):
    return nx.node_link_graph(config.read_json(directory / "graph.json"), edges="edges")


def build(directory, chunks):
    path = directory / "graph.json"
    if path.exists():
        return
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    graph = nx.MultiDiGraph()
    title = config.read_json(directory / "document.json")["title"]
    graph.add_node("doc", kind="doc", pdf_hash=directory.name, title=title)
    notes = defaultdict(list)
    previous = None

    def edge(source, target, kind, **attrs):
        graph.add_edge(source, target, key=kind, type=kind, **attrs)

    for chunk in chunks:
        parent = "doc"
        for level, heading in enumerate(chunk["section_path"], 1):
            prefix = chunk["section_path"][:level]
            section = "s:" + hashlib.sha256("\x00".join(prefix).encode("utf-8")).hexdigest()
            graph.add_node(section, kind="section", title=heading, level=level, path=prefix)
            edge(section, parent, "CHILD_OF")
            parent = section
        identifier = chunk["id"]
        graph.add_node(identifier, kind="chunk", **{
            key: chunk[key] for key in ("type", "page_start", "page_end", "note_id") if key in chunk
        })
        edge(parent, identifier, "CONTAINS")
        if chunk.get("note_id"):
            notes[chunk["note_id"]].append(identifier)
        if previous:
            edge(previous["id"], identifier, "NEXT")
            if (previous["type"] == "text" and chunk["type"] == "table"
                    and previous["section_path"] == chunk["section_path"]):
                edge(previous["id"], identifier, "DESCRIBES")
        previous = chunk

    for chunk in chunks:
        for number in chunk["refs"]:
            targets = [target for target in notes[number] if target != chunk["id"]]
            if not notes[number]:
                logging.warning("%s has an unresolved reference to Note %s", chunk["id"], number)
            for target in targets or ([chunk["id"]] if notes[number] else []):
                edge(chunk["id"], target, "REFERS_TO")

    ids = config.read_json(directory / "embedding_ids.json")
    vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
    for index, identifier in enumerate(ids):
        weights = vectors @ vectors[index]
        count = 0
        for neighbor in np.argsort(-weights, kind="stable"):
            if weights[neighbor] < .75 or count == 5:
                break
            target = ids[neighbor]
            if identifier == target or graph.has_edge(identifier, target, "NEXT") or graph.has_edge(target, identifier, "NEXT"):
                continue
            edge(identifier, target, "SIMILAR_TO", weight=float(weights[neighbor]))
            count += 1

    dictionary = metrics()
    documents = nlp.pipe((chunk["text"] for chunk in chunks), batch_size=16)
    for chunk, document in zip(chunks, documents, strict=True):
        entities = [("org", ent.text) for ent in document.ents if ent.label_ == "ORG"]
        for name, aliases in dictionary.items():
            if any(re.search(r"\b" + re.escape(alias) + r"\b", chunk["text"], re.I) for alias in aliases):
                entities.append(("metric", name))
        if chunk["type"] == "table" and any("segment" in heading.casefold() for heading in chunk["section_path"]):
            labels = [row[0] for row in chunk["rows"][1:] if row]
            labels.extend(chunk["rows"][0][1:])
            entities.extend(("segment", label) for label in labels
                            if re.fullmatch(r"[A-Za-z][A-Za-z &/-]{2,60}", label)
                            and not re.search(r"\b(total|year|revenue|profit|assets|liabilities)\b", label, re.I))
        for kind, name in entities:
            normalized = " ".join(name.casefold().split())
            if not normalized or normalized.isdecimal():
                continue
            identifier = f"e:{kind}:{normalized}"
            graph.add_node(identifier, kind="entity", entity_kind=kind, name=name)
            edge(chunk["id"], identifier, "MENTIONS")
    save(graph, path)
