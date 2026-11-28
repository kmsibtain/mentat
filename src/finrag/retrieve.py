from . import config

PRIORITY = {"REFERS_TO": 0, "DESCRIBES": 1, "CONTAINS": 2, "SIMILAR_TO": 3}


def expand(graph, seeds):
    candidates = {}
    for rank, seed in enumerate(seeds):
        page = graph.nodes[seed]["page_start"]

        def consider(target, kind):
            if target in seeds:
                return
            key = (PRIORITY[kind], rank, abs(graph.nodes[target]["page_start"] - page), target)
            if target not in candidates or key < candidates[target]:
                candidates[target] = key

        for _, target, kind in graph.out_edges(seed, keys=True):
            if kind in ("REFERS_TO", "DESCRIBES", "SIMILAR_TO"):
                consider(target, kind)
        for source, _, kind in graph.in_edges(seed, keys=True):
            if kind == "DESCRIBES":
                consider(source, kind)
            if kind == "CONTAINS":
                for _, sibling, relationship in graph.out_edges(source, keys=True):
                    if relationship == "CONTAINS":
                        consider(sibling, "CONTAINS")
    return sorted(candidates, key=candidates.get)[:6]


def page_label(chunk):
    first, last = chunk["page_start"], chunk["page_end"]
    return str(first) if first == last else f"{first}–{last}"


def context(chunks):
    remaining = 10000
    blocks = []
    included = []
    for chunk in chunks:
        heading = f'[{chunk["id"]}, p.{page_label(chunk)}] ' + " > ".join(chunk["section_path"])
        allowance = remaining - len(heading) - 3
        if allowance < 100:
            break
        body = chunk["text"]
        if len(body) > allowance:
            body = body[:allowance]
            if " " in body:
                body = body.rsplit(maxsplit=1)[0]
        blocks.append(heading + "\n" + body)
        included.append(chunk)
        remaining -= len(heading) + len(body) + 3
    return "\n\n".join(blocks), included


def select(question, seeds, expanded, chunks, reranker=None):
    if config.RERANK and reranker is None:
        from sentence_transformers import CrossEncoder

        print("Loading BAAI/bge-reranker-base on CPU. The first load may download the model.")
        reranker = CrossEncoder("BAAI/bge-reranker-base", device="cpu")
    if reranker is not None:
        ids = seeds + expanded
        scores = reranker.predict([(question, chunks[identifier]["text"]) for identifier in ids])
        ranked = sorted(zip(ids, scores), key=lambda item: item[1], reverse=True)
        ids = [identifier for identifier, _ in ranked]
    else:
        # Reserve up to two slots for graph neighbors when reranking is disabled.
        neighbors = expanded[:2]
        ids = seeds[:5 - len(neighbors)] + neighbors + seeds[5 - len(neighbors):]
    return context([chunks[identifier] for identifier in ids[:5]])
