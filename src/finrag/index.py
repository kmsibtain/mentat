import pickle
import re

import numpy as np
from rank_bm25 import BM25Okapi

from . import config

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokens(text):
    return re.findall(r"\d+(?:[,.]\d+)*|[^\W\d_]+|[$€£¥₹%]", text.casefold())


def encoder():
    from sentence_transformers import SentenceTransformer

    print(f"Loading {config.EMBED} on CPU. The first load may download the model.", flush=True)
    return SentenceTransformer(config.EMBED, device="cpu")


def build(directory, chunks, model=None):
    vectors = directory / "embeddings.npy"
    order = directory / "embedding_ids.json"
    sparse = directory / "bm25.pkl"
    ids = [chunk["id"] for chunk in chunks]
    if not (vectors.exists() and order.exists()):
        model = model if model is not None else encoder()
        passages = [" > ".join(chunk["section_path"]) + "\n" + chunk["text"] for chunk in chunks]
        matrix = model.encode(passages, batch_size=32, normalize_embeddings=True)
        with config.atomic_path(vectors) as temporary, temporary.open("wb") as handle:
            np.save(handle, np.asarray(matrix, dtype=np.float32), allow_pickle=False)
        config.save_json(order, ids)
    if not sparse.exists():
        bm25 = BM25Okapi([tokens(chunk["text"]) or [""] for chunk in chunks])
        with config.atomic_path(sparse) as temporary, temporary.open("wb") as handle:
            pickle.dump(bm25, handle)


class Index:
    def __init__(self, directory, model=None):
        self.ids = config.read_json(directory / "embedding_ids.json")
        self.matrix = np.load(directory / "embeddings.npy", allow_pickle=False)
        with (directory / "bm25.pkl").open("rb") as handle:
            self.bm25 = pickle.load(handle)
        self.model = model if model is not None else encoder()

    def search(self, query, k):
        vector = self.model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
        dense = self.matrix @ vector
        sparse = self.bm25.get_scores(tokens(query))
        ordering = np.argsort(-dense, kind="stable")
        scores = {int(i): 1 / (60 + rank) for rank, i in enumerate(ordering, 1)}
        lexical = [int(i) for i in np.argsort(-sparse, kind="stable") if sparse[i] != 0]
        for rank, i in enumerate(lexical, 1):
            scores[i] += 1 / (60 + rank)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [(self.ids[i], scores[i]) for i in ranked[:k]]
