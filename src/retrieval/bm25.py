import re

import numpy as np
from rank_bm25 import BM25Okapi

from common import config, jsonl
from common.contracts import Chunk, RetrievedChunk

STOP = set("""a about after all also an and any are as at be been being between but by can could did do does
for from had has have how however i if in into is it its may more most no not of on or our over such than that
the their them then there these they this those through to under up was we were what when where which while
who why will with without would you""".split())


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    # crude plural folding: "rerankers" should match "reranker"
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOP]


def load_chunks(cfg):
    return [Chunk(**c) for c in jsonl.read(config.project_path(cfg["corpus"]["chunks_path"]))]


class BM25Retriever:
    def __init__(self, cfg, chunks=None):
        r = cfg["retrieval"]
        self.chunks = chunks or load_chunks(cfg)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks], k1=r["bm25_k1"], b=r["bm25_b"])

    def search(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [RetrievedChunk(self.chunks[i], float(scores[i]), r, "bm25")
                for r, i in enumerate(top, 1) if scores[i] > 0]
