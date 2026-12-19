from common.contracts import RetrievedChunk
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever


def rrf(lists, k=60):
    """Reciprocal Rank Fusion (Cormack et al., 2009): score(d) = sum over lists of 1 / (k + rank)."""
    scores, chunks = {}, {}
    for hits in lists:
        for h in hits:
            cid = h.chunk.chunk_id
            scores[cid] = scores.get(cid, 0) + 1 / (k + h.rank)
            chunks[cid] = h.chunk
    order = sorted(scores, key=scores.get, reverse=True)
    return [RetrievedChunk(chunks[c], scores[c], r, "hybrid") for r, c in enumerate(order, 1)]


class HybridRetriever:
    def __init__(self, cfg, dense=None, bm25=None):
        r = cfg["retrieval"]
        self.dense = dense or DenseRetriever(cfg)
        self.bm25 = bm25 or BM25Retriever(cfg)
        self.candidates = r["candidates"]
        self.k = r["rrf_k"]

    def parts(self, query):
        return self.dense.search(query, self.candidates), self.bm25.search(query, self.candidates)

    def search(self, query, k):
        return rrf(self.parts(query), self.k)[:k]
