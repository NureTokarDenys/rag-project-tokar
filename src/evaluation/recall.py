def rank_of(relevant, ranked):
    """1-based position of `relevant` in `ranked`, None if it was not retrieved."""
    return ranked.index(relevant) + 1 if relevant in ranked else None


def recall_at_k(ranks, k):
    return sum(1 for r in ranks if r and r <= k) / len(ranks)


def mrr(ranks):
    return sum(1 / r for r in ranks if r) / len(ranks)


def doc_ranking(chunk_ids):
    """Chunk ranking -> document ranking: a document takes the place of its best chunk."""
    res = []
    for c in chunk_ids:
        d = c.split("#")[0]
        if d not in res:
            res.append(d)
    return res


def recall_set(relevant, ranked, k):
    """Share of the relevant ids found in the top-k (a query may have several relevant chunks)."""
    return len(set(relevant) & set(ranked[:k])) / len(relevant)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0
