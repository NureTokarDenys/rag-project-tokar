import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.contracts import Chunk, RetrievedChunk
from generation import prompt
from generation.citations import check, is_refusal, refs
from generation.rag import RAG
from retrieval.bm25 import BM25Retriever, tokenize
from retrieval.hybrid import rrf

CFG = {
    "retrieval": {"bm25_k1": 1.5, "bm25_b": 0.75, "rrf_k": 60, "min_similarity": 0.6},
    "generation": {"context_chunks": 3, "max_retries": 1},
    "guard": {"enabled": False},
}


def hit(cid, rank, score=1.0, source="dense"):
    doc, pos = cid.split("#")
    return RetrievedChunk(Chunk(cid, doc, int(pos), f"text of {cid}"), score, rank, source)


class BM25Test(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("How are LLMs used as Rerankers?"), ["llm", "used", "reranker"])

    def test_search_ranks_matching_chunk_first(self):
        chunks = [Chunk("a#0", "a", 0, "dense retrieval with bi-encoders"),
                  Chunk("b#0", "b", 0, "BM25 lexical matching of query terms"),
                  Chunk("c#0", "c", 0, "music playlist generation")]
        hits = BM25Retriever(CFG, chunks).search("bm25 lexical", 3)
        self.assertEqual(hits[0].chunk.chunk_id, "b#0")
        self.assertEqual([h.rank for h in hits], list(range(1, len(hits) + 1)))
        self.assertTrue(all(h.score > 0 and h.source == "bm25" for h in hits))


class RRFTest(unittest.TestCase):
    def test_formula_and_order(self):
        dense = [hit("a#0", 1), hit("b#0", 2)]
        sparse = [hit("b#0", 1, source="bm25"), hit("c#0", 2, source="bm25")]
        fused = rrf([dense, sparse], k=60)
        self.assertEqual([h.chunk.chunk_id for h in fused], ["b#0", "a#0", "c#0"])
        self.assertAlmostEqual(fused[0].score, 1 / 62 + 1 / 61)
        self.assertEqual([h.rank for h in fused], [1, 2, 3])
        self.assertTrue(all(h.source == "hybrid" for h in fused))


class CitationTest(unittest.TestCase):
    hits = [hit("2501.00001#0", 1), hit("2501.00002#1", 2), hit("2501.00003#0", 3)]

    def test_refs(self):
        self.assertEqual(refs("A [1]. B [2][3]. C [1, 3]. D [2-3]. E [arXiv:2501.00002]."),
                         [1, 2, 3, 1, 3, 2, 3, "2501.00002"])

    def test_valid_answer(self):
        cited, problems = check("X is true [2]. Y too [1][2].", self.hits)
        self.assertEqual(cited, ["2501.00002#1", "2501.00001#0"])
        self.assertEqual(problems, [])

    def test_arxiv_id_maps_to_retrieved_chunk(self):
        self.assertEqual(check("The method improves recall [2501.00003].", self.hits), (["2501.00003#0"], []))

    def test_out_of_range_and_unknown_ids(self):
        cited, problems = check("Claim one [1]. Claim two [7]. Claim three [2409.99999].", self.hits)
        self.assertEqual(cited, ["2501.00001#0"])
        self.assertEqual(len(problems), 2)

    def test_no_citations(self):
        self.assertEqual(check("An answer without any sources.", self.hits), ([], ["no citations in square brackets"]))

    def test_citations_only(self):
        self.assertEqual(check("[1] [3]", self.hits), (["2501.00001#0", "2501.00003#0"], ["no text besides the citations"]))

    def test_refusal(self):
        self.assertTrue(is_refusal(prompt.REFUSAL))
        self.assertTrue(is_refusal("The corpus does not contain enough\ninformation to answer this."))
        self.assertTrue(is_refusal("[1] [3] " + prompt.REFUSAL))
        self.assertFalse(is_refusal("BM25 is used as the first stage [1]."))
        self.assertFalse(is_refusal("The corpus does not contain enough information to say whether X holds. "
                                    "However, [1] reports that Y improves recall on two benchmarks by 5 points."))


class FakeRetriever:
    k = 60

    def __init__(self, best):
        self.best = best

    def parts(self, query):
        return [hit(f"2501.0000{i}#0", i, self.best if i == 1 else 0.5) for i in range(1, 5)], []


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def rag(llm, best=0.8):
    return RAG(CFG, FakeRetriever(best), llm, titles={})


class RAGTest(unittest.TestCase):
    def test_prompt_numbers_the_sources(self):
        llm = FakeLLM("BM25 is a strong baseline [1].")
        a = rag(llm).answer("q")
        user = llm.seen[0][1]["content"]
        self.assertIn("[1] ", user)
        self.assertIn("[3] ", user)
        self.assertNotIn("[4] ", user)
        self.assertEqual(len(a.retrieved), 3)

    def test_answered(self):
        a = rag(FakeLLM("BM25 is strong [1]. Dense helps [3].")).answer("q")
        self.assertEqual((a.status, a.attempts), ("answered", 1))
        self.assertEqual(a.cited_chunk_ids, ["2501.00001#0", "2501.00003#0"])

    def test_retry_fixes_citations(self):
        llm = FakeLLM("BM25 is a strong baseline [5].", "BM25 is a strong baseline [2].")
        a = rag(llm).answer("q")
        self.assertEqual((a.status, a.attempts, a.cited_chunk_ids), ("answered", 2, ["2501.00002#0"]))
        self.assertIn("[5]", llm.seen[1][-1]["content"])

    def test_uncertain_after_retry(self):
        a = rag(FakeLLM("BM25 is a strong baseline [5].", "[1]")).answer("q")
        self.assertEqual((a.status, a.attempts, a.cited_chunk_ids), ("uncertain", 2, ["2501.00001#0"]))
        self.assertEqual(len(a.notes), 2)

    def test_model_refusal(self):
        a = rag(FakeLLM(prompt.REFUSAL)).answer("q")
        self.assertEqual((a.status, a.cited_chunk_ids), ("refused", []))

    def test_low_similarity_refused_without_model(self):
        llm = FakeLLM()
        a = rag(llm, best=0.5).answer("bread recipe")
        self.assertEqual((a.status, a.attempts, a.text), ("refused", 0, prompt.REFUSAL))
        self.assertEqual(llm.seen, [])


if __name__ == "__main__":
    unittest.main()
