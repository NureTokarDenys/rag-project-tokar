import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import config, jsonl
from embeddings.index import hnsw
from evaluation.recall import doc_ranking, mrr, rank_of, recall_at_k


class RecallTest(unittest.TestCase):
    def test_rank_of(self):
        self.assertEqual(rank_of("b", ["a", "b", "c"]), 2)
        self.assertIsNone(rank_of("x", ["a", "b"]))

    def test_recall_at_k(self):
        ranks = [1, 3, 7, None]
        self.assertEqual(recall_at_k(ranks, 1), 0.25)
        self.assertEqual(recall_at_k(ranks, 5), 0.5)
        self.assertEqual(recall_at_k(ranks, 10), 0.75)

    def test_mrr(self):
        self.assertAlmostEqual(mrr([1, 2, None, 4]), (1 + 0.5 + 0.25) / 4)

    def test_doc_ranking_keeps_best_chunk_position(self):
        self.assertEqual(doc_ranking(["a#1", "b#0", "a#0", "c#0"]), ["a", "b", "c"])


class EvalSetTest(unittest.TestCase):
    def setUp(self):
        self.cfg = config.load()
        self.evals = jsonl.read(config.project_path(self.cfg["evaluation"]["eval_set"]))

    def test_size_and_unique(self):
        self.assertTrue(15 <= len(self.evals) <= 25)
        self.assertEqual(len({e["id"] for e in self.evals}), len(self.evals))
        self.assertEqual(len({e["query"] for e in self.evals}), len(self.evals))

    def test_relevant_chunks_exist(self):
        ids = {c["chunk_id"] for c in jsonl.read(config.project_path(self.cfg["corpus"]["chunks_path"]))}
        for e in self.evals:
            self.assertIn(e["chunk_id"], ids, e["id"])


class HnswConfigTest(unittest.TestCase):
    def test_override(self):
        cfg = config.load()
        h = hnsw(cfg, ef_search=10)
        self.assertEqual(h["ef_search"], 10)
        self.assertEqual(h["space"], cfg["vector_store"]["distance"])


if __name__ == "__main__":
    unittest.main()
