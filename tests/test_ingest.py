import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.contracts import Document
from ingest.chunking import chunk_document, split_words
from ingest.clean import clean_corpus, clean_text, strip_version


def raw(id, summary, title="Title"):
    return {"id": id, "title": title, "summary": summary, "authors": [], "categories": ["cs.IR"],
            "published": "2025-01-02T00:00:00Z"}


class CleanTest(unittest.TestCase):
    def test_tags_entities_whitespace(self):
        self.assertEqual(clean_text("A <i>dense</i>\n  retriever &amp; BM25"), "A dense retriever & BM25")

    def test_angle_brackets_in_content_are_kept(self):
        for s in ["p < 0.05 and $a<b$", "a <think> step", "<query, passage> pairs"]:
            self.assertEqual(clean_text(s), s)

    def test_latex_formatting_is_unwrapped(self):
        self.assertEqual(clean_text(r"\underline{C}ounterfactual \textbf{\emph{Rec}}"), "Counterfactual Rec")
        self.assertEqual(clean_text(r"$O(n \log n)$"), r"$O(n \log n)$")

    def test_unicode_is_composed(self):
        self.assertEqual(clean_text("Müller"), "Müller")

    def test_version(self):
        self.assertEqual(strip_version("2501.01234v3"), "2501.01234")

    def test_short_and_duplicate_documents_are_dropped(self):
        long = "x" * 120
        docs, stats = clean_corpus([raw("1v1", long), raw("1v2", long), raw("2v1", "too short")], 100)
        self.assertEqual([d.doc_id for d in docs], ["1"])
        self.assertEqual((stats["duplicates"], stats["too_short"]), (1, 1))


class ChunkTest(unittest.TestCase):
    def test_overlap(self):
        parts = split_words(list(range(25)), 10, 2)
        self.assertEqual([p[0] for p in parts], [0, 8, 16])
        self.assertEqual(parts[1][:2], parts[0][-2:])
        self.assertEqual(parts[-1][-1], 24)

    def test_short_text_is_one_chunk(self):
        self.assertEqual(split_words(list(range(5)), 10, 2), [list(range(5))])

    def test_exact_fit_has_no_tail(self):
        self.assertEqual(len(split_words(list(range(18)), 10, 2)), 2)

    def test_chunk_ids(self):
        doc = Document(doc_id="2501.1", title="T", text=" ".join(["w"] * 300))
        chunks = chunk_document(doc, 200, 30)
        self.assertEqual([c.chunk_id for c in chunks], ["2501.1#0", "2501.1#1"])
        self.assertTrue(all(c.doc_id == "2501.1" for c in chunks))
        self.assertEqual(chunks[0].text.split()[0], "T.")


if __name__ == "__main__":
    unittest.main()
