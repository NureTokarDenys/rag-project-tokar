"""Cleaning of raw arXiv entries into Documents."""
import html
import re
import unicodedata

from common.contracts import Document

# Only real HTML tags are removed. Angle brackets in abstracts are usually content:
# "<think>", "<query, passage>", "<users, items, attributes>", "p<0.05".
TAG = re.compile(r"</?(?:a|b|i|u|em|strong|p|br|div|span|sub|sup|tt|code|pre|font|ul|ol|li)\b[^<>]*>", re.I)
# Authors highlight acronyms with LaTeX: "\underline{C}ounterfactual" must become "Counterfactual" for search.
# Math ($...$, \times, \log) is content and stays.
LATEX_FMT = re.compile(r"\\(?:textbf|textit|textsc|texttt|textrm|text|emph|underline)\{([^{}]*)\}")


def unwrap_latex(s):
    while True:
        res = LATEX_FMT.sub(r"\1", s)
        if res == s:
            return res
        s = res


def clean_text(s):
    s = unicodedata.normalize("NFC", s)
    s = html.unescape(s)
    s = TAG.sub(" ", s)
    s = unwrap_latex(s)
    s = s.replace("\u00ad", "")
    return " ".join(s.split())


def strip_version(arxiv_id):
    return re.sub(r"v\d+$", "", arxiv_id)


def to_document(raw):
    doc_id = strip_version(raw["id"])
    return Document(
        doc_id=doc_id,
        title=clean_text(raw["title"]),
        text=clean_text(raw["summary"]),
        authors=raw["authors"],
        categories=raw["categories"],
        published=raw["published"][:10],
        url=f"https://arxiv.org/abs/{doc_id}",
    )


def clean_corpus(entries, min_chars):
    """Returns the kept documents and counters of what was dropped or changed."""
    docs, seen = [], set()
    stats = {"raw": len(entries), "duplicates": 0, "too_short": 0, "html": 0, "entities": 0, "not_nfc": 0, "latex": 0,
             "whitespace": 0}
    for raw in entries:
        s = raw["title"] + raw["summary"]
        stats["whitespace"] += any(" ".join(raw[k].split()) != raw[k] for k in ("title", "summary"))
        stats["html"] += bool(TAG.search(s))
        stats["latex"] += bool(LATEX_FMT.search(s))
        stats["entities"] += html.unescape(s) != s
        stats["not_nfc"] += unicodedata.normalize("NFC", s) != s
        doc = to_document(raw)
        if doc.doc_id in seen:
            stats["duplicates"] += 1
            continue
        seen.add(doc.doc_id)
        if len(doc.text) < min_chars:
            stats["too_short"] += 1
            continue
        docs.append(doc)
    stats["kept"] = len(docs)
    return docs, stats
