"""Fixed-size chunking by words with overlap."""
from common.contracts import Chunk


def split_words(words, size, overlap):
    step = size - overlap
    parts, start = [], 0
    while True:
        parts.append(words[start:start + size])
        if start + size >= len(words):
            return parts
        start += step


def chunk_document(doc, size, overlap):
    # the title goes into the first chunk: it is often the best summary of the paper
    words = f"{doc.title}. {doc.text}".split()
    return [Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, position=i, text=" ".join(p))
            for i, p in enumerate(split_words(words, size, overlap))]
