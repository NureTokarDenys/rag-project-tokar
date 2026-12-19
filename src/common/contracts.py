"""Contracts between the components of the RAG system (lab 1 design).

A contract is what one component may assume about the output of another. Every component reads and writes
only these structures, so a component can be replaced (e.g. Chroma -> FAISS) without touching the others.

    ingest      -> Document, Chunk          (lab 2)
    embeddings  -> vector per Chunk          (lab 3)
    retrieval   -> list[RetrievedChunk]      (labs 3-4)
    generation  -> Answer                    (lab 4)
    evaluation  reads all of them            (labs 3, 5)
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """One arXiv abstract after cleaning."""
    doc_id: str                 # arXiv identifier, e.g. "2501.01234" (stable, used for citations)
    title: str
    text: str                   # cleaned abstract, UTF-8, no markup, at least min_document_chars long
    authors: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    published: str = ""         # ISO date
    url: str = ""               # https://arxiv.org/abs/<doc_id>


@dataclass(frozen=True)
class Chunk:
    """A piece of a Document that is indexed on its own."""
    chunk_id: str               # stable global id: "<doc_id>#<position>", e.g. "2501.01234#0"
    doc_id: str
    position: int               # 0-based number of the chunk inside its document
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Output of a retriever: a chunk with its score and rank for one query."""
    chunk: Chunk
    score: float                # similarity (dense), BM25 score (sparse) or RRF score (hybrid)
    rank: int                   # 1 = best
    source: str = "dense"       # "dense" | "bm25" | "hybrid"


@dataclass
class Answer:
    """Output of the generation step, after validation of the citations."""
    query: str
    text: str                   # answer text with citations like [1], [2]
    cited_chunk_ids: list[str]  # every id MUST belong to the chunks retrieved for this query
    status: str = "answered"    # "answered" | "refused" (not enough context) | "uncertain" (contract violated)
                                # | "blocked" (prompt injection filter, lab 5)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    attempts: int = 0           # model calls; 0 = refused before generation
    notes: list[str] = field(default_factory=list)  # why the answer was refused or marked uncertain
