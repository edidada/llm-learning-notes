"""llmlab_ragmini: a minimal Retrieval-Augmented Generation pipeline.

Maps to docs/03-rag-and-vector-database.md.
"""

from .chunking import chunk_text
from .embedding import HashingEmbedder, tokenize
from .index import Bm25, Document, SearchResult, VectorIndex, cosine
from .pipeline import RagPipeline, build_prompt
from .rerank import lexical_overlap_rerank

__all__ = [
    "chunk_text",
    "HashingEmbedder",
    "tokenize",
    "Bm25",
    "Document",
    "SearchResult",
    "VectorIndex",
    "cosine",
    "RagPipeline",
    "build_prompt",
    "lexical_overlap_rerank",
]
