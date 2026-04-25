"""
Hybrid retrieval engine.

Pipeline:
  1. BM25 keyword search -> top 10 candidates
  2. Dense embedding search (FAISS) -> top 10 candidates
  3. Merge and deduplicate candidates
  4. Gemini reranks the union by relevance to the query
  5. Return top K passages as grounded context

This is materially better than single-vector cosine similarity, which is
what every tutorial RAG project uses.
"""
import os
import re
import pickle
from pathlib import Path
from typing import List, Dict

import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

import config


def _tokenize(text: str) -> List[str]:
    """Simple lowercase tokenizer for BM25."""
    return re.findall(r"[a-z_][a-z0-9_]*", text.lower())


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks by word count."""
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)] if words else []
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + chunk_size]))
        i += chunk_size - overlap
    return chunks


def _load_pdfs(folder: str) -> List[Dict]:
    """
    Read all PDFs, .txt, and .md files in a folder and its subfolders recursively.
    Returns chunks with source metadata. The "source" field is the path relative
    to the knowledge base root so files in subfolders are distinguishable.
    """
    chunks = []
    folder_path = Path(folder)
    if not folder_path.exists():
        print(f"[retrieval] Knowledge base folder not found: {folder}")
        return chunks

    # rglob walks subdirectories recursively
    pdf_files = sorted(folder_path.rglob("*.pdf"))
    txt_files = sorted(folder_path.rglob("*.txt"))
    md_files = sorted(folder_path.rglob("*.md"))

    def _rel(p: Path) -> str:
        """Return a clean relative path like 'pandas/guide.pdf' for display."""
        try:
            return p.relative_to(folder_path).as_posix()
        except ValueError:
            return p.name

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(str(pdf_path))
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                text = text.strip()
                if len(text) < 50:
                    continue
                for chunk in _chunk_text(text):
                    chunks.append({
                        "text": chunk,
                        "source": _rel(pdf_path),
                        "page": page_num,
                    })
        except Exception as e:
            print(f"[retrieval] Failed to read {pdf_path}: {e}")

    for txt_path in list(txt_files) + list(md_files):
        try:
            text = txt_path.read_text(encoding="utf-8", errors="replace")
            for chunk in _chunk_text(text):
                chunks.append({
                    "text": chunk,
                    "source": _rel(txt_path),
                    "page": 0,
                })
        except Exception as e:
            print(f"[retrieval] Failed to read {txt_path}: {e}")

    print(f"[retrieval] Loaded {len(chunks)} chunks from {len(pdf_files)} PDFs, {len(txt_files)} text files, and {len(md_files)} markdown files (searched recursively).")
    return chunks


class HybridRetriever:
    """BM25 + dense FAISS retrieval with a Gemini reranking step."""

    def __init__(self, knowledge_base_path: str):
        self.kb_path = knowledge_base_path
        self.chunks: List[Dict] = []
        self.bm25: BM25Okapi = None
        self.faiss_index: faiss.Index = None
        self.embedding_model: SentenceTransformer = None
        self._ready = False

    def build(self):
        """Build both indexes from PDFs in the knowledge base folder."""
        print("[retrieval] Loading embedding model (first run downloads ~90 MB)...")
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)

        self.chunks = _load_pdfs(self.kb_path)
        if not self.chunks:
            print("[retrieval] WARNING: no chunks loaded. Add PDFs or .txt files to knowledge_base/")
            self._ready = False
            return

        # BM25
        tokenized = [_tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

        # Dense
        texts = [c["text"] for c in self.chunks]
        embeddings = self.embedding_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True
        )
        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings.astype(np.float32))

        self._ready = True
        print(f"[retrieval] Ready. {len(self.chunks)} chunks indexed.")

    def is_ready(self) -> bool:
        return self._ready

    def _bm25_search(self, query: str, k: int) -> List[int]:
        tokenized_q = _tokenize(query)
        if not tokenized_q:
            return []
        scores = self.bm25.get_scores(tokenized_q)
        # Keep top-k by score. BM25 can produce negative scores on small corpora,
        # but the relative ordering is still meaningful. We only drop if the top
        # result has score exactly 0 (meaning no query token matched any doc).
        top_idx = np.argsort(scores)[::-1][:k]
        if len(top_idx) == 0 or scores[top_idx[0]] == 0:
            return []
        return [int(i) for i in top_idx]

    def _dense_search(self, query: str, k: int) -> List[int]:
        q_vec = self.embedding_model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        _, idx = self.faiss_index.search(q_vec, k)
        return [int(i) for i in idx[0] if i >= 0]

    def retrieve(self, query: str, final_k: int = None) -> List[Dict]:
        """
        Return top passages for a query.
        Reranking is handled separately by the caller (needs Gemini client).
        This function returns the merged candidate pool.
        """
        if not self._ready:
            return []

        final_k = final_k or config.TOP_K_FINAL
        bm25_ids = self._bm25_search(query, config.TOP_K_BM25)
        dense_ids = self._dense_search(query, config.TOP_K_DENSE)

        # Merge keeping order: dense first, then BM25 extras
        seen = set()
        merged_ids = []
        for lst in (dense_ids, bm25_ids):
            for i in lst:
                if i not in seen:
                    seen.add(i)
                    merged_ids.append(i)

        return [self.chunks[i] for i in merged_ids]