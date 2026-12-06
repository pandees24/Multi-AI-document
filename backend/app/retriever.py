"""Document Retrieval Engine.

Performs dense similarity search over stored document chunks with:
- Multi-document or single-document metadata filtering (by doc_id or filename).
- Distance-to-similarity normalization (0.0 to 1.0).
- Configurable relevance-threshold enforcement to reject noise.
- Dynamic vendor and document entity awareness:
  Builds the candidate vendor and document list dynamically from document_store
  (each document's extracted vendor name and filename). When a question names a
  vendor or document, ranks that document's chunks first and excludes unrelated documents.
  No vendor names are hardcoded.
- Explicit no-results handling when evidence is absent.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from backend.app.config import get_settings
from backend.app.embeddings import BaseEmbeddingService, get_embedding_service
from backend.app.schemas import RetrievedPassage
from backend.app.vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)

# Stopwords and generic financial/document tokens to ignore when checking entity naming
GENERIC_FINANCIAL_WORDS = {
    "what", "is", "the", "are", "was", "were", "of", "in", "for", "to", "on", "with",
    "at", "by", "from", "and", "or", "an", "a", "this", "that", "these", "those",
    "invoice", "invoices", "receipt", "receipts", "bill", "bills", "document", "documents",
    "expense", "expenses", "total", "subtotal", "tax", "amount", "due", "date", "number",
    "line", "item", "items", "rate", "cost", "price", "fee", "fees", "service", "services",
    "charge", "charges", "show", "tell", "give", "me", "find", "how", "much", "many",
    "please", "can", "you", "does", "do", "did", "have", "has", "had", "paid", "billed",
    "across", "all", "each", "every", "both", "any", "which", "summary", "breakdown",
}


class Retriever:
    """Document retriever with filtering, thresholding, provenance extraction, and dynamic entity ranking."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_service: Optional[BaseEmbeddingService] = None,
        relevance_threshold: Optional[float] = None,
        document_store: Optional[Any] = None,
    ):
        self.vector_store = vector_store or get_vector_store()
        self.embedding_service = embedding_service or get_embedding_service()
        if relevance_threshold is not None:
            self.relevance_threshold = relevance_threshold
        else:
            try:
                self.relevance_threshold = get_settings().retrieval_relevance_threshold
            except Exception:
                self.relevance_threshold = 0.35

        if document_store is not None:
            self.document_store = document_store
        else:
            try:
                from backend.app.document_store import get_document_store
                self.document_store = get_document_store()
            except Exception:
                self.document_store = None

    def _build_filter(
        self,
        doc_ids: Optional[List[str]] = None,
        filenames: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Constructs a Chroma-compatible metadata filter dictionary."""
        clauses: List[Dict[str, Any]] = []

        if doc_ids:
            clean_ids = [str(d).strip() for d in doc_ids if str(d).strip()]
            if len(clean_ids) == 1:
                clauses.append({"doc_id": clean_ids[0]})
            elif len(clean_ids) > 1:
                clauses.append({"doc_id": {"$in": clean_ids}})

        if filenames:
            clean_files = [str(f).strip() for f in filenames if str(f).strip()]
            if len(clean_files) == 1:
                clauses.append({"filename": clean_files[0]})
            elif len(clean_files) > 1:
                clauses.append({"filename": {"$in": clean_files}})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        """Converts Chroma distance to normalized [0.0, 1.0] similarity score."""
        sim = 1.0 - distance
        return max(0.0, min(1.0, float(sim)))

    def _detect_named_targets(
        self,
        query: str,
        passages: List[RetrievedPassage],
    ) -> Set[str]:
        """Detects whether the question explicitly names a vendor or specific document.

        Builds the candidate list dynamically from:
        1. DocumentStore records (each uploaded document's extracted vendor and filename).
        2. Candidate passage text and filenames.
        Zero hardcoded vendor names are used.
        """
        q_lower = query.lower()
        target_docs: Set[str] = set()

        # 1. Dynamic lookup from document_store (extracted vendor names & filenames)
        if self.document_store is not None:
            try:
                records = self.document_store.list_documents()
                for doc in records:
                    # Check filename stem and full filename
                    stem = Path(doc.filename).stem.lower()
                    if (stem and len(stem) > 2 and stem in q_lower) or doc.filename.lower() in q_lower:
                        target_docs.add(doc.filename)
                        target_docs.add(doc.id)

                    # Check dynamically extracted vendor name
                    if doc.extraction and doc.extraction.vendor:
                        raw_vendor = doc.extraction.vendor.strip().lower()
                        # Clean corporate suffixes for robust matching
                        clean_vendor = re.sub(
                            r"\b(inc|llc|corp|corporation|ltd|limited|co|company|services|group)\b\.?",
                            "",
                            raw_vendor,
                            flags=re.IGNORECASE,
                        ).strip()

                        if (clean_vendor and len(clean_vendor) >= 3 and clean_vendor in q_lower) or (raw_vendor in q_lower):
                            target_docs.add(doc.filename)
                            target_docs.add(doc.id)
            except Exception as e:
                logger.debug("Dynamic document_store lookup skipped: %s", e)

        # 2. Supplementary text matching from candidate passages
        tokens = [w for w in re.findall(r"[a-zA-Z0-9_-]+", q_lower) if len(w) > 1]
        distinctive = [t for t in tokens if t not in GENERIC_FINANCIAL_WORDS]

        # Aggregate text per document among retrieved passages
        doc_texts: Dict[str, str] = {}
        for p in passages:
            doc_key = p.filename or p.doc_id
            doc_texts[doc_key] = doc_texts.get(doc_key, "") + " " + p.passage

        # Check filename/stem directly from passage metadata
        for doc_key in doc_texts.keys():
            stem = Path(doc_key).stem.lower()
            if (stem and len(stem) > 2 and stem in q_lower) or doc_key.lower() in q_lower:
                target_docs.add(doc_key)

        # Distinctive multi-word phrase matching directly from document text
        if distinctive and doc_texts:
            phrases = []
            for i in range(len(distinctive) - 1):
                phrases.append(f"{distinctive[i]} {distinctive[i+1]}")
            if len(distinctive) >= 3:
                for i in range(len(distinctive) - 2):
                    phrases.append(f"{distinctive[i]} {distinctive[i+1]} {distinctive[i+2]}")

            matched_scores: Dict[str, tuple[int, int]] = {}
            for doc_key, text in doc_texts.items():
                t_lower = text.lower()
                phrase_hits = sum(1 for ph in phrases if ph in t_lower)
                token_hits = sum(1 for tok in distinctive if tok in t_lower)
                matched_scores[doc_key] = (phrase_hits, token_hits)

            max_phrase = max(s[0] for s in matched_scores.values()) if matched_scores else 0
            max_tokens = max(s[1] for s in matched_scores.values()) if matched_scores else 0

            if max_phrase > 0 or max_tokens >= 2 or (max_tokens == 1 and len(distinctive) == 1 and len(distinctive[0]) >= 4):
                for doc_key, (p_hits, t_hits) in matched_scores.items():
                    if max_phrase > 0 and p_hits > 0:
                        target_docs.add(doc_key)
                    elif max_phrase == 0 and t_hits == max_tokens and t_hits > 0:
                        target_docs.add(doc_key)

        return target_docs

    def retrieve(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        filenames: Optional[List[str]] = None,
        top_k: int = 5,
        threshold: Optional[float] = None,
    ) -> List[RetrievedPassage]:
        """Retrieves top-k most relevant document passages for a query.

        Args:
            query: The user question or search phrase.
            doc_ids: Optional list of document IDs to restrict retrieval to.
            filenames: Optional list of filenames to restrict retrieval to.
            top_k: Maximum number of passages to return.
            threshold: Minimum relevance score (uses instance default if None).

        Returns:
            List of RetrievedPassage objects sorted by descending relevance.
            When the question names a specific vendor or document, that document's
            chunks are ranked first, and unrelated documents are excluded from evidence.
            Returns empty list if no chunks exist or none pass the threshold.
        """
        clean_query = query.strip()
        if not clean_query:
            logger.warning("Empty query passed to retriever.")
            return []

        active_threshold = threshold if threshold is not None else self.relevance_threshold

        if self.vector_store.count() == 0:
            logger.info("Vector store is empty. Returning 0 retrieved passages.")
            return []

        # 1. Generate query embedding
        query_vector = self.embedding_service.embed_query(clean_query)

        # 2. Build metadata filter
        where_filter = self._build_filter(doc_ids=doc_ids, filenames=filenames)

        # 3. Query vector store with expanded candidate pool
        query_results = self.vector_store.query(
            query_embedding=query_vector,
            n_results=max(top_k * 4, 20),
            where=where_filter,
        )

        ids_list = query_results.get("ids", [[]])[0]
        docs_list = query_results.get("documents", [[]])[0]
        metas_list = query_results.get("metadatas", [[]])[0]
        distances_list = query_results.get("distances", [[]])[0]

        if not ids_list:
            logger.info("No matching passages found for query '%s' with filter %s", clean_query, where_filter)
            return []

        passages: List[RetrievedPassage] = []

        for cid, doc_text, meta, dist in zip(ids_list, docs_list, metas_list, distances_list):
            sim_score = self._distance_to_similarity(dist)

            if sim_score < active_threshold:
                logger.debug("Filtered chunk %s: score %.3f below threshold %.3f", cid, sim_score, active_threshold)
                continue

            passages.append(
                RetrievedPassage(
                    chunk_id=cid,
                    doc_id=str(meta.get("doc_id", "unknown")),
                    filename=str(meta.get("filename", "unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    passage=doc_text,
                    relevance_score=round(sim_score, 4),
                )
            )

        if not passages:
            return []

        # 4. Dynamic vendor / document entity targeting
        target_docs = self._detect_named_targets(clean_query, passages)

        if target_docs:
            logger.info("Named entity/document target detected for query: %s", target_docs)
            matched_passages = [p for p in passages if (p.filename in target_docs or p.doc_id in target_docs)]
            if matched_passages:
                matched_passages.sort(key=lambda p: p.relevance_score, reverse=True)
                final_passages = matched_passages[:top_k]
            else:
                passages.sort(key=lambda p: p.relevance_score, reverse=True)
                final_passages = passages[:top_k]
        else:
            passages.sort(key=lambda p: p.relevance_score, reverse=True)
            final_passages = passages[:top_k]

        logger.info(
            "Retrieved %d relevant passages (threshold=%.2f) for query: '%s'",
            len(final_passages),
            active_threshold,
            clean_query[:50],
        )
        return final_passages


_retriever_instance: Optional[Retriever] = None


def get_retriever(
    force_new: bool = False,
    vector_store: Optional[VectorStore] = None,
    document_store: Optional[Any] = None,
) -> Retriever:
    """Returns singleton instance of Retriever."""
    global _retriever_instance
    if _retriever_instance is None or force_new or vector_store is not None:
        _retriever_instance = Retriever(vector_store=vector_store, document_store=document_store)
    return _retriever_instance
