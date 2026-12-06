"""Retrieval-Augmented Generation (RAG) Pipeline.

Executes grounded question-answering with visible, traceable pipeline stages:
  Stage 1: Retrieval (dense similarity search with metadata filtering)
  Stage 2: Evidence Quality Assessment (evaluates score distributions & coverage)
  Stage 3: Grounded Prompt Construction (enforces strict anti-hallucination rules)
  Stage 4: LLM Generation (via GeminiClient wrapper with retry/fallback)
  Stage 5: Answer Validation (grounding and anti-hallucination audit)

CRITICAL INVARIANTS:
- Strict evidence grounding: Uses ONLY supplied document evidence.
- Never fabricates: Missing fields or values are explicitly reported as absent.
- Transparent failure: If Gemini fails after retries (503/429), raises a clear error.
  NEVER substitutes a made-up answer.
- Conversation history: Short chat history must never override current document evidence.
"""

import logging
from typing import Any, Dict, List, Optional

from backend.app.answer_validator import AnswerValidator, get_answer_validator
from backend.app.exceptions import GeminiServiceUnavailableError, LLMError, RateLimitError
from backend.app.gemini_client import GeminiClient, get_gemini_client
from backend.app.retriever import Retriever, get_retriever
from backend.app.schemas import RAGResponse, RetrievedPassage, ValidationResult

logger = logging.getLogger(__name__)

GROUNDED_RAG_SYSTEM_PROMPT = """You are a precision financial document audit assistant.
Your answers MUST be strictly grounded in the supplied context passages.

RULES:
1. EVIDENCE BOUNDARY: Use ONLY the supplied evidence passages. Do not use outside knowledge, prior training data, or assumptions.
2. EXPLICIT FACTS VS INTERPRETATION: Clearly separate explicit facts stated in the documents from any uncertain interpretation. If an explanation is merely possible, label it clearly as an unconfirmed possibility — NEVER present a possible explanation as confirmed.
3. MISSING OR CONTRADICTORY INFO: If the requested information is absent, missing, or contradictory between documents, explicitly state: "The provided documents do not contain..." or identify the contradiction.
4. FINANCIAL PRECISION: Never calculate, estimate, or invent financial figures. If a tax amount is not shown or is stated as exempt, state that tax is not charged or unspecified.
5. CITATIONS: For EVERY fact stated, cite the source document filename and page number in brackets, e.g. [text_invoice.pdf, Page 1].
6. CONVERSATION HISTORY: If prior conversation is provided, use it solely for conversational context. Short conversation history must NEVER override, contradict, or substitute for the current document evidence.
"""


class RAGPipeline:
    """Full-cycle RAG execution engine with visible audit tracing."""

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        gemini_client: Optional[GeminiClient] = None,
        validator: Optional[AnswerValidator] = None,
    ):
        self.retriever = retriever or get_retriever()
        self.gemini_client = gemini_client or get_gemini_client()
        self.validator = validator or get_answer_validator()

    @staticmethod
    def assess_evidence_quality(passages: List[RetrievedPassage]) -> str:
        """Assesses evidence quality based on retrieved passage relevance scores."""
        if not passages:
            return "INSUFFICIENT"
        top_score = max(p.relevance_score for p in passages)
        if top_score >= 0.65:
            return "HIGH"
        elif top_score >= 0.40:
            return "MODERATE"
        else:
            return "LOW"

    def _build_grounded_prompt(
        self,
        question: str,
        passages: List[RetrievedPassage],
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Assembles prompt with evidence passages and strict grounding rules."""
        prompt_parts: List[str] = []

        # Conversation history section (if provided)
        if conversation_history:
            prompt_parts.append("CONVERSATION CONTEXT (Note: document evidence below takes precedence):")
            for turn in conversation_history[-3:]:  # Limit to last 3 turns
                role = turn.get("role", "user").capitalize()
                content = turn.get("content", "").strip()
                if content:
                    prompt_parts.append(f"  {role}: {content}")
            prompt_parts.append("\n" + "=" * 50 + "\n")

        # Evidence passages section
        prompt_parts.append("SUPPLIED DOCUMENT EVIDENCE:")
        if not passages:
            prompt_parts.append("  [NO RELEVANT EVIDENCE PASSAGES FOUND IN UPLOADED DOCUMENTS]")
        else:
            for idx, p in enumerate(passages, start=1):
                prompt_parts.append(
                    f"--- EVIDENCE ITEM {idx} [Document: {p.filename}, Page: {p.page_number}, Score: {p.relevance_score:.2f}] ---\n"
                    f"{p.passage}\n"
                )

        prompt_parts.append("=" * 50)
        prompt_parts.append(f"QUESTION: {question}\n")
        prompt_parts.append(
            "INSTRUCTIONS FOR ANSWER:\n"
            "- Answer using only the supplied evidence above.\n"
            "- Cite [filename, Page X] for every fact.\n"
            "- If the evidence does not state the answer, say clearly that the information is missing.\n"
            "- Never guess or invent financial numbers."
        )

        return "\n".join(prompt_parts)

    def answer_question(
        self,
        question: str,
        doc_ids: Optional[List[str]] = None,
        filenames: Optional[List[str]] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
    ) -> RAGResponse:
        """Executes the full RAG pipeline for a given question.

        Args:
            question: User's financial question.
            doc_ids: Optional filter to search only specific doc IDs.
            filenames: Optional filter to search only specific filenames.
            conversation_history: Optional prior chat turns [{"role": "user", "content": ...}].
            top_k: Maximum evidence passages to retrieve.

        Returns:
            RAGResponse with answer, citations, evidence quality, and validation report.

        Raises:
            GeminiServiceUnavailableError: If Gemini 503 persists after all retries and fallbacks.
            RateLimitError: If Gemini 429 persists after all retries.
            LLMError: If Gemini encounters another fatal error.
        """
        stages_trace: Dict[str, Any] = {}

        # STAGE 1: Retrieval
        logger.info("RAG Stage 1: Retrieving passages for question: '%s'", question[:60])
        passages = self.retriever.retrieve(
            query=question,
            doc_ids=doc_ids,
            filenames=filenames,
            top_k=top_k,
        )
        stages_trace["retrieval"] = {
            "retrieved_count": len(passages),
            "top_k_requested": top_k,
            "filter_doc_ids": doc_ids,
            "filter_filenames": filenames,
            "passages_meta": [
                {"filename": p.filename, "page": p.page_number, "score": p.relevance_score}
                for p in passages
            ],
        }

        # STAGE 2: Evidence Quality Assessment
        evidence_quality = self.assess_evidence_quality(passages)
        logger.info("RAG Stage 2: Evidence quality assessed as: %s", evidence_quality)
        stages_trace["evidence_quality"] = evidence_quality

        # STAGE 3: Grounded Prompt Construction
        logger.info("RAG Stage 3: Assembling grounded prompt with strict anti-hallucination rules")
        prompt = self._build_grounded_prompt(
            question=question,
            passages=passages,
            conversation_history=conversation_history,
        )
        stages_trace["prompt_length_chars"] = len(prompt)

        # STAGE 4: LLM Generation (via GeminiClient wrapper)
        logger.info("RAG Stage 4: Invoking Gemini client...")
        try:
            raw_answer = self.gemini_client.generate_content(
                contents=prompt,
                system_instruction=GROUNDED_RAG_SYSTEM_PROMPT,
                temperature=0.0,
            )
            answer_text = raw_answer.strip()
            stages_trace["llm_status"] = "SUCCESS"
        except (GeminiServiceUnavailableError, RateLimitError, LLMError) as err:
            logger.error("RAG Stage 4 FAILED: LLM call failed after retries: %s", err)
            stages_trace["llm_status"] = f"FAILED: {type(err).__name__}"
            # RULE: Do NOT substitute a made-up answer. Raise clear error to the caller.
            raise

        # STAGE 5: Answer Validation
        logger.info("RAG Stage 5: Validating answer grounding and citations...")
        validation = self.validator.validate(answer=answer_text, retrieved_passages=passages)
        stages_trace["validation"] = {
            "is_grounded": validation.is_grounded,
            "citations_valid": validation.citations_valid,
            "has_unconfirmed_claims": validation.has_unconfirmed_claims,
            "notes_count": len(validation.validation_notes),
        }

        return RAGResponse(
            question=question,
            answer=answer_text,
            sources=passages,
            evidence_quality=evidence_quality,
            validation=validation,
            stages_trace=stages_trace,
        )


_pipeline_instance: Optional[RAGPipeline] = None


def get_rag_pipeline(force_new: bool = False) -> RAGPipeline:
    """Returns singleton instance of RAGPipeline."""
    global _pipeline_instance
    if _pipeline_instance is None or force_new:
        _pipeline_instance = RAGPipeline()
    return _pipeline_instance

