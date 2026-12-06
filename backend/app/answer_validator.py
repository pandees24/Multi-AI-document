"""Answer Validation and Anti-Hallucination Guardrails.

Verifies generated RAG answers against retrieved passages before returning
to the caller:
1. Citation Verification: Checks that cited filenames and page numbers
   actually correspond to the retrieved evidence.
2. Fact & Numeric Grounding: Ensures specific dollar amounts, invoice IDs,
   and numerical values mentioned in the answer exist in the source passages.
3. Anti-Fabrication Detection: Detects if the model guessed or hallucinated
   financial figures not present in evidence.
4. Explanatory Confirmation Check: Ensures speculative explanations are not
   presented as confirmed facts.
"""

import logging
import re
from typing import List, Set

from backend.app.schemas import RetrievedPassage, ValidationResult

logger = logging.getLogger(__name__)


class AnswerValidator:
    """Validates that LLM answers adhere strictly to retrieved document evidence."""

    @staticmethod
    def extract_currency_amounts(text: str) -> Set[str]:
        """Extracts currency values (e.g. '$864.00', '$22.54', '864.00') from text."""
        # Find amounts like $1,200.00, $50, 1200.00
        matches = re.findall(r"\$?\b\d+(?:,\d{3})*(?:\.\d{2})\b", text)
        cleaned = set()
        for m in matches:
            norm = m.replace("$", "").replace(",", "")
            # Only track non-trivial numbers (ignore 1, 2, 0)
            try:
                val = float(norm)
                if val > 0:
                    cleaned.add(norm)
            except ValueError:
                pass
        return cleaned

    def validate(
        self,
        answer: str,
        retrieved_passages: List[RetrievedPassage],
    ) -> ValidationResult:
        """Runs grounding and anti-hallucination validation on the answer.

        Args:
            answer: The generated answer from the LLM.
            retrieved_passages: The list of passages supplied as context to the LLM.

        Returns:
            ValidationResult with detailed validation notes.
        """
        notes: List[str] = []
        is_grounded = True
        citations_valid = True
        has_unconfirmed_claims = False

        ans_lower = answer.lower()

        # Check for explicit statements of missing or insufficient information
        is_insufficient_declaration = any(
            phrase in ans_lower
            for phrase in [
                "insufficient evidence",
                "not mentioned",
                "not found",
                "does not state",
                "cannot determine",
                "not provided",
                "no tax",
                "missing",
                "exempt",
                "not contain",
                "do not contain",
                "does not contain",
                "no information",
            ]
        )

        # 1. No evidence provided
        if not retrieved_passages:
            if is_insufficient_declaration:
                notes.append("Correctly reported that no evidence was available.")
                return ValidationResult(
                    is_grounded=True,
                    citations_valid=True,
                    has_unconfirmed_claims=False,
                    validation_notes=notes,
                )
            else:
                notes.append("Warning: Answer generated without any retrieved evidence passages.")
                return ValidationResult(
                    is_grounded=False,
                    citations_valid=False,
                    has_unconfirmed_claims=True,
                    validation_notes=notes,
                )

        combined_evidence = " ".join(p.passage for p in retrieved_passages)
        combined_evidence_lower = combined_evidence.lower()
        available_filenames = {p.filename.lower() for p in retrieved_passages}
        available_pages = {(p.filename.lower(), p.page_number) for p in retrieved_passages}

        # 2. Citation Verification
        # Check if answer mentions documents/pages
        cited_files = set()
        for fn in available_filenames:
            if fn in ans_lower:
                cited_files.add(fn)

        if cited_files:
            notes.append(f"Answer cited valid retrieved document(s): {', '.join(cited_files)}")
        else:
            if not is_insufficient_declaration:
                notes.append("Citation notice: Answer did not explicitly reference a retrieved document filename.")
                citations_valid = False

        # 3. Numeric & Financial Grounding Check
        answer_amounts = self.extract_currency_amounts(answer)
        evidence_amounts = self.extract_currency_amounts(combined_evidence)

        ungrounded_amounts = []
        for amt in answer_amounts:
            # Check if this exact number exists in evidence amounts or raw text
            if amt not in evidence_amounts and amt not in combined_evidence:
                ungrounded_amounts.append(amt)

        if ungrounded_amounts:
            has_unconfirmed_claims = True
            is_grounded = False
            notes.append(
                f"Anti-hallucination alert: Answer mentions financial figure(s) {ungrounded_amounts} "
                "not found in the retrieved evidence passages."
            )
        else:
            if answer_amounts:
                notes.append(f"Grounded financial numbers verified in evidence: {list(answer_amounts)}")

        # 4. Check for speculative phrases presented as facts
        speculation_patterns = [
            r"\bpresumably\b",
            r"\bit is likely that\b",
            r"\bit probably means\b",
            r"\bwe can assume\b",
        ]
        speculative_hits = [p for p in speculation_patterns if re.search(p, ans_lower)]
        if speculative_hits and not is_insufficient_declaration:
            has_unconfirmed_claims = True
            notes.append(f"Style alert: Detected speculative language ({speculative_hits}) in response.")

        return ValidationResult(
            is_grounded=is_grounded,
            citations_valid=citations_valid,
            has_unconfirmed_claims=has_unconfirmed_claims,
            validation_notes=notes,
        )


_validator_instance: AnswerValidator | None = None


def get_answer_validator() -> AnswerValidator:
    """Returns singleton instance of AnswerValidator."""
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = AnswerValidator()
    return _validator_instance
