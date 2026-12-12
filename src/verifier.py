
import re

import numpy as np
from sentence_transformers import CrossEncoder

from src.config import settings
from src.regulatory_context import resolve_regulatory_clause_contexts


_nli_model = None


def get_nli_model():
    global _nli_model

    if _nli_model is None:
        print(f"Loading NLI model: {settings.nli_model}")
        _nli_model = CrossEncoder(settings.nli_model)

    return _nli_model


def split_compound_claim(claim: str) -> list[str]:
    """Split separate numeric time-period requirements into individual claims."""

    number_pattern = (
        r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    )
    period_pattern = r"(?:months?|years?|days?|weeks?)"

    and_pattern = (
        r"\s+and\s+(?="
        r"(?:at\s+least\s+)?"
        + number_pattern
        + r"\s+"
        + period_pattern
        + r"\b)"
    )

    parts = re.split(and_pattern, claim, flags=re.IGNORECASE)

    separator_pattern = (
        r"[;\n]\s*(?="
        r"(?:at\s+least\s+)?"
        + number_pattern
        + r"\s+"
        + period_pattern
        + r"\b)"
    )

    final_parts = []

    for part in parts:
        final_parts.extend(
            re.split(separator_pattern, part, flags=re.IGNORECASE)
        )

    return [part.strip() for part in final_parts if part.strip()]


def is_abstention_response(answer: str) -> bool:
    """Identify explicit responses indicating insufficient evidence."""

    patterns = [
        r"\bI cannot answer\b",
        r"\bI cannot provide\b",
        r"\bI am unable to answer\b",
        r"\bnot explicitly stated in the supplied excerpts\b",
        r"\binsufficient (?:document )?evidence\b",
        r"\bno relevant document evidence\b",
    ]

    return any(
        re.search(pattern, answer, flags=re.IGNORECASE)
        for pattern in patterns
    )


def is_document_absence_claim(claim: str) -> bool:
    """
    Detect claims asserting that documents or sources do not state something.

    These claims cannot safely be verified from a small set of retrieved
    passages. They require corpus-wide evidence, so they remain unsupported
    until a dedicated corpus-level absence check is implemented.

    This deliberately does NOT target ordinary regulatory prohibitions such
    as 'a designated person shall not execute a contra trade'.
    """

    document_subject = (
        r"\b(?:the\s+)?"
        r"(?:provided\s+|retrieved\s+|available\s+|supplied\s+)?"
        r"(?:sources?|documents?|excerpts?|evidence|materials?|regulations?)\b"
    )

    negative_statement = (
        r"\b(?:do\s+not|does\s+not|did\s+not|cannot|can't|"
        r"don't|doesn't|didn't)\s+"
        r"(?:explicitly\s+)?"
        r"(?:name|identify|specify|establish|mention|state|indicate|"
        r"contain|designate|assign|refer\s+to|provide)\b"
    )

    if re.search(
        document_subject + r".{0,120}" + negative_statement,
        claim,
        flags=re.IGNORECASE,
    ):
        return True

    # Also catch formulations such as:
    # "No named official is specified in the documents."
    absence_formulations = (
        r"\b(?:not|never)\s+"
        r"(?:named|identified|specified|established|mentioned|stated|provided)\b"
        r".{0,100}\b(?:sources?|documents?|excerpts?|evidence|regulations?)\b"
    )

    if re.search(
        absence_formulations,
        claim,
        flags=re.IGNORECASE,
    ):
        return True

    return False


def extract_claims(answer: str) -> list[str]:
    """Extract individual factual claims from an answer."""

    answer = re.sub(r"【[^】]*】", "", answer)
    answer = re.sub(r"\[\d+\]", "", answer)
    answer = re.sub(r"[*_`#]", "", answer)

    answer = re.sub(r"(?m)^\s*[-•]\s*", "", answer)
    answer = re.sub(r"(?m)^\s*\d+[.)]\s*", "", answer)

    answer = re.sub(
        r'(?<=[.!?])(["\'”’)\]]*)(?=\s+)',
        r'\1<CLAIM_BOUNDARY>',
        answer,
    )

    sentences = answer.split("<CLAIM_BOUNDARY>")

    claims = []

    for sentence in sentences:
        sentence = sentence.strip()

        if len(sentence.split()) < 4:
            continue

        for claim in split_compound_claim(sentence):
            if len(claim.split()) >= 4:
                claims.append(claim)

    return claims


def get_label_indices(model):
    """Map NLI output labels to their class indices."""

    id2label = model.model.config.id2label

    label_indices = {}

    for index, label in id2label.items():
        normalized = str(label).lower()

        for target in ("contradiction", "entailment", "neutral"):
            if target in normalized:
                label_indices[target] = int(index)

    if len(label_indices) != 3:
        raise ValueError(
            f"Could not identify all NLI labels: {id2label}"
        )

    return label_indices


def split_evidence_into_units(text: str) -> list[str]:
    """
    Split regulatory text into smaller evidence units.

    Recognizes:
    - Sentence boundaries
    - Roman-numbered subclauses
    - Numbered clauses such as (3) and (4)
    - Provided that / Provided further that provisions
    - NOTE sections
    """

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove one known PDF heading fused directly to the wire-transfer
    # preservation sentence. Keep this cleanup narrowly scoped so unrelated
    # regulatory headings remain untouched.
    text = re.sub(
        r"REs[’']\s+responsibility\s+to\s+fulfil\s+"
        r"record\s+management\s+requirements"
        r"(?=\s+Complete\s+originator\s+and\s+beneficiary\s+"
        r"information\s+relating\s+to\s+wire\s+transfers\b)",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\n(?=\s*(?:\d+\s*\[\s*)?Provided\s+"
        r"(?:that|further\s+that)\b)",
        " <CLAUSE_BOUNDARY> ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\n(?=\s*\(\s*\d+\s*\)\s*)",
        " <CLAUSE_BOUNDARY> ",
        text,
    )

    text = re.sub(
        r"\n(?=\s*\(\s*[ivxlcdm]+\s*\)\s*)",
        " <CLAUSE_BOUNDARY> ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\n(?=\s*NOTE\s*:)",
        " <CLAUSE_BOUNDARY> ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"\s+", " ", text).strip()

    parts = re.split(
        r"(?<=[.!?])\s+|<CLAUSE_BOUNDARY>",
        text,
    )

    units = []

    for part in parts:
        part = part.strip()

        part = re.sub(
            r"^\(\s*[ivxlcdm]+\s*\)\s*",
            "",
            part,
            flags=re.IGNORECASE,
        )

        part = re.sub(
            r"^\(\s*\d+\s*\)\s*",
            "",
            part,
        )

        part = re.sub(
            r"^\d+\s*\[\s*",
            "",
            part,
        )

        if len(part.split()) >= 4:
            units.append(part)

    return units


def build_evidence_units(retrieved_chunks):
    evidence_units = []
    regulatory_contexts = resolve_regulatory_clause_contexts()

    for source_index, chunk in enumerate(retrieved_chunks, start=1):
        sentences = split_evidence_into_units(chunk["text"])

        # 1. Preserve individual sentence-level evidence.
        for sentence_index, sentence in enumerate(sentences, start=1):
            evidence_units.append({
                "source": source_index,
                "sentence_index": sentence_index,
                "text": sentence,
                "evidence_type": "original_sentence",
                "chunk_id": chunk["chunk_id"],
                "source_file": chunk["metadata"]["source_file"],
                "page_number": chunk["metadata"]["page_number"],
            })

        # 2. Add overlapping two-sentence windows.
        for window_start in range(len(sentences) - 1):
            window_text = (
                sentences[window_start]
                + " "
                + sentences[window_start + 1]
            )

            evidence_units.append({
                "source": source_index,
                "sentence_index": window_start + 1,
                "text": window_text,
                "evidence_type": "adjacent_sentence_window",
                "chunk_id": chunk["chunk_id"],
                "source_file": chunk["metadata"]["source_file"],
                "page_number": chunk["metadata"]["page_number"],
                "window_start": window_start + 1,
                "window_end": window_start + 2,
            })

        # 3. Preserve reconstructed regulatory clause evidence.
        for context in regulatory_contexts.values():
            if context["subclause_chunk_id"] != chunk["chunk_id"]:
                continue

            combined_text = (
                f'{context["parent_text"]} '
                f'{context["subclause_text"]}'
            )

            evidence_units.append({
                "source": source_index,
                "sentence_index": len(sentences) + 1,
                "text": combined_text,
                "evidence_type": "reconstructed_regulatory_clause",
                "chunk_id": context["subclause_chunk_id"],
                "source_file": context["subclause_source_file"],
                "page_number": context["subclause_page_number"],
                "parent_chunk_id": context["parent_chunk_id"],
                "parent_page_number": context["parent_page_number"],
            })

    return evidence_units


def verify_answer(
    answer: str,
    retrieved_chunks: list[dict],
    entailment_threshold: float = 0.70,
    contradiction_threshold: float = 0.65,
) -> dict:
    """Verify answer claims against sentence-level regulatory evidence."""

    if not answer.strip():
        raise ValueError("Answer cannot be empty.")

    if not retrieved_chunks:
        return {
            "overall_status": "unsupported",
            "should_abstain": True,
            "claims": [],
            "message": "No evidence was available for verification.",
        }

    if is_abstention_response(answer):
        return {
            "overall_status": "insufficient_evidence",
            "should_abstain": True,
            "claims": [],
            "message": (
                "The system abstained because the retrieved evidence "
                "was insufficient to answer the question."
            ),
        }

    claims = extract_claims(answer)

    if not claims:
        return {
            "overall_status": "unsupported",
            "should_abstain": True,
            "claims": [],
            "message": "No verifiable claims could be extracted.",
        }

    evidence_units = build_evidence_units(retrieved_chunks)

    if not evidence_units:
        return {
            "overall_status": "unsupported",
            "should_abstain": True,
            "claims": [],
            "message": "No usable evidence sentences were extracted.",
        }

    model = get_nli_model()
    label_indices = get_label_indices(model)

    pairs = [
        (unit["text"], claim)
        for claim in claims
        for unit in evidence_units
    ]

    logits = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    logits = np.asarray(logits)
    logits = logits - np.max(logits, axis=1, keepdims=True)

    probabilities = np.exp(logits)
    probabilities = probabilities / np.sum(
        probabilities,
        axis=1,
        keepdims=True,
    )

    results = []
    position = 0

    for claim in claims:
        evidence_scores = []

        for unit in evidence_units:
            scores = probabilities[position]
            position += 1

            evidence_scores.append({
                **unit,
                "entailment": float(
                    scores[label_indices["entailment"]]
                ),
                "contradiction": float(
                    scores[label_indices["contradiction"]]
                ),
                "neutral": float(
                    scores[label_indices["neutral"]]
                ),
            })

        best_evidence = max(
            evidence_scores,
            key=lambda item: item["entailment"],
        )

        best_entailment = best_evidence["entailment"]
        best_contradiction = best_evidence["contradiction"]

        # A top-k passage cannot establish that the entire document
        # corpus contains no name, rule, or specification.
        # Conservatively abstain on these claims.
        document_absence_claim = is_document_absence_claim(claim)

        if document_absence_claim:
            status = "unsupported"

        elif best_entailment >= entailment_threshold:
            status = "supported"

        elif best_contradiction >= contradiction_threshold:
            status = "contradicted"

        else:
            status = "unsupported"

        result = {
            "claim": claim,
            "status": status,
            "entailment_score": round(best_entailment, 4),
            "contradiction_score": round(best_contradiction, 4),
            "neutral_score": round(best_evidence["neutral"], 4),
            "best_evidence_source": best_evidence["source"],
            "best_evidence_sentence": best_evidence["text"],
            "evidence_type": best_evidence["evidence_type"],
            "best_evidence_chunk_id": best_evidence["chunk_id"],
            "best_evidence_file": best_evidence["source_file"],
            "best_evidence_page": best_evidence["page_number"],
        }

        if document_absence_claim:
            result["verification_note"] = (
                "Document-absence claims require corpus-level checking; "
                "top-k retrieved passages cannot establish absence."
            )

        if best_evidence["evidence_type"] == "reconstructed_regulatory_clause":
            result["parent_chunk_id"] = best_evidence["parent_chunk_id"]
            result["parent_page_number"] = best_evidence["parent_page_number"]

        results.append(result)

    statuses = [item["status"] for item in results]

    if "contradicted" in statuses:
        overall_status = "contradicted"

    elif all(status == "supported" for status in statuses):
        overall_status = "supported"

    else:
        overall_status = "unsupported"

    return {
        "overall_status": overall_status,
        "should_abstain": overall_status != "supported",
        "claims": results,
        "message": (
            "All claims passed verification."
            if overall_status == "supported"
            else (
                "Some claims could not be verified. "
                "Review the evidence before relying on this answer."
            )
        ),
    }
