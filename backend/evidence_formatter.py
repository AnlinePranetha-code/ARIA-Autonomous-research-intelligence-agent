
import re


def format_evidence(answer, evidence):
    """
    Format retrieved evidence and validate citation references.

    Citation validation checks whether source labels exist.
    It does not verify whether a passage semantically
    supports the generated claim.
    """

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer cannot be empty.")

    if not isinstance(evidence, list):
        raise ValueError("Evidence must be a list.")

    formatted_evidence = []

    for index, item in enumerate(evidence, start=1):

        required_fields = [
            "document_name",
            "page_number",
            "text"
        ]

        if not all(field in item for field in required_fields):
            raise ValueError(
                f"Evidence item {index} is missing required fields."
            )

        formatted_evidence.append({
            "source_id": index,
            "document_name": item["document_name"],
            "page_number": item["page_number"],
            "text": item["text"],
            "chunk_id": item.get("chunk_id")
        })

    # Find citations such as [1], [2], [3]
    citation_matches = re.findall(
        r"\[(\d+)\]",
        answer
    )

    cited_ids = sorted({
        int(citation)
        for citation in citation_matches
    })

    available_ids = {
        item["source_id"]
        for item in formatted_evidence
    }

    valid_citations = [
        citation
        for citation in cited_ids
        if citation in available_ids
    ]

    invalid_citations = [
        citation
        for citation in cited_ids
        if citation not in available_ids
    ]

    cited_evidence = [
        item
        for item in formatted_evidence
        if item["source_id"] in valid_citations
    ]

    return {
        "answer": answer.strip(),
        "evidence": formatted_evidence,
        "cited_evidence": cited_evidence,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "citation_count": len(valid_citations),
        "has_invalid_citations": bool(invalid_citations)
    }
