
from backend.evidence_formatter import format_evidence


# Sample Gemini answer
answer = """
Orca uses selective batching to improve request processing [1].
Its scheduling algorithm helps manage requests [2].
An unsupported source reference is [8].
"""

# Sample retrieved evidence
evidence = [
    {
        "chunk_id": "chunk001",
        "document_name": "P01.pdf",
        "page_number": 9,
        "text": "Orca uses selective batching."
    },
    {
        "chunk_id": "chunk002",
        "document_name": "P01.pdf",
        "page_number": 7,
        "text": "Description of the ORCA scheduling algorithm."
    }
]

# Format evidence
result = format_evidence(answer, evidence)

print("\nARIA EVIDENCE FORMATTER TEST")
print("-" * 40)

print("Generated answer:")
print(result["answer"])

print("\nVALID CITATIONS")
print("-" * 40)

print(result["valid_citations"])

print("\nINVALID CITATIONS")
print("-" * 40)

print(result["invalid_citations"])

print("\nCITED EVIDENCE")
print("-" * 40)

for item in result["cited_evidence"]:

    print("\nSource:", item["source_id"])
    print("Document:", item["document_name"])
    print("Page:", item["page_number"])
    print("Text:", item["text"])

# Validation
assert result["valid_citations"] == [1, 2]
assert result["invalid_citations"] == [8]
assert result["citation_count"] == 2
assert result["has_invalid_citations"] is True
assert len(result["cited_evidence"]) == 2

print("\nAll evidence formatter validation tests passed!")
