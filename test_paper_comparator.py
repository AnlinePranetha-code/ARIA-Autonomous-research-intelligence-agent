from unittest.mock import patch

from backend.paper_comparator import PaperComparator


print("\nARIA PAPER COMPARATOR TEST")
print("-" * 40)


# Sample paper summaries for testing
paper_1 = {
    "document_name": "P01.pdf",
    "document_title": "Orca Distributed Serving System",
    "total_pages": 19,
    "summary": (
        "This paper introduces ORCA, a distributed serving "
        "system using iteration-level scheduling and selective batching."
    ),
    "section_summaries": [
        {
            "pages": [2, 3, 4],
            "summary": "Explains the research problem and ORCA architecture."
        }
    ]
}

paper_2 = {
    "document_name": "P02.pdf",
    "document_title": "Transformer Model Serving",
    "total_pages": 15,
    "summary": (
        "This paper explores efficient Transformer model serving "
        "using batching and GPU resource optimization."
    ),
    "section_summaries": [
        {
            "pages": [3, 4, 5],
            "summary": "Discusses batching and GPU optimization techniques."
        }
    ]
}


comparator = PaperComparator()


# Test comparison using a mocked Gemini response
mock_response = """
## 1. Research Overview
Both papers focus on efficient Transformer model serving.

## 2. Research Problem Comparison
Both address serving efficiency, but their approaches differ.

## 3. Methodology Comparison
The first uses iteration-level scheduling and selective batching.
The second focuses on batching and GPU resource optimization.

## 4. Key Findings Comparison
Both investigate ways to improve resource utilization.

## 5. Limitations
Explicit limitations are not available in the provided summaries.

## 6. Research Gaps
Further comparison of scheduling and resource optimization
under different workloads may be useful.

## 7. Future Research Directions
Future work could investigate combining both approaches.

## 8. Overall Comparison
Both papers address related challenges in Transformer serving.
"""


with patch(
    "backend.paper_comparator.generate_response",
    return_value=mock_response
) as mock_gemini:

    result = comparator.compare_papers([
        paper_1,
        paper_2
    ])


assert result["paper_count"] == 2
assert len(result["papers"]) == 2
assert result["papers"][0]["document_name"] == "P01.pdf"
assert result["papers"][1]["document_name"] == "P02.pdf"
assert result["comparison"].strip()

mock_gemini.assert_called_once()


print("\nCOMPARISON RESULT")
print("-" * 40)
print(result["comparison"])

print("\nVALIDATION")
print("-" * 40)
print("Papers compared:", result["paper_count"])
print("Gemini called:", mock_gemini.call_count)

print("\nAll paper comparator validation tests passed!")