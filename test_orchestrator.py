
from unittest.mock import patch

from backend.orchestrator import ARIAOrchestrator


print("\nARIA ORCHESTRATOR TEST")
print("-" * 40)


# Mock components
class MockSummarizer:

    def summarize_document(self, document):

        return {
            "document_name": document["document_name"],
            "document_title": document["document_title"],
            "total_pages": document["total_pages"],
            "summary": "Sample research paper summary.",
            "section_summaries": [],
            "source_pages": [1, 2]
        }


class MockComparator:

    def compare_papers(self, papers):

        return {
            "paper_count": len(papers),
            "papers": papers,
            "comparison": "Sample research comparison."
        }


class MockLibrary:

    def add_document(self, document):

        return {"status": "added"}


class MockReportGenerator:

    def generate_report(self, **kwargs):

        return "reports/test_report.pdf"


orchestrator = ARIAOrchestrator(
    summarizer=MockSummarizer(),
    comparator=MockComparator(),
    library=MockLibrary(),
    report_generator=MockReportGenerator()
)


# Test document registration
sample_document = {
    "document_id": "test_001",
    "document_name": "TEST.pdf",
    "document_title": "Test Research Paper",
    "total_pages": 10,
    "total_characters": 5000,
    "pages": []
}

with patch(
    "backend.orchestrator.load_pdf",
    return_value=sample_document
):

    result = orchestrator.register_document("TEST.pdf")

    assert result["library_status"] == "added"

print("Document registration working!")


# Test summary report generation
sample_summary = {
    "document_name": "TEST.pdf",
    "document_title": "Test Research Paper",
    "total_pages": 10,
    "summary": "Sample research summary."
}

report_path = orchestrator.generate_summary_report(
    sample_summary
)

assert report_path == "reports/test_report.pdf"

print("Summary report workflow working!")


# Test comparison report generation
sample_comparison = {
    "paper_count": 2,
    "papers": [
        {"document_name": "P01.pdf"},
        {"document_name": "P02.pdf"}
    ],
    "comparison": "Sample comparison."
}

report_path = orchestrator.generate_comparison_report(
    sample_comparison
)

assert report_path == "reports/test_report.pdf"

print("Comparison report workflow working!")


print("\nAll orchestrator validation tests passed!")
