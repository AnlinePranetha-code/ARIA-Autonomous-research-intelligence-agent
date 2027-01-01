
from pathlib import Path

from backend.pdf_loader import load_pdf
from backend.summarizer import PaperSummarizer
from backend.paper_comparator import PaperComparator
from backend.research_library import ResearchLibrary
from backend.report_generator import ReportGenerator
from backend.summary_cache import save_summary, load_summary


class ARIAOrchestrator:

    def __init__(
        self,
        summarizer=None,
        comparator=None,
        library=None,
        report_generator=None
    ):

        self.summarizer = summarizer or PaperSummarizer()
        self.comparator = comparator or PaperComparator()
        self.library = library or ResearchLibrary()
        self.report_generator = report_generator or ReportGenerator()

    # Register a research paper
    def register_document(self, file_path):

        document = load_pdf(file_path)

        result = self.library.add_document(document)

        return {
            "document": document,
            "library_status": result["status"]
        }

    # Generate or reuse a paper summary
    def get_summary(self, file_path):

        document_name = Path(file_path).name

        # Check summary cache first
        cached_summary = load_summary(document_name)

        if cached_summary:
            return cached_summary

        # Generate summary only when cache is unavailable
        document = load_pdf(file_path)

        self.library.add_document(document)

        summary = self.summarizer.summarize_document(document)

        save_summary(summary)

        return summary

    # Compare multiple research papers
    def compare_documents(self, document_names):

        if not isinstance(document_names, list):
            raise ValueError("Document names must be a list.")

        if len(document_names) < 2:
            raise ValueError(
                "At least two papers are required for comparison."
            )

        summaries = []

        for document_name in document_names:

            summary = load_summary(document_name)

            if summary is None:
                raise ValueError(
                    f"Summary not found for {document_name}. "
                    "Generate its summary first."
                )

            summaries.append(summary)

        return self.comparator.compare_papers(summaries)

    # Generate a summary PDF report
    def generate_summary_report(self, summary):

        if not isinstance(summary, dict):
            raise ValueError("Invalid summary.")

        sections = {
            "Research Paper Summary": summary.get("summary", ""),
        }

        filename = (
            f"{Path(summary['document_name']).stem}_summary_report.pdf"
        )

        return self.report_generator.generate_report(
            title="Research Paper Summary",
            sections=sections,
            filename=filename,
            metadata={
                "Document": summary["document_name"],
                "Title": summary.get("document_title", "Unknown"),
                "Total Pages": summary.get("total_pages", "Unknown")
            }
        )

    # Generate a comparison PDF report
    def generate_comparison_report(self, comparison_result):

        if not isinstance(comparison_result, dict):
            raise ValueError("Invalid comparison result.")

        sections = {
            "Research Paper Comparison": comparison_result.get(
                "comparison", ""
            )
        }

        paper_names = [
            paper["document_name"]
            for paper in comparison_result.get("papers", [])
        ]

        return self.report_generator.generate_report(
            title="Multi-Paper Research Comparison",
            sections=sections,
            filename="aria_comparison_report.pdf",
            metadata={
                "Number of Papers": comparison_result.get(
                    "paper_count", 0
                ),
                "Documents": ", ".join(paper_names)
            }
        )
