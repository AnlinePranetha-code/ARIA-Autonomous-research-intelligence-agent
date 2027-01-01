
from pathlib import Path

from backend.report_generator import ReportGenerator


print("\nARIA PDF REPORT GENERATOR TEST")
print("-" * 40)


generator = ReportGenerator()


sample_sections = {
    "Research Overview": (
        "This report evaluates efficient Transformer model serving."
    ),

    "Research Problem": (
        "Traditional serving systems face scheduling and "
        "resource utilization challenges."
    ),

    "Proposed Methodology": (
        "The research introduces iteration-level scheduling "
        "and selective batching."
    ),

    "Key Findings": (
        "The proposed system improves throughput and reduces latency."
    ),

    "Conclusion": (
        "The research demonstrates improvements in distributed "
        "Transformer inference."
    )
}


metadata = {
    "Document": "P01.pdf",
    "Research Area": "Artificial Intelligence",
    "Report Type": "Research Paper Summary"
}


report_path = generator.generate_report(
    title="Research Paper Analysis",
    sections=sample_sections,
    filename="test_aria_report.pdf",
    metadata=metadata
)


assert report_path.exists()
assert report_path.stat().st_size > 0

print("Report generated successfully!")
print("File:", report_path)
print("File size:", report_path.stat().st_size, "bytes")

print("\nAll PDF report generator tests passed!")
