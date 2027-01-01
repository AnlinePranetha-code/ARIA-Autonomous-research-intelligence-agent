
from backend.pdf_loader import load_pdf
from backend.summarizer import PaperSummarizer


print("\nARIA PAPER SUMMARIZER TEST")
print("-" * 40)

# Load research paper
document = load_pdf("data/uploads/P01.pdf")

print("Paper:", document["document_name"])
print("Total pages:", document["total_pages"])

# Initialize summarizer
summarizer = PaperSummarizer()

# Generate summary
result = summarizer.summarize_document(document)

print("\nRESEARCH PAPER SUMMARY")
print("-" * 40)

print(result["summary"])

print("\nSUMMARY DETAILS")
print("-" * 40)

print("Document:", result["document_name"])
print("Pages covered:", result["source_pages"])
print(
    "Sections summarized:",
    len(result["section_summaries"])
)

# Validation
assert result["summary"].strip()
assert len(result["section_summaries"]) > 0
assert len(result["source_pages"]) > 0

assert result["source_pages"] == list(
    range(1, document["total_pages"] + 1)
)

print("\nAll summarizer validation tests passed!")
