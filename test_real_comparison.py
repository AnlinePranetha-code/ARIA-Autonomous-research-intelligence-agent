from backend.pdf_loader import load_pdf
from backend.summarizer import PaperSummarizer
from backend.paper_comparator import PaperComparator
from backend.summary_cache import save_summary, load_summary


print("\nARIA REAL PAPER COMPARISON TEST")
print("=" * 50)


summarizer = PaperSummarizer()


def get_paper_summary(file_path):

    document_name = file_path.split("\\")[-1]

    # Check whether summary already exists
    cached_summary = load_summary(document_name)

    if cached_summary:
        print(f"\nUsing cached summary: {document_name}")
        return cached_summary

    print(f"\nGenerating new summary: {document_name}")

    document = load_pdf(file_path)

    result = summarizer.summarize_document(document)

    save_summary(result)

    print(f"Summary saved: {document_name}")

    return result


# Step 1: Get summaries
summary_1 = get_paper_summary("data/uploads/P01.pdf")
summary_2 = get_paper_summary("data/uploads/P02.pdf")


# Step 2: Compare papers
print("\nComparing research papers...")

comparator = PaperComparator()

comparison_result = comparator.compare_papers([
    summary_1,
    summary_2
])


# Step 3: Display results
print("\n" + "=" * 50)
print("ARIA RESEARCH PAPER COMPARISON")
print("=" * 50)

print("Papers compared:", comparison_result["paper_count"])

for paper in comparison_result["papers"]:
    print("\nDocument:", paper["document_name"])
    print("Title:", paper["document_title"])

print("\nCOMPARISON REPORT")
print("-" * 50)

print(comparison_result["comparison"])


# Step 4: Validate
assert comparison_result["paper_count"] == 2
assert comparison_result["comparison"].strip()

print("\nALL REAL PAPER COMPARISON TESTS PASSED!")