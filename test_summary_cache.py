from backend.summary_cache import save_summary, load_summary

print("\nARIA SUMMARY CACHE TEST")
print("-" * 40)

sample = {
    "document_name": "TEST.pdf",
    "document_title": "Sample Research Paper",
    "total_pages": 10,
    "summary": "This is a sample summary.",
    "section_summaries": [],
    "source_pages": [1, 2, 3]
}

# Save summary
path = save_summary(sample)
print("Summary saved:", path)

# Load summary
loaded = load_summary("TEST.pdf")

assert loaded is not None
assert loaded["summary"] == sample["summary"]
assert loaded["document_name"] == "TEST.pdf"

print("Summary loaded successfully!")
print("All cache tests passed!")