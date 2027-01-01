from backend.pdf_loader import load_pdf
from backend.text_chunker import create_chunks
from backend.retrieval.bm25_retriever import BM25Retriever

# Load PDF
document = load_pdf("data/uploads/P01.pdf")

# Create chunks
chunks = create_chunks(document)

# Initialize BM25
retriever = BM25Retriever()

# Index chunks
retriever.index_chunks(chunks)

# Search
query = "How does Orca improve transformer model serving?"

results = retriever.search(query, top_k=5)

print("\nARIA BM25 RETRIEVAL TEST")
print("-" * 40)

print("Total indexed chunks:", len(chunks))
print("Search query:", query)
print("Retrieved results:", len(results))

for i, result in enumerate(results, start=1):

    print(f"\nRESULT {i}")
    print("-" * 30)

    print("Document:", result["document_name"])
    print("Page:", result["page_number"])
    print("BM25 Score:", round(result["bm25_score"], 4))
    print("Text:", result["text"][:250])

# Validation
assert len(results) == 5
assert all("page_number" in result for result in results)
assert all("bm25_score" in result for result in results)

print("\nAll BM25 validation tests passed!")