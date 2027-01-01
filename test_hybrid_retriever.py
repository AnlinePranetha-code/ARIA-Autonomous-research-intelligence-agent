from backend.pdf_loader import load_pdf
from backend.text_chunker import create_chunks

from backend.retrieval.hybrid_retriever import HybridRetriever


# Load research paper
document = load_pdf("data/uploads/P01.pdf")

# Create chunks
chunks = create_chunks(document)

# Initialize hybrid retriever
retriever = HybridRetriever(chunks)

# Research question
query = "How does Orca improve transformer model serving?"

# Perform hybrid search
results = retriever.search(query, top_k=5)


print("\nARIA HYBRID RETRIEVAL TEST")
print("-" * 40)

print("Document:", document["document_name"])
print("Total indexed chunks:", len(chunks))
print("Search query:", query)
print("Retrieved results:", len(results))


for i, result in enumerate(results, start=1):

    print(f"\nRESULT {i}")
    print("-" * 30)

    print("Document:", result["document_name"])
    print("Page:", result["page_number"])
    print("RRF Score:", round(result["rrf_score"], 6))

    print("\nText preview:")
    print(result["text"][:300])


# Validation
assert len(results) == 5

assert all(
    "chunk_id" in result
    and "page_number" in result
    and "rrf_score" in result
    for result in results
)

assert len({
    result["chunk_id"]
    for result in results
}) == len(results)

print("\nAll hybrid retrieval validation tests passed!")