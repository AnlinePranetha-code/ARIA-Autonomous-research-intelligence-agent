from backend.pdf_loader import load_pdf
from backend.text_chunker import create_chunks

from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.dense_retriever import DenseRetriever

from backend.retrieval.fusion import reciprocal_rank_fusion


# Load document
document = load_pdf("data/uploads/P01.pdf")

# Create chunks
chunks = create_chunks(document)

# BM25 retrieval
bm25 = BM25Retriever()
bm25.index_chunks(chunks)

query = "How does Orca improve transformer model serving?"

bm25_results = bm25.search(query, top_k=10)

# Dense retrieval
dense = DenseRetriever()
dense_results = dense.search(query, top_k=10)

# RRF fusion
final_results = reciprocal_rank_fusion(
    bm25_results,
    dense_results,
    top_k=5
)

print("\nARIA RRF FUSION TEST")
print("-" * 40)

print("BM25 results:", len(bm25_results))
print("Dense results:", len(dense_results))
print("Final fused results:", len(final_results))

for i, result in enumerate(final_results, start=1):

    print(f"\nRESULT {i}")
    print("-" * 30)

    print("Document:", result["document_name"])
    print("Page:", result["page_number"])
    print("RRF Score:", round(result["rrf_score"], 6))
    print("Text:", result["text"][:250])


# Validation
assert len(final_results) == 5

assert all(
    "rrf_score" in result
    for result in final_results
)

assert all(
    "page_number" in result
    for result in final_results
)

assert len({
    result["chunk_id"]
    for result in final_results
}) == len(final_results)

print("\nAll RRF fusion validation tests passed!")