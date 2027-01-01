from backend.retrieval.dense_retriever import DenseRetriever

query = "How does Orca improve transformer model serving?"

retriever = DenseRetriever()

results = retriever.search(query, top_k=5)

print("\nARIA DENSE RETRIEVAL TEST")
print("-" * 40)

print("Search query:", query)
print("Retrieved results:", len(results))

for i, result in enumerate(results, start=1):

    print(f"\nRESULT {i}")
    print("-" * 30)

    print("Document:", result["document_name"])
    print("Page:", result["page_number"])
    print("Dense score:", round(result["dense_distance"], 4))
    print("Text:", result["text"][:250])

assert len(results) == 5
assert all("page_number" in result for result in results)
assert all("dense_distance" in result for result in results)

print("\nAll dense retrieval validation tests passed!")
