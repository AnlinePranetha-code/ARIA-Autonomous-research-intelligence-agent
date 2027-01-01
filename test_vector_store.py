import numpy as np

from backend.pdf_loader import load_pdf
from backend.text_chunker import create_chunks
from backend.embeddings import generate_embeddings

from backend.vector_store import (
    add_chunks,
    get_collection_count,
    get_vector_collection
)


# Load PDF
document = load_pdf("data/uploads/P01.pdf")

# Generate chunks
chunks = create_chunks(document)

# Generate embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)


print("\nARIA VECTOR STORE TEST")
print("-" * 40)

# Store chunks
stored_count = add_chunks(chunks, embeddings)

print("Chunks submitted:", stored_count)
print("Total chunks in database:", get_collection_count())

# Retrieve a stored chunk to verify its contents
collection = get_vector_collection()

result = collection.get(
    ids=[chunks[0]["chunk_id"]],
    include=["documents", "metadatas"]
)

print("\nFIRST STORED CHUNK")
print("-" * 40)

print("Document:", result["metadatas"][0]["document_name"])
print("Page:", result["metadatas"][0]["page_number"])
print("Text preview:", result["documents"][0][:200])

# Validation
assert stored_count == len(chunks)
assert get_collection_count() >= len(chunks)

assert result["ids"][0] == chunks[0]["chunk_id"]
assert result["metadatas"][0]["page_number"] == chunks[0]["page_number"]
assert result["documents"][0] == chunks[0]["text"]

print("\nAll vector store validation tests passed!")