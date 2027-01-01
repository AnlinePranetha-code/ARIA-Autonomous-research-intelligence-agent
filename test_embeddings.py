
import numpy as np

from backend.pdf_loader import load_pdf
from backend.text_chunker import create_chunks

from backend.embeddings import (
    generate_embeddings,
    generate_query_embedding,
    get_embedding_dimension
)


# Load research paper
document = load_pdf("data/uploads/P01.pdf")

# Generate chunks
chunks = create_chunks(document)

# Extract chunk text
texts = [
    chunk["text"]
    for chunk in chunks
]

print("\nARIA EMBEDDING TEST")
print("-" * 40)

# Generate embeddings
embeddings = generate_embeddings(texts)

# Generate query embedding
query = "How does Orca improve transformer model serving?"

query_embedding = generate_query_embedding(query)

# Results
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Query embedding shape:", query_embedding.shape)
print("Embedding dimension:", get_embedding_dimension())

# Validation
assert embeddings.shape[0] == len(chunks)
assert embeddings.shape[1] == 384
assert query_embedding.shape == (384,)

assert np.all(np.isfinite(embeddings))
assert np.all(np.isfinite(query_embedding))

# Check normalization
norm = np.linalg.norm(embeddings[0])

assert np.isclose(norm, 1.0, atol=1e-5)

print("\nAll embedding validation tests passed!")
