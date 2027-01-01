from backend.embeddings import generate_query_embedding
from backend.vector_store import get_vector_collection


class DenseRetriever:

    def __init__(self):
        self.collection = get_vector_collection()

    def search(self, query, top_k=5):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = generate_query_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_chunks = []

        for chunk_id, text, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):

            retrieved_chunks.append({
                "chunk_id": chunk_id,
                "document_id": metadata["document_id"],
                "document_name": metadata["document_name"],
                "document_title": metadata["document_title"],
                "page_number": metadata["page_number"],
                "chunk_index": metadata["chunk_index"],
                "text": text,
                "dense_distance": float(distance)
            })

        return retrieved_chunks