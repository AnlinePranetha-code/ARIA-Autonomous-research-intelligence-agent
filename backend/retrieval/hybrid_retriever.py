from config import TOP_K, RRF_K

from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.dense_retriever import DenseRetriever
from backend.retrieval.fusion import reciprocal_rank_fusion


class HybridRetriever:

    def __init__(self, chunks):

        if not chunks:
            raise ValueError("Chunks cannot be empty.")

        # Initialize BM25
        self.bm25_retriever = BM25Retriever()
        self.bm25_retriever.index_chunks(chunks)

        # Initialize dense retriever
        self.dense_retriever = DenseRetriever()

        self.chunks = chunks

    def search(self, query, top_k=TOP_K):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Retrieve using BM25
        bm25_results = self.bm25_retriever.search(
            query,
            top_k=top_k * 2
        )

        # Retrieve using dense search
        dense_results = self.dense_retriever.search(
            query,
            top_k=top_k * 2
        )

        # Combine both rankings using RRF
        hybrid_results = reciprocal_rank_fusion(
            bm25_results,
            dense_results,
            top_k=top_k,
            rrf_k=RRF_K
        )

        return hybrid_results