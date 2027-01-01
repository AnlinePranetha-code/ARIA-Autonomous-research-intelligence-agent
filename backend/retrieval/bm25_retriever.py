from rank_bm25 import BM25Okapi
import re


class BM25Retriever:

    def __init__(self):
        self.bm25 = None
        self.chunks = []

    def tokenize(self, text):
        """
        Convert text into lowercase word tokens.
        """
        return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    def index_chunks(self, chunks):
        """
        Build BM25 index from document chunks.
        """

        if not chunks:
            raise ValueError("Cannot index empty chunks.")

        self.chunks = chunks

        tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query, top_k=5):
        """
        Retrieve relevant chunks using BM25.
        """

        if self.bm25 is None:
            raise RuntimeError("BM25 index has not been created.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:

            chunk = self.chunks[index].copy()

            chunk["bm25_score"] = float(scores[index])

            results.append(chunk)

        return results