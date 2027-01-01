from collections import defaultdict


def reciprocal_rank_fusion(
    bm25_results,
    dense_results,
    top_k=5,
    rrf_k=60
):
    """
    Combine BM25 and dense retrieval rankings using RRF.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")

    scores = defaultdict(float)
    chunk_data = {}

    # Process BM25 ranking
    for rank, chunk in enumerate(bm25_results, start=1):

        chunk_id = chunk["chunk_id"]

        scores[chunk_id] += 1 / (rrf_k + rank)
        chunk_data[chunk_id] = chunk.copy()

    # Process dense ranking
    for rank, chunk in enumerate(dense_results, start=1):

        chunk_id = chunk["chunk_id"]

        scores[chunk_id] += 1 / (rrf_k + rank)

        if chunk_id not in chunk_data:
            chunk_data[chunk_id] = chunk.copy()

    # Sort by combined RRF score
    ranked_chunks = sorted(
        scores,
        key=lambda chunk_id: scores[chunk_id],
        reverse=True
    )

    results = []

    for chunk_id in ranked_chunks[:top_k]:

        chunk = chunk_data[chunk_id]

        chunk["rrf_score"] = scores[chunk_id]

        results.append(chunk)

    return results