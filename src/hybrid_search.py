# FEATURE 6: Combine semantic and BM25 results with Reciprocal Rank Fusion (RRF).


def reciprocal_rank_fusion(result_lists: list[list[dict]], k=60, top_k=20) -> list[dict]:  # Merges several ranked lists
    fused_scores = {}  # chunk ID -> total RRF score
    chunks_by_id = {}  # chunk ID -> the chunk itself (so we can return it later)

    for results in result_lists:  # One list from semantic search, one from BM25
        for rank, chunk in enumerate(results, start=1):  # rank 1 = best result in that list
            chunk_id = chunk["id"]  # The same chunk has the same ID in both lists
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0) + 1 / (k + rank)  # The RRF formula: add 1 / (k + rank)
            chunks_by_id.setdefault(chunk_id, chunk)  # Remember the chunk the first time we see it

    ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]  # Highest total score first

    return [  # Build the fused result list
        {**chunks_by_id[chunk_id], "score": fused_scores[chunk_id]}  # Chunk + its RRF score
        for chunk_id in ranked_ids  # In fused order
    ]

# Why RRF?
# - Semantic scores (0–1 similarity) and BM25 scores (0–20+) are on different scales, so adding them is unfair.
# - RRF ignores the raw scores and uses only each chunk's RANK (position) in each list.
# - A chunk ranked high in BOTH lists gets two large contributions and rises to the top.
# - k = 60 is the standard value from the original RRF paper; it stops the #1 result from dominating.
#   Example: rank 1 -> 1/61 = 0.0164, rank 2 -> 1/62 = 0.0161, rank 10 -> 1/70 = 0.0143.


class HybridSearch:  # Runs both searches and fuses them

    def __init__(self, semantic_search, bm25_search):  # Receives the two search engines
        self.semantic_search = semantic_search  # Meaning-based search
        self.bm25_search = bm25_search  # Keyword-based search

    def search(self, query: str, top_k=20) -> dict:  # Returns every stage's results so the UI can show them
        semantic_results = self.semantic_search.search(query, top_k=top_k)  # Step 1: semantic search
        bm25_results = self.bm25_search.search(query, top_k=top_k)  # Step 2: BM25 keyword search
        fused_results = reciprocal_rank_fusion(  # Step 3: merge both lists
            [semantic_results, bm25_results], top_k=top_k
        )
        return {  # Return all three so you can compare them
            "semantic": semantic_results,
            "bm25": bm25_results,
            "fused": fused_results,
        }
