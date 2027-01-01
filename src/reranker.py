# FEATURE 7: Rerank the retrieved chunks with a cross-encoder.

from sentence_transformers import CrossEncoder  # A model that reads the question and a chunk TOGETHER


class Reranker:  # Reorders candidate chunks by how well each one answers the question

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):  # Small reranker trained on search data
        self.model = CrossEncoder(model_name)  # Downloads once, then runs locally

    def rerank(self, query: str, chunks: list[dict], top_k=5) -> list[dict]:  # Keeps the best top_k chunks
        if not chunks:  # Nothing to rerank
            return []  # No results

        pairs = [(query, chunk["text"]) for chunk in chunks]  # One (question, chunk) pair per candidate
        scores = self.model.predict(pairs)  # One relevance score per pair; higher = more relevant

        scored = [  # Attach each score to its chunk
            {**chunk, "score": float(score)}  # Copy the chunk and replace its score with the reranker's
            for chunk, score in zip(chunks, scores)  # Chunks and scores are in the same order
        ]
        scored.sort(key=lambda chunk: chunk["score"], reverse=True)  # Best first
        return scored[:top_k]  # Keep only the best top_k for the LLM

# Why rerank after RRF?
# - The embedding model turns the question and each chunk into vectors SEPARATELY, which is fast but rough.
# - A cross-encoder reads the question and the chunk as one input, so it judges relevance much more precisely.
# - It is too slow to run on every chunk, so we run it only on the ~20 candidates that hybrid search found.
