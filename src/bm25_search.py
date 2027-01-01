# FEATURE 5: BM25 keyword search — find chunks that contain the question's exact WORDS.

import re  # Regular expressions, used to split text into words

from rank_bm25 import BM25Okapi  # A ready-made implementation of the BM25 ranking formula


def tokenize(text: str) -> list[str]:  # Turns text into a list of lowercase words
    return re.findall(r"\w+", text.lower())  # \w+ = runs of letters/digits, so punctuation is dropped


class BM25Search:  # Keyword search over all stored chunks

    def __init__(self):  # Starts empty; call build() once chunks exist
        self.chunks = []  # The chunks BM25 searches over
        self.bm25 = None  # The BM25 index (None until built)

    def build(self, chunks: list[dict]):  # (Re)builds the index from every chunk in the database
        self.chunks = chunks  # Keep the chunks so we can return them as results
        if chunks:  # BM25Okapi fails on an empty list, so only build when there is data
            tokenized = [tokenize(chunk["text"]) for chunk in chunks]  # Each chunk becomes a list of words
            self.bm25 = BM25Okapi(tokenized)  # Counts word frequencies and document lengths once, up front
        else:  # No chunks yet
            self.bm25 = None  # Nothing to search

    def search(self, query: str, top_k=20) -> list[dict]:  # Returns the top_k best keyword matches
        if self.bm25 is None:  # Index not built (no papers indexed)
            return []  # No results

        scores = self.bm25.get_scores(tokenize(query))  # One BM25 score per chunk; higher = better keyword match

        ranked = sorted(  # Sort the chunk positions by score
            range(len(scores)),  # Positions 0, 1, 2, ... of all chunks
            key=lambda i: scores[i],  # Sort by that chunk's score
            reverse=True,  # Highest score first
        )[:top_k]  # Keep only the best top_k

        return [  # Build the result list
            {**self.chunks[i], "score": float(scores[i])}  # Copy the chunk and add its BM25 score
            for i in ranked  # For each of the best positions
            if scores[i] > 0  # Score 0 means no query word appears in the chunk, so skip it
        ]

# How BM25 scores a chunk, in plain words:
# - A query word found in the chunk adds points.
# - Rare words (appear in few chunks) add MORE points than common words like "the".
# - Repeating a word helps, but with diminishing returns.
# - Long chunks are slightly penalised, so they don't win just by having more words.
