# FEATURE 11: Measure retrieval quality with Precision@5 and Recall@5.

import json  # Reads and writes the test set file
from pathlib import Path  # For the file path

# The test set lives in evaluation/eval_set.json in the project folder.
EVAL_SET_PATH = Path(__file__).resolve().parent.parent / "evaluation" / "eval_set.json"

K = 5  # The "@5" in Precision@5 and Recall@5: we judge only the top 5 results


def load_eval_set() -> list[dict]:  # Reads the test questions from disk
    if not EVAL_SET_PATH.exists():  # No file yet
        return []  # Start with an empty test set
    return json.loads(EVAL_SET_PATH.read_text())  # Parse the JSON list


def save_eval_set(eval_set: list[dict]):  # Writes the test questions to disk
    EVAL_SET_PATH.parent.mkdir(exist_ok=True)  # Create the "evaluation" folder if needed
    EVAL_SET_PATH.write_text(json.dumps(eval_set, indent=2))  # Save as readable JSON


def precision_at_k(retrieved: list[dict], relevant: set, k=K) -> float:  # What share of the top k results are relevant?
    top_k = retrieved[:k]  # Only the first k results count
    hits = sum(  # Count relevant results
        1 for chunk in top_k  # For each of the top k chunks
        if (chunk["document"], chunk["page"]) in relevant  # Relevant = it comes from a page marked as correct
    )
    return hits / k  # Divide by k (not by the number returned): returning fewer results is not rewarded


def recall_at_k(retrieved: list[dict], relevant: set, k=K) -> float:  # What share of the correct pages did the top k find?
    if not relevant:  # No correct pages were given for this question
        return 0.0  # Avoid dividing by zero
    found = {(chunk["document"], chunk["page"]) for chunk in retrieved[:k]}  # The distinct pages in the top k
    return len(found & relevant) / len(relevant)  # Correct pages found ÷ all correct pages

# Example with 2 correct pages (paper.pdf p3, p4) and these top-5 results:
#   p3, p7, p3, p9, p1  ->  Precision@5 = 2/5 = 0.40 (two chunks came from p3)
#                           Recall@5    = 1/2 = 0.50 (p3 found, p4 missed)


def evaluate(rag_service, eval_set: list[dict]) -> list[dict]:  # Scores every method on every test question
    methods = {  # Name shown in the UI -> key in the retrieve() result
        "Semantic": "semantic",  # Feature 4 alone
        "BM25": "bm25",  # Feature 5 alone
        "Hybrid (RRF)": "fused",  # Features 4 + 5 + 6
        "Hybrid + Rerank": "reranked",  # Features 4 + 5 + 6 + 7
    }
    rows = []  # One row per question per method

    for item in eval_set:  # Each test question
        relevant = {(item["document"], page) for page in item["pages"]}  # The correct (paper, page) pairs
        stages = rag_service.retrieve(item["question"])  # Run retrieval (no rewriting, so results are repeatable)

        for method_name, stage_key in methods.items():  # Score each method on this question
            rows.append({  # One result row
                "Question": item["question"],  # Which question
                "Method": method_name,  # Which method
                "Precision@5": precision_at_k(stages[stage_key], relevant),  # Score 1
                "Recall@5": recall_at_k(stages[stage_key], relevant),  # Score 2
            })

    return rows  # The UI turns these into tables and averages
