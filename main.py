# Command-line version (the web UI is app.py). Indexes every PDF in documents/ and answers questions.

from pathlib import Path  # For finding the PDFs

from src.embedding_service import EmbeddingService  # Embedding model
from src.llm_service import LLMService  # Gemini or Groq
from src.rag_service import RAGService  # The full pipeline
from src.reranker import Reranker  # Cross-encoder
from src.vector_store import VectorStore  # ChromaDB

DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"  # Folder with the papers


def main():  # Program entry point
    rag = RAGService(EmbeddingService(), VectorStore(), Reranker())  # Build the pipeline
    llm = LLMService()  # Provider comes from LLM_PROVIDER in .env

    pdfs = [p for p in DOCUMENTS_DIR.iterdir() if p.suffix.lower() == ".pdf"]  # .pdf and .PDF files
    for pdf in pdfs:  # Index each paper
        print(f"Indexed {pdf.name}: {rag.index_pdf(pdf)} chunks")  # Show progress

    history = []  # Chat history, used by the query rewriter
    while True:  # Keep asking until the user types "exit"
        question = input("\nAsk a question (or 'exit'): ").strip()  # Read a question
        if question.lower() == "exit":  # Quit
            break
        if not question:  # Empty input
            continue  # Ask again

        result = rag.ask(question, llm, history)  # Run the pipeline
        if result["search_query"] != question:  # Show the rewrite, if any
            print(f"(Searched as: {result['search_query']})")
        print(f"\n{result['answer']}\n\nSources:")  # The answer
        for number, chunk in enumerate(result["sources"], start=1):  # Numbered sources
            print(f"  [{number}] {chunk['document']} · page {chunk['page']} · {chunk['section']}")

        history += [  # Remember this turn for the next rewrite
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"]},
        ]


if __name__ == "__main__":  # Only run when started directly (python main.py)
    main()
