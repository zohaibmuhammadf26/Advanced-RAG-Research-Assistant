# FEATURE 4: Semantic search — find chunks whose MEANING is close to the question.


class SemanticSearch:  # Combines the embedding model and the vector database

    def __init__(self, embedding_service, vector_store):  # Receives the two services it needs
        self.embedding_service = embedding_service  # Turns the question into a vector
        self.vector_store = vector_store  # Finds the chunks with the closest vectors

    def search(self, query: str, top_k=20) -> list[dict]:  # Returns the top_k most similar chunks
        query_embedding = self.embedding_service.generate([query])[0]  # Embed the question ([0] = first and only vector)
        return self.vector_store.search(query_embedding, top_k=top_k)  # Nearest chunks, best first

# Strength: finds matches even when the words differ ("car" finds "automobile").
# Weakness: can miss exact terms such as model names, acronyms or numbers ("BERT-base", "Table 3").
# BM25 (next file) covers that weakness.
