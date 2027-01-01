# Turns text into vectors (lists of numbers) so similar meanings end up close together.

from sentence_transformers import SentenceTransformer  # Library that runs embedding models locally


class EmbeddingService:  # Wraps the embedding model

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):  # A small, fast, free model
        self.model = SentenceTransformer(model_name)  # Downloads once, then runs on your machine

    def generate(self, texts: list[str]) -> list[list[float]]:  # Many texts in, one vector per text out
        embeddings = self.model.encode(  # Run the model
            texts,  # The texts to embed
            normalize_embeddings=True,  # Scale every vector to length 1, so cosine similarity works well
        )
        return embeddings.tolist()  # Convert from a numpy array to plain Python lists
