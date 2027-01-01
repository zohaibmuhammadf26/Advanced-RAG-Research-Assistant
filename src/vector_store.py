# Stores chunks, their vectors and their metadata in ChromaDB (a local vector database).

from pathlib import Path  # For building the database folder path

import chromadb  # The vector database library

# The database lives in the "database" folder next to this project, wherever you run it from.
DATABASE_PATH = Path(__file__).resolve().parent.parent / "database"


class VectorStore:  # Wraps ChromaDB so the rest of the code does not need to know its details

    def __init__(self, collection_name="research_papers"):  # A collection is like a table
        self.client = chromadb.PersistentClient(path=str(DATABASE_PATH))  # "Persistent" = saved to disk
        self.collection = self.client.get_or_create_collection(  # Open the collection, or create it the first time
            name=collection_name,  # Name of the collection
            configuration={"hnsw": {"space": "cosine"}},  # Compare vectors using cosine distance
        )

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]):  # Save chunks with their vectors
        self.collection.upsert(  # "upsert" = insert, or overwrite if the ID already exists
            ids=[chunk["id"] for chunk in chunks],  # Unique ID of each chunk
            documents=[chunk["text"] for chunk in chunks],  # The chunk text
            embeddings=embeddings,  # The vector of each chunk (same order as the chunks)
            metadatas=[  # Metadata stored next to each chunk
                {
                    "document": chunk["document"],  # Paper name
                    "page": chunk["page"],  # Page number
                    "section": chunk["section"],  # Section heading
                }
                for chunk in chunks  # One metadata dictionary per chunk
            ],
        )

    def delete_document(self, document_name: str):  # Remove every chunk of one paper
        self.collection.delete(where={"document": document_name})  # Used before re-indexing the same paper

    def search(self, query_embedding: list[float], top_k=20) -> list[dict]:  # Find the closest chunks to a query vector
        count = self.collection.count()  # How many chunks are stored
        if count == 0:  # Nothing indexed yet
            return []  # No results

        results = self.collection.query(  # Ask ChromaDB for the nearest vectors
            query_embeddings=[query_embedding],  # The question's vector (a list, because Chroma accepts many queries)
            n_results=min(top_k, count),  # Cannot ask for more results than there are chunks
        )

        chunks = []  # Results converted into simple dictionaries
        for chunk_id, text, metadata, distance in zip(  # Chroma returns parallel lists; walk them together
            results["ids"][0],  # [0] = results for our first (and only) query
            results["documents"][0],  # Chunk texts
            results["metadatas"][0],  # Chunk metadata
            results["distances"][0],  # Cosine distance: 0 = identical meaning, 2 = opposite
        ):
            chunks.append({  # One result
                "id": chunk_id,  # Chunk ID
                "text": text,  # Chunk text
                **metadata,  # Adds document, page and section keys
                "score": 1 - distance,  # Convert distance to similarity: higher = more similar
            })
        return chunks  # Already sorted from most to least similar

    def get_all_chunks(self) -> list[dict]:  # Load every stored chunk (BM25 needs the whole collection)
        results = self.collection.get(include=["documents", "metadatas"])  # Fetch texts and metadata, not vectors
        return [  # Convert into the same dictionary shape used everywhere else
            {"id": chunk_id, "text": text, **metadata}  # One chunk
            for chunk_id, text, metadata in zip(  # Walk the parallel lists together
                results["ids"], results["documents"], results["metadatas"]
            )
        ]

    def list_documents(self) -> list[str]:  # Names of all indexed papers
        metadatas = self.collection.get(include=["metadatas"])["metadatas"]  # Only metadata is needed
        return sorted({metadata["document"] for metadata in metadatas})  # A set removes duplicates; then sort A–Z

    def reset(self):  # Delete everything in the collection
        name = self.collection.name  # Remember the collection name
        self.client.delete_collection(name)  # Drop the whole collection
        self.collection = self.client.get_or_create_collection(  # Create an empty one with the same settings
            name=name,
            configuration={"hnsw": {"space": "cosine"}},
        )
