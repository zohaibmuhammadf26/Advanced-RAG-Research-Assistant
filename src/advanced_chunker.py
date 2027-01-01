# FEATURE 3: Recursive chunking that keeps the metadata of every chunk.

from langchain_text_splitters import RecursiveCharacterTextSplitter  # LangChain's recursive splitter


class AdvancedChunker:  # Splits page/section blocks into smaller chunks for searching

    def __init__(self, chunk_size=800, chunk_overlap=150):  # Sizes are measured in characters
        self.splitter = RecursiveCharacterTextSplitter(  # Create the recursive splitter
            chunk_size=chunk_size,  # A chunk is at most this many characters
            chunk_overlap=chunk_overlap,  # Neighbouring chunks share this many characters, so no idea is cut off
            separators=[  # Where to cut, tried in this order ("recursive" = try the next one only if needed)
                "\n\n",  # 1st choice: between paragraphs
                "\n",  # 2nd choice: between lines
                ". ",  # 3rd choice: between sentences
                " ",  # 4th choice: between words
                "",  # Last resort: between characters
            ],
        )

    def split(self, blocks: list[dict]) -> list[dict]:  # Takes the loader's blocks, returns chunks
        chunks = []  # All chunks from all blocks
        counters = {}  # Keeps a running chunk number per document, so every chunk ID is unique

        for block in blocks:  # Go through each page/section block
            pieces = self.splitter.split_text(block["text"])  # Cut the block's text into smaller pieces

            for piece in pieces:  # Turn each piece into a chunk with metadata
                document = block["document"]  # The paper this piece belongs to
                number = counters.get(document, 0)  # This document's next chunk number (starts at 0)
                counters[document] = number + 1  # Move the counter on for the next chunk

                chunks.append({  # Save the chunk
                    "id": f"{document}::chunk_{number}",  # Unique ID, e.g. "attention.pdf::chunk_12"
                    "text": piece,  # The chunk text that gets embedded and searched
                    "document": document,  # Copied from the block: paper name
                    "page": block["page"],  # Copied from the block: page number
                    "section": block["section"],  # Copied from the block: section heading
                })

        return chunks  # Ready to be embedded and stored
