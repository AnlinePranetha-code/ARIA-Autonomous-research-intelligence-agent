import chromadb
import numpy as np

from config import CHROMA_DIR


COLLECTION_NAME = "aria_research_chunks"


def get_vector_collection():
    """
    Connect to the persistent ChromaDB database
    and retrieve the ARIA collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "ARIA research paper chunks"}
    )

    return collection


def add_chunks(chunks, embeddings):
    """
    Store text chunks, embeddings, and metadata in ChromaDB.
    """

    if not chunks:
        raise ValueError("Chunk list cannot be empty.")

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            "Number of chunks must match number of embeddings."
        )

    collection = get_vector_collection()

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = [
        {
            "document_id": chunk["document_id"],
            "document_name": chunk["document_name"],
            "document_title": chunk["document_title"],
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"]
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=metadatas
    )

    return len(chunks)


def delete_document_chunks(document_id):
    """
    Delete all chunks belonging to a particular document.
    """

    collection = get_vector_collection()

    collection.delete(
        where={"document_id": document_id}
    )


def get_collection_count():
    """
    Return the total number of stored chunks.
    """

    collection = get_vector_collection()

    return collection.count()