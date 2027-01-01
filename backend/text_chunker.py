
import hashlib

from config import CHUNK_SIZE, CHUNK_OVERLAP


def create_chunks(document):
    """
    Split extracted PDF pages into overlapping text chunks.

    Each chunk preserves its original document and page metadata.
    """

    chunks = []

    for page in document["pages"]:

        text = page["text"].strip()

        if not text:
            continue

        start = 0
        chunk_index = 0

        while start < len(text):

            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:

                chunk_id = hashlib.sha256(
                    (
                        document["document_id"]
                        + str(page["page_number"])
                        + str(chunk_index)
                        + chunk_text
                    ).encode("utf-8")
                ).hexdigest()[:20]

                chunks.append({
                    "chunk_id": chunk_id,
                    "document_id": document["document_id"],
                    "document_name": document["document_name"],
                    "document_title": document["document_title"],
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "character_count": len(chunk_text)
                })

                chunk_index += 1

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks
