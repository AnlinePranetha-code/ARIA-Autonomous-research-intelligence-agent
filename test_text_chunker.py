
from backend.pdf_loader import load_pdf
from backend.text_chunker import create_chunks


PDF_PATH = "data/uploads/P01.pdf"

# Step 1: Load PDF
document = load_pdf(PDF_PATH)

# Step 2: Generate chunks
chunks = create_chunks(document)

print("\nARIA TEXT CHUNKER - SUCCESS")
print("-" * 40)

print("Document:", document["document_name"])
print("Total pages:", document["total_pages"])
print("Total chunks:", len(chunks))

print("\nFIRST CHUNK")
print("-" * 40)

first_chunk = chunks[0]

print("Chunk ID:", first_chunk["chunk_id"])
print("Document ID:", first_chunk["document_id"])
print("Document:", first_chunk["document_name"])
print("Page:", first_chunk["page_number"])
print("Chunk index:", first_chunk["chunk_index"])
print("Characters:", first_chunk["character_count"])

print("\nText preview:")
print(first_chunk["text"][:300])

# Validation
assert len(chunks) > 0
assert all(chunk["text"] for chunk in chunks)
assert all(chunk["document_id"] == document["document_id"] for chunk in chunks)
assert all(1 <= chunk["page_number"] <= document["total_pages"] for chunk in chunks)
assert len(set(chunk["chunk_id"] for chunk in chunks)) == len(chunks)

print("\nAll chunk validation tests passed!")
