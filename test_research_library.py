from backend.research_library import ResearchLibrary


print("\nARIA RESEARCH LIBRARY TEST")
print("-" * 40)


library = ResearchLibrary()


# Add a sample research paper
sample_document = {
    "document_id": "test_document_001",
    "document_name": "TEST_PAPER.pdf",
    "document_title": "AI Research Paper",
    "document_author": "Test Author",
    "total_pages": 20,
    "total_characters": 15000
}


# Test adding
result = library.add_document(sample_document)

assert result["status"] == "added"
print("Document added successfully!")


# Test duplicate prevention
duplicate_result = library.add_document(sample_document)

assert duplicate_result["status"] == "already_exists"
print("Duplicate prevention working!")


# Test listing
documents = library.list_documents()

assert any(
    doc["document_id"] == "test_document_001"
    for doc in documents
)

print("Document listing working!")


# Test searching
found_document = library.get_document(
    "test_document_001"
)

assert found_document is not None
print("Document retrieval working!")


# Test removal
remove_result = library.remove_document(
    "test_document_001"
)

assert remove_result["status"] == "removed"
assert library.get_document("test_document_001") is None

print("Document removal working!")


print("\nAll research library tests passed!")