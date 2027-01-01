
from backend.pdf_loader import load_pdf
from backend.text_chunker import create_chunks

from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.answer_generator import AnswerGenerator


# Load research paper
document = load_pdf("data/uploads/P01.pdf")

# Create chunks
chunks = create_chunks(document)

# Initialize hybrid retrieval
retriever = HybridRetriever(chunks)

# Initialize answer generator
answer_generator = AnswerGenerator(retriever)

# Ask a research question
question = "How does Orca improve transformer model serving?"

# Generate answer
result = answer_generator.generate_answer(
    question,
    top_k=5
)

print("\nARIA ANSWER GENERATOR TEST")
print("-" * 40)

print("Question:", result["question"])

print("\nGENERATED ANSWER")
print("-" * 40)
print(result["answer"])

print("\nRETRIEVED EVIDENCE")
print("-" * 40)

for index, evidence in enumerate(
    result["evidence"],
    start=1
):
    print(f"\nEvidence {index}")
    print("Document:", evidence["document_name"])
    print("Page:", evidence["page_number"])
    print("Passage:", evidence["text"][:200])

# Validation
assert isinstance(result["answer"], str)
assert len(result["answer"].strip()) > 0
assert len(result["evidence"]) == 5

assert all(
    "document_name" in item and "page_number" in item
    for item in result["evidence"]
)

print("\nAll answer generator validation tests passed!")
