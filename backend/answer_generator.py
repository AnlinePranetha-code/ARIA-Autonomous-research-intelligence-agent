
from backend.gemini_client import generate_response


class AnswerGenerator:

    def __init__(self, hybrid_retriever):
        self.retriever = hybrid_retriever

    def generate_answer(self, question, top_k=5):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        # Retrieve relevant research passages
        retrieved_chunks = self.retriever.search(
            question,
            top_k=top_k
        )

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": (
                    "I could not find relevant information "
                    "in the uploaded research papers."
                ),
                "evidence": []
            }

        # Build research context
        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):

            context_parts.append(
                f"""
SOURCE [{index}]
Document: {chunk['document_name']}
Page: {chunk['page_number']}
Passage:
{chunk['text']}
"""
            )

        research_context = "\n".join(context_parts)

        # Construct grounded prompt
        prompt = f"""
You are ARIA, an academic research assistant.

Answer the user's question using ONLY the research
passages provided below.

STRICT RULES:

1. Use only information supported by the provided passages.
2. Do not use outside knowledge to fill missing information.
3. Do not invent facts, statistics, authors, or conclusions.
4. If the passages do not contain enough information,
   clearly state that the available evidence is insufficient.
5. Cite supporting passages using their source labels,
   such as [1] or [2].
6. Do not invent PDF page numbers or document names.
7. Explain the answer clearly in an academic but
   understandable style.
8. If sources disagree, mention the disagreement.

RESEARCH PASSAGES:

{research_context}

USER QUESTION:

{question}

Write a clear, evidence-grounded answer with source labels.
"""

        # Generate answer using Gemini
        answer = generate_response(prompt)

        return {
            "question": question,
            "answer": answer,
            "evidence": retrieved_chunks
        }
