
from backend.gemini_client import (
    generate_response,
    GeminiClientError
)

print("\nARIA GEMINI CONNECTION TEST")
print("-" * 40)

prompt = """
You are ARIA, an AI research assistant.

Explain in simple terms what Retrieval-Augmented Generation (RAG) is.

Keep your answer within 100 words.
"""

try:
    answer = generate_response(prompt)

    print("Gemini connection: Successful")
    print("Model response:")
    print("-" * 40)
    print(answer)

    assert isinstance(answer, str)
    assert len(answer.strip()) > 0

    print("\nAll Gemini validation tests passed!")

except GeminiClientError as error:
    print("\nGemini connection failed:")
    print(error)
