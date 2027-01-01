
from functools import lru_cache

from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MODEL
import time

class GeminiClientError(Exception):
    """Raised when Gemini API requests fail."""
    pass


@lru_cache(maxsize=1)
def get_gemini_client():
    """
    Create and reuse the Gemini API client.
    """

    if not GEMINI_API_KEY:
        raise GeminiClientError(
            "Gemini API key is missing. Check your .env file."
        )

    return genai.Client(api_key=GEMINI_API_KEY)



def generate_response(
    prompt,
    temperature=0.2,
    max_output_tokens=2048
):
    """
    Generate a Gemini response with automatic retries
    for temporary API failures.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = get_gemini_client()

    retry_delays = [10]

    for attempt in range(2):

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_output_tokens
                )
            )

            answer = response.text

            if not answer:
                raise GeminiClientError(
                    "Gemini returned an empty response."
                )

            return answer.strip()

        except GeminiClientError:
            raise

        except Exception as error:

            status_code = getattr(
                error, "code", None
            )

            if status_code is None:
                status_code = getattr(
                    error, "status_code", None
                )

            is_temporary = (
                status_code in [429, 500, 502, 503, 504]
                or any(
                    code in str(error)
                    for code in [
                        "429",
                        "500",
                        "502",
                        "503",
                        "504"
                    ]
                )
            )

            if is_temporary and attempt < 3:

                wait_time = retry_delays[attempt]

                print(
                    f"Gemini temporarily unavailable. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)
                continue

            raise GeminiClientError(
                f"Gemini API request failed: {error}"
            ) from error
