"""Model providers. Each provider has generate() for JSON output and embed() for vectors."""

import os

from pydantic import BaseModel


class Gemini:
    default_model = "gemini-3.8-flash"
    # Do not change without a new ingestion: vectors of different models cannot be compared.
    embedding_model = "gemini-embedding-001"

    def __init__(self, model: str | None = None):
        from google import genai
        from google.genai import types

        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env.")
        self.model = model or self.default_model
        self.types = types
        # Gemini often returns 503 at peak load. Few retries: they also use quota.
        retry = types.HttpRetryOptions(attempts=4, initial_delay=2, max_delay=20)
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=180_000, retry_options=retry)
        )

    def generate(self, system: str, prompt: str, schema: type[BaseModel]):
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self.types.GenerateContentConfig(
                system_instruction=system, response_mime_type="application/json", response_schema=schema
            ),
        )
        if not isinstance(response.parsed, schema):
            reason = response.candidates[0].finish_reason if response.candidates else response.prompt_feedback
            raise RuntimeError(f"Gemini returned no valid output ({reason}).")
        return response.parsed

    def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), 50):
            response = self.client.models.embed_content(
                model=self.embedding_model,
                contents=texts[i : i + 50],
                config=self.types.EmbedContentConfig(
                    output_dimensionality=768, task_type="RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
                ),
            )
            vectors += [e.values for e in response.embeddings]
        return vectors


PROVIDERS = {"gemini": Gemini}
