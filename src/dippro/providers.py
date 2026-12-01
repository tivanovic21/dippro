"""One function per model provider: (system, prompt, model) -> ItemSet. Add other providers to PROVIDERS."""

import os

from dippro.core import ItemSet


def gemini(system: str, prompt: str, model: str | None) -> ItemSet:
    from google import genai
    from google.genai import types

    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env.")
    # Gemini often returns 503 at peak load, so retry a few times.
    options = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=5, initial_delay=2, max_delay=30))
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=options)  # keep the reference: the SDK closes unused clients
    response = client.models.generate_content(
        model=model or "gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=ItemSet,
        ),
    )
    if not isinstance(response.parsed, ItemSet):
        reason = response.candidates[0].finish_reason if response.candidates else response.prompt_feedback
        raise RuntimeError(f"Gemini returned no valid items ({reason}).")
    return response.parsed


PROVIDERS = {"gemini": gemini}
