# dippro

Generates crossword clues and answers from a PDF. Each item has a quote from the source.
This is step M0: the full-context baseline. The full PDF text goes into one prompt.

## Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. Run `uv sync`.
3. Create a file `.env` in this folder with the line `GEMINI_API_KEY=...`. Git ignores it.

## Use

    uv run dippro book.pdf --topic "the planets" --count 10 --max-words 1 --max-chars 10 --language en

The output is JSON. Each item has `clue`, `answer`, `evidence_quote`, `pages` and `errors`.
An item with an empty `errors` list passed all code checks. The program sends the PDF text to the model provider.

## Test

    uv run pytest
