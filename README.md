# dippro

Generates crossword clues and answers from PDFs. Each item has a quote from the source.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and Postgres with pgvector.
2. Run `uv sync` and `createdb dippro`. To use a different database, set `DATABASE_URL`.
3. Create a file `.env` in this folder with the line `GEMINI_API_KEY=...`. Git ignores it.

## Use

    uv run dippro ingest slides1.pdf slides2.pdf --collection pp
    uv run dippro generate --collection pp --topic "PRAM" --count 10 --max-words 1 --max-chars 10 --language en

The output is JSON. `items` passed all code checks. `rejected` did not, and each one has `errors`.
The program sends the text of the files to the model provider.

`--mode naive` uses top-k vector search only. `dippro baseline file.pdf` uses no retrieval (full text in the prompt).

## Pipeline

1. Ingestion: PDF text per page, chunks of at most 2,000 characters, embeddings, full-text index.
2. Request: the model lists subtopics from retrieved passages; each gets a hybrid search (vector + full text).
3. MMR selects different passages.
4. The model writes 1.5 times the missing count. Code checks each item. Up to 3 rounds.

## Test

    uv run pytest
