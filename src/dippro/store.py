"""Postgres storage (pgvector + full-text search)."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import psycopg

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS files (
    id bigserial PRIMARY KEY,
    collection text NOT NULL,
    name text NOT NULL,
    sha256 text NOT NULL,
    UNIQUE (collection, sha256)
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    file_id bigint NOT NULL REFERENCES files ON DELETE CASCADE,
    page int NOT NULL,
    text text NOT NULL,
    embedding vector(768) NOT NULL,
    -- 'simple' has no stemming, but it works for every language; Postgres has no Croatian stemmer.
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks (file_id);
"""
# ponytail: no vector index, so search is an exact scan; add HNSW at about 100,000 chunks.

# Reciprocal rank fusion of the vector ranking and the full-text ranking. Words are joined with OR.
HYBRID = """
WITH mine AS (
    SELECT c.id, c.embedding, c.tsv FROM chunks c JOIN files f ON f.id = c.file_id WHERE f.collection = %(c)s
), q AS (
    SELECT replace(plainto_tsquery('simple', %(text)s)::text, '&', '|')::tsquery AS ts
), v AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(vec)s::vector) AS r
    FROM mine ORDER BY embedding <=> %(vec)s::vector LIMIT 50
), t AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q.ts) DESC) AS r
    FROM mine, q WHERE tsv @@ q.ts ORDER BY ts_rank_cd(tsv, q.ts) DESC LIMIT 50
), fused AS (
    SELECT id, sum(1.0 / (60 + r)) AS score FROM (SELECT * FROM v UNION ALL SELECT * FROM t) u GROUP BY id
)
SELECT c.id, f.name, c.page, c.text, c.embedding::text
FROM fused JOIN chunks c USING (id) JOIN files f ON f.id = c.file_id
ORDER BY score DESC LIMIT %(k)s
"""

NAIVE = """
SELECT c.id, f.name, c.page, c.text, c.embedding::text
FROM chunks c JOIN files f ON f.id = c.file_id
WHERE f.collection = %(c)s ORDER BY c.embedding <=> %(vec)s::vector LIMIT %(k)s
"""


@dataclass
class Chunk:
    id: int
    file: str
    page: int
    text: str
    embedding: list[float]


def connect() -> psycopg.Connection:
    conn = psycopg.connect(os.environ.get("DATABASE_URL", "postgresql://localhost/dippro"))
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def has_file(conn, collection: str, sha256: str) -> bool:
    row = conn.execute("SELECT 1 FROM files WHERE collection = %s AND sha256 = %s", (collection, sha256)).fetchone()
    return row is not None


def add_file(conn, collection: str, path: str, sha256: str, chunks: list[tuple[int, str]], vectors) -> None:
    """Store one file in one transaction, so a failed ingestion leaves nothing behind."""
    with conn.transaction():
        file_id = conn.execute(
            "INSERT INTO files (collection, name, sha256) VALUES (%s, %s, %s) RETURNING id",
            (collection, Path(path).name, sha256),
        ).fetchone()[0]
        conn.cursor().executemany(
            "INSERT INTO chunks (file_id, page, text, embedding) VALUES (%s, %s, %s, %s::vector)",
            [(file_id, page, text, json.dumps(vec)) for (page, text), vec in zip(chunks, vectors, strict=True)],
        )


def search(conn, collection: str, text: str, vector: list[float], k: int, hybrid: bool = True) -> list[Chunk]:
    params = {"c": collection, "text": text, "vec": json.dumps(vector), "k": k}
    rows = conn.execute(HYBRID if hybrid else NAIVE, params).fetchall()
    return [Chunk(i, name, page, body, json.loads(vec)) for i, name, page, body, vec in rows]
