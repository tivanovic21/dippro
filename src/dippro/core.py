"""PDF text extraction and code checks. No network access here."""

import math
import re
import unicodedata

import pymupdf
from pydantic import BaseModel


class Item(BaseModel):
    clue: str
    answer: str
    evidence_quote: str


class ItemSet(BaseModel):
    items: list[Item]


def load_pdf(path: str) -> list[str]:
    """Return the text of each page. Page 1 is at index 0."""
    with pymupdf.open(path) as doc:
        pages = [page.get_text().replace("\x00", "") for page in doc]
    if not any(p.strip() for p in pages):
        raise ValueError(f"{path} has no text layer. Use OCR first.")
    return pages


def normalize(text: str) -> str:
    """Keep only letters and digits, so line breaks, hyphens and quote style do not matter."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).replace("­", "")).casefold()


# A shorter quote can match by chance and proves nothing.
MIN_QUOTE_CHARS = 15


def find_quote(quote: str, pages: list[str]) -> list[int]:
    """Return the page numbers that hold the quote: one page, two if it crosses a break, else none."""
    q = normalize(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return []
    norm = [normalize(p) for p in pages]
    for i, page in enumerate(norm):
        if q in page:
            return [i + 1]
    for i in range(len(norm) - 1):
        if q in norm[i] + norm[i + 1]:
            return [i + 1, i + 2]
    return []


def cell_count(answer: str, language: str) -> int:
    """Count grid cells. In Croatian, lj, nj and dž each fill one cell.

    ponytail: a few words (injekcija) have n+j as two letters; add an exception list if it matters.
    """
    letters = normalize(answer)
    if language == "hr":
        letters = re.sub("lj|nj|dž", "x", letters)
    return len(letters)


def contains_answer(clue: str, answer: str) -> bool:
    """True if the answer appears in the clue as whole words (case is ignored)."""
    words = re.findall(r"\w+", answer.casefold())
    return bool(words) and re.search(r"\b" + r"\W+".join(words) + r"\b", clue.casefold()) is not None


def check(item: Item, quote_found: bool, max_words: int, max_chars: int, language: str) -> list[str]:
    """Return the error list for one item. An empty list means that the item passed."""
    errors = []
    if not normalize(item.answer):
        errors.append("empty answer")
    if not normalize(item.clue):
        errors.append("empty clue")
    if len(item.answer.split()) > max_words:
        errors.append("too many words")
    if cell_count(item.answer, language) > max_chars:
        errors.append("too long")
    if contains_answer(item.clue, item.answer):
        errors.append("answer in clue")
    if not quote_found:
        errors.append("quote not found")
    return errors


def chunk(pages: list[str], size: int = 2000) -> list[tuple[int, str]]:
    """Split each page into pieces of at most `size` characters, at a line break if possible.

    ponytail: chunks do not cross pages, so a quote over a page break is rejected; add overlap if this matters.
    """
    out = []
    for number, text in enumerate(pages, 1):
        text = text.strip()
        while text:
            cut = len(text) if len(text) <= size else text.rfind("\n", size // 2, size) + 1 or size
            if text[:cut].strip():
                out.append((number, text[:cut].strip()))
            text = text[cut:].strip()
    return out


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b) or 1)


def mmr(query: list[float], vectors: list[list[float]], k: int, weight: float = 0.6) -> list[int]:
    """Return up to k indexes that are relevant to the query and different from each other."""
    relevance = [cosine(query, v) for v in vectors]
    chosen: list[int] = []
    redundancy = [0.0] * len(vectors)
    while len(chosen) < min(k, len(vectors)):
        rest = [i for i in range(len(vectors)) if i not in chosen]
        best = max(rest, key=lambda i: weight * relevance[i] - (1 - weight) * redundancy[i])
        chosen.append(best)
        redundancy = [max(r, cosine(v, vectors[best])) for r, v in zip(redundancy, vectors)]
    return chosen
