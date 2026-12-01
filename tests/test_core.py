import json
import sys

import psycopg
import pymupdf
import pytest

from dippro import cli, rag, store
from dippro.core import Item, ItemSet, cell_count, check, chunk, contains_answer, find_quote, load_pdf, mmr

PAGES = ["The cat lived in a cas-\ntle near “Dubrovnik” and", "slept on the old wall every day."]
GOOD = Item(clue="Old building of the cat", answer="castle", evidence_quote="The cat lived in a castle near")


def check_item(item, **kw):
    return check(item, bool(find_quote(item.evidence_quote, PAGES)), **kw)


def errors(**change):
    return check_item(GOOD.model_copy(update=change), max_words=1, max_chars=8, language="en")


def test_good_item_passes():
    assert errors() == []


@pytest.mark.parametrize(
    "change, error",
    [
        ({"answer": "big cat"}, "too many words"),
        ({"answer": "fortresses"}, "too long"),
        ({"answer": " "}, "empty answer"),
        ({"clue": "The Castle of the cat"}, "answer in clue"),
        ({"evidence_quote": "The dog lived in a castle near"}, "quote not found"),
        ({"evidence_quote": ""}, "quote not found"),
        ({"evidence_quote": "cat"}, "quote not found"),
    ],
)
def test_bad_item(change, error):
    assert error in errors(**change)


def test_find_quote_ignores_line_breaks_hyphens_and_quote_style():
    assert find_quote('lived in a castle near "Dubrovnik"', PAGES) == [1]


def test_find_quote_across_pages():
    assert find_quote("near Dubrovnik and slept on the old wall", PAGES) == [1, 2]


def test_croatian_digraphs_fill_one_cell():
    assert cell_count("ljubav", "hr") == 5
    assert cell_count("džep", "hr") == 3
    assert cell_count("ljubav", "en") == 6


def test_answer_leak_needs_whole_words():
    assert contains_answer("King of the hill", "king")
    assert not contains_answer("He was thinking", "king")


def make_pdf(path, text):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    return str(path)


def test_load_pdf_rejects_pdf_without_text(tmp_path):
    with pytest.raises(ValueError):
        load_pdf(make_pdf(tmp_path / "empty.pdf", ""))


class FakeProvider:
    def __init__(self, model=None):
        pass

    def generate(self, system, prompt, schema):
        return ItemSet(items=[GOOD, GOOD])


def test_cli_baseline(tmp_path, monkeypatch, capsys):
    pdf = make_pdf(tmp_path / "a.pdf", "The cat lived in a castle near the sea.")
    monkeypatch.setitem(cli.PROVIDERS, "gemini", FakeProvider)
    monkeypatch.setattr(sys, "argv", ["dippro", "baseline", pdf, "--topic", "cat"])
    cli.main()
    out = json.loads(capsys.readouterr().out)
    assert out["items"][0]["page"] == 1
    assert out["rejected"][0]["errors"] == ["duplicate answer"]


def test_chunk_keeps_all_text_and_size():
    text = "line of words\n" * 500
    parts = chunk([text, "  ", "x" * 5000])
    assert {page for page, _ in parts} == {1, 3}
    assert all(len(t) <= 2000 for _, t in parts)
    assert "".join(t for p, t in parts if p == 3) == "x" * 5000
    assert "".join("".join(t.split()) for p, t in parts if p == 1) == "".join(text.split())


def test_mmr_prefers_diverse():
    # 0 and 1 are the same; 2 is less relevant but different.
    assert mmr([1, 0.2], [[1, 0], [1, 0], [0.5, 1]], 2) == [0, 2]


def test_rag_regenerates_missing_items(monkeypatch):
    texts = ["The cat lived in a castle near the sea. The dog slept beside the old mill."]
    chunks = [store.Chunk(1, "a.pdf", 4, texts[0], [1.0])]
    monkeypatch.setattr(rag, "retrieve", lambda *a: chunks)
    bad = GOOD.model_copy(update={"answer": "ship", "evidence_quote": "The ship sailed far away from land"})
    dog = Item(clue="Animal near the mill", answer="dog", evidence_quote="The dog slept beside the old mill")
    batches = iter([[GOOD, GOOD, bad], [dog]])

    class P:
        def generate(self, *a):
            return ItemSet(items=next(batches))

    accepted, rejected = rag.generate(None, P(), "c", "t", 2, 1, 8, "en")
    assert [i["answer"] for i in accepted] == ["castle", "dog"]
    assert accepted[0]["page"] == 4
    assert [r["errors"] for r in rejected] == [["duplicate answer"], ["quote not found"]]


def vec(*values):
    return list(values) + [0.0] * (768 - len(values))


def test_store_search_and_isolation():
    """Needs the local Postgres. Everything runs in one transaction that is rolled back."""
    try:
        conn = store.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    with conn.transaction(force_rollback=True):
        store.add_file(conn, "t-a", "a.pdf", "h", [(1, "the PRAM model"), (2, "cache lines")], [vec(1, 0), vec(0, 1)])
        store.add_file(conn, "t-b", "b.pdf", "h", [(1, "PRAM secret")], [vec(1, 0)])
        assert store.has_file(conn, "t-a", "h") and not store.has_file(conn, "t-a", "x")
        # The vector points at page 2, and the word at page 1: both must be found, only in t-a.
        hits = store.search(conn, "t-a", "what is pram?", vec(0, 1), 5)
        assert {(h.file, h.page) for h in hits} == {("a.pdf", 1), ("a.pdf", 2)}
        assert store.search(conn, "t-a", "", vec(0, 1), 1, hybrid=False)[0].page == 2
        # Text without words must not break the query.
        assert store.search(conn, "t-a", "?!", vec(1, 0), 1)[0].page == 1
    conn.close()
