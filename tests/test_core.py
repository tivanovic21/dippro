import json
import sys

import pymupdf
import pytest

from dippro import cli
from dippro.core import Item, ItemSet, cell_count, check, contains_answer, find_quote, load_pdf

PAGES = ["The cat lived in a cas-\ntle near “Dubrovnik” and", "slept on the old wall every day."]
GOOD = Item(clue="Old building of the cat", answer="castle", evidence_quote="The cat lived in a castle near")


def errors(**change):
    return check(GOOD.model_copy(update=change), PAGES, max_words=1, max_chars=8, language="en")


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


def test_cli_with_fake_provider(tmp_path, monkeypatch, capsys):
    pdf = make_pdf(tmp_path / "a.pdf", "The cat lived in a castle near the sea.")
    monkeypatch.setitem(cli.PROVIDERS, "gemini", lambda s, p, m: ItemSet(items=[GOOD, GOOD]))
    monkeypatch.setattr(sys, "argv", ["dippro", pdf, "--topic", "cat"])
    cli.main()
    items = json.loads(capsys.readouterr().out)["items"]
    assert items[0]["pages"] == [1] and items[0]["errors"] == []
    assert items[1]["errors"] == ["duplicate answer"]
