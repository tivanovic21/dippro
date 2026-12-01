import argparse
import json
import sys

from dotenv import find_dotenv, load_dotenv

from dippro import rag, store
from dippro.core import ItemSet, check, find_quote, load_pdf, normalize
from dippro.providers import PROVIDERS


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def baseline(args, provider) -> tuple[list[dict], list[dict]]:
    """Setup A: the full text of one PDF in one prompt, one call, no regeneration."""
    pages = load_pdf(args.pdf)
    source = "\n".join(f"[page {i}]\n{p}" for i, p in enumerate(pages, 1))
    prompt = (
        f"<passages>\n{source}\n</passages>\n\nTopic: {args.topic}\nLanguage: {rag.LANGUAGES[args.language]}\n"
        f"Write {args.count} items. Each answer: at most {args.max_words} word(s) and at most {args.max_chars} letters."
    )
    accepted, rejected = [], []
    seen: set[str] = set()
    for item in provider.generate(rag.SYSTEM, prompt, ItemSet).items[: args.count]:
        found = find_quote(item.evidence_quote, pages)
        errors = check(item, bool(found), args.max_words, args.max_chars, args.language)
        if normalize(item.answer) in seen:
            errors.append("duplicate answer")
        seen.add(normalize(item.answer))
        row = {**item.model_dump(), "file": args.pdf, "page": found[0] if found else None}
        if errors:
            rejected.append({**row, "errors": errors})
        else:
            accepted.append(row)
    return accepted, rejected


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--provider", choices=PROVIDERS, default="gemini")
    common.add_argument("--model", help="override the default model of the provider")
    request = argparse.ArgumentParser(add_help=False)
    request.add_argument("--topic", required=True)
    request.add_argument("--count", type=positive, default=10)
    request.add_argument("--max-words", type=positive, default=1)
    request.add_argument("--max-chars", type=positive, default=12)
    request.add_argument("--language", choices=rag.LANGUAGES, default="en")

    parser = argparse.ArgumentParser(prog="dippro", description="Generate crossword clues from teaching material.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", parents=[common], help="parse, chunk, embed and store PDFs")
    p.add_argument("pdfs", nargs="+")
    p.add_argument("--collection", default="default")
    p = sub.add_parser("generate", parents=[common, request], help="generate items with RAG")
    p.add_argument("--collection", default="default")
    p.add_argument("--mode", choices=["naive", "coverage"], default="coverage")
    p = sub.add_parser("baseline", parents=[common, request], help="generate items from one PDF, full text in prompt")
    p.add_argument("pdf")
    args = parser.parse_args()
    load_dotenv(find_dotenv(usecwd=True))

    try:
        provider = PROVIDERS[args.provider](args.model)
        if args.command == "ingest":
            with store.connect() as conn:
                rag.ingest(conn, provider, args.collection, args.pdfs)
            return
        if args.command == "baseline":
            accepted, rejected = baseline(args, provider)
        else:
            with store.connect() as conn:
                accepted, rejected = rag.generate(
                    conn, provider, args.collection, args.topic, args.count,
                    args.max_words, args.max_chars, args.language, args.mode,
                )
    except Exception as e:  # show one line to the user, not a traceback
        sys.exit(f"error: {e}")
    json.dump({"items": accepted, "rejected": rejected}, sys.stdout, ensure_ascii=False, indent=2)
    print()
    print(f"{len(accepted)} of {args.count} items ready, {len(rejected)} rejected", file=sys.stderr)
