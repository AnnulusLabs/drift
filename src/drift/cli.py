from __future__ import annotations

import argparse
import json

from .core import HashingEmbedder, SentenceTransformerEmbedder, analyze_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a semantic diff on two text files.")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument(
        "--embedder",
        choices=("sentence-transformers", "hashing"),
        default="sentence-transformers",
        help="Embedding backend to use.",
    )
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformer model name.")
    return parser


def select_embedder(kind: str, model: str):
    if kind == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model)


def render_table(payload: dict[str, object]) -> str:
    lines = []
    for section in payload["sections"]:
        lines.append(
            "[{index}] {classification} | text={text_similarity:.2f} semantic={semantic_similarity:.2f}".format(
                **section
            )
        )
        lines.append(f"  {section['summary']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = analyze_paths(args.before, args.after, embedder=select_embedder(args.embedder, args.model))
    payload = report.to_dict()
    if args.format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print(render_table(payload))
    return 0
