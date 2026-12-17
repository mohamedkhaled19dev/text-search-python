"""Command line entry point.

    python3 -m textsearch <file-or-directory> [--top N] <query terms...>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .index import InvertedIndex

TEXT_SUFFIXES = {"", ".txt", ".md", ".log"}


def collect_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(
        child
        for child in path.iterdir()
        if child.is_file() and child.suffix.lower() in TEXT_SUFFIXES
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="textsearch", description="Search a set of text files.")
    parser.add_argument("path", type=Path, help="a file or a directory of text files")
    parser.add_argument("query", nargs="+", help="query terms; every term must match")
    parser.add_argument("--top", type=int, default=10, help="maximum number of results")
    arguments = parser.parse_args(argv)

    if not arguments.path.exists():
        print(f"no such file or directory: {arguments.path}", file=sys.stderr)
        return 1

    query = " ".join(arguments.query)
    index = InvertedIndex()
    for file_path in collect_files(arguments.path):
        index.add_document(str(file_path), file_path.read_text(encoding="utf-8", errors="replace"))
    index.build()

    print(f"Indexed {index.document_count} document(s), {index.term_count} distinct term(s)")
    print(f"Query: {query}\n")

    results = index.search(query, limit=arguments.top)
    if not results:
        print("No document contains every query term.")
        return 0

    for rank, result in enumerate(results, start=1):
        print(f"{rank:2d}. score {result.score:.4f}  {index.label(result.doc)}")
        print(f"    {InvertedIndex.make_snippet(index.text(result.doc), query)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
