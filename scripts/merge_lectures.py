#!/usr/bin/env python3
"""Merge all markdown lectures into a single file with simple source headers."""

import argparse
from pathlib import Path
from typing import Iterable


def find_markdown_files(root: Path) -> list[Path]:
    """Return sorted list of .md files under root or the file itself."""
    if root.is_file() and root.suffix.lower() == ".md":
        return [root]
    return sorted(p for p in root.rglob("*.md") if p.is_file() and p.suffix.lower() == ".md")


def _iter_merged_blocks(md_files: Iterable[Path], root: Path) -> Iterable[str]:
    """Yield text blocks with SOURCE header for each file."""
    separator = "\n\n" + "=" * 80 + "\n"
    for md_path in md_files:
        try:
            rel_path = md_path.relative_to(root)
        except ValueError:
            rel_path = md_path.name
        text = md_path.read_text(encoding="utf-8", errors="ignore")
        yield f"{separator}SOURCE: {rel_path}\n{'='*80}\n\n{text}"


def merge_lectures(lectures_dir: Path, output_file: Path) -> int:
    """Merge all markdown lectures into a single file and return count."""
    md_files = find_markdown_files(lectures_dir)
    if not md_files:
        print(f"No markdown files found in {lectures_dir}")
        return 0

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as out:
        for block in _iter_merged_blocks(md_files, lectures_dir):
            out.write(block)

    print(f"Merged {len(md_files)} files into {output_file}")
    return len(md_files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge markdown lectures into a single file.")
    parser.add_argument(
        "--lectures-dir",
        type=Path,
        default=Path("app/data/lectures"),
        help="Directory with .md lectures or single .md file (default: app/data/lectures).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("app/data/lectures_all.md"),
        help="Path to merged output file.",
    )
    args = parser.parse_args()

    merge_lectures(args.lectures_dir, args.output)


if __name__ == "__main__":
    main()
