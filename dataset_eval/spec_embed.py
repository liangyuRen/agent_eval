"""Keep SPEC.md's embedded code blocks byte-faithful to the sources.

SPEC.md embeds the full source of every dataset_eval module between markers:

    <!-- embed:dataset_eval/checks_manifest.py -->
    ```python
    ...current file content...
    ```
    <!-- /embed:dataset_eval/checks_manifest.py -->

Editing any module makes the embedded copy stale; refresh with:

    python -m dataset_eval.spec_embed          # rewrite in place
    python -m dataset_eval.spec_embed --check  # exit 1 if stale (review gate)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MARKER = re.compile(
    r"(?P<head><!-- embed:(?P<file>[^\s>]+) -->\n```python\n)"
    r"(?P<body>.*?)"
    r"(?P<tail>\n```\n<!-- /embed:(?P=file) -->)",
    re.S,
)


def embed(spec_path: Path, check: bool = False) -> int:
    text = spec_path.read_text(encoding="utf-8")
    stale: list[str] = []

    def repl(m: re.Match) -> str:
        path = Path(m.group("file"))
        content = path.read_text(encoding="utf-8").rstrip("\n")
        if content != m.group("body"):
            stale.append(path.as_posix())
        return m.group("head") + content + m.group("tail")

    new = MARKER.sub(repl, text)
    if not stale:
        print("[spec] all embedded sources up to date")
        return 0
    if check:
        for f in stale:
            print(f"[spec] STALE: {f}")
        return 1
    spec_path.write_text(new, encoding="utf-8")
    for f in stale:
        print(f"[spec] refreshed: {f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="spec_embed")
    ap.add_argument("--spec", default="dataset_eval/SPEC.md")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    return embed(Path(args.spec), check=args.check)


if __name__ == "__main__":
    sys.exit(main())
