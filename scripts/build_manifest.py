"""Rebuild data/corpus_manifest.json from sources + raw text.

Usage:
    python -m scripts.build_manifest

Fails loudly (exit 1, every problem listed) when a source is missing
a required field, a slug or document is duplicated, or an extracted
text file is missing or empty. A benchmark run should name the
corpus_version this prints, so results stay tied to exact content.
"""
import sys

from app.ingest import load_sources
from app.manifest import ManifestError, build_manifest, write_manifest


def main() -> int:
    try:
        manifest = build_manifest(load_sources())
    except ManifestError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    path = write_manifest(manifest)
    print(f"documents: {manifest['document_count']}")
    print(f"total_chars: {manifest['total_chars']}")
    print(f"corpus_version: {manifest['corpus_version']}")
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
