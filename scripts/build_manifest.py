"""Rebuild data/corpus_manifest.json from sources + raw text.

Usage:
    python -m scripts.build_manifest

Fails loudly (exit 1, every problem listed) when a source is missing
a required field, a slug, source URL or document is duplicated
(exactly, after normalisation, or as a near-duplicate), or an
extracted text file is missing or empty. On success it prints the
diff against the previous manifest (added, removed, changed,
renamed, unchanged), so a new corpus_version is never silent. A
benchmark run should name the corpus_version this prints, so results
stay tied to exact content.
"""
import json
import sys

from app.ingest import load_sources
from app.manifest import (
    MANIFEST_FILE,
    ManifestError,
    build_manifest,
    diff_manifests,
    format_manifest_diff,
    load_manifest,
    write_manifest,
)


def main() -> int:
    try:
        manifest = build_manifest(load_sources())
    except ManifestError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    previous = None
    if MANIFEST_FILE.is_file():
        try:
            previous = load_manifest()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            print(f"previous manifest unreadable ({exc}); "
                  "rebuilding without a diff", file=sys.stderr)
    path = write_manifest(manifest)
    print(f"documents: {manifest['document_count']}")
    print(f"total_chars: {manifest['total_chars']}")
    if previous is not None:
        print(format_manifest_diff(diff_manifests(previous, manifest)))
    else:
        print(f"corpus_version: {manifest['corpus_version']} (initial)")
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
