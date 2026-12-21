"""Build the Faiss index from the raw dump (or fetch fresh first with --fetch).

    python scripts/build_index.py            # use the saved data/raw/events.json
    python scripts/build_index.py --fetch    # re-fetch from OpenAgenda, then build

Embeds every chunk with the configured provider — this is the step that costs Mistral tokens, so the
default reuses the cached raw dump rather than re-fetching.
"""
import argparse

import _bootstrap  # noqa: F401

from puls_rag.config import get_settings
from puls_rag.pipeline import rebuild_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="re-fetch events before building")
    args = ap.parse_args()

    s = get_settings()
    print(f"Building index with provider={s.embed_provider} (fetch={args.fetch})...")
    report = rebuild_index(s, fetch=args.fetch)
    print(
        f"Done: {report.raw_events} events -> {report.documents} docs -> {report.chunks} chunks "
        f"-> index at {s.index_path}"
    )


if __name__ == "__main__":
    main()
