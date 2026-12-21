"""Fetch events from OpenAgenda and save the raw dump. Run this before build_index.py.

    python scripts/fetch_events.py

No key needed — the OpenDataSoft endpoint is public. Scope is controlled by EVENT_REGION /
EVENT_LOOKBACK_DAYS / EVENT_HORIZON_DAYS / MAX_EVENTS in .env.
"""
import _bootstrap  # noqa: F401  (path side-effect, must import first)

from puls_rag.config import get_settings
from puls_rag.ingest import fetch_events, save_raw


def main() -> None:
    s = get_settings()
    print(
        f"Fetching up to {s.max_events} events in {s.event_region} "
        f"(-{s.event_lookback_days} / +{s.event_horizon_days} days)..."
    )
    rows = fetch_events(
        s.event_region, s.departments, s.event_lookback_days, s.event_horizon_days, s.max_events
    )
    out = save_raw(rows, s.raw_path)
    print(f"Saved {len(rows)} events -> {out}")


if __name__ == "__main__":
    main()
