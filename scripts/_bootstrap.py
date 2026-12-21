"""Put src/ on sys.path so the scripts run without `pip install -e .`.

A POC should be `git clone && python scripts/x.py`-runnable. Importing this first does that. (In the
Docker image PYTHONPATH already includes src, so this is a no-op there.)
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
