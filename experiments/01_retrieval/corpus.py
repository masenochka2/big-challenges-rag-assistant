"""Compatibility import for the original experiment commands."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
from retrieval.corpus import load_cards
