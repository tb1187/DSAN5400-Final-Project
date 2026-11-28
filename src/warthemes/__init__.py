"""warthemes: theme vs. topic discovery in war-related texts across genres and eras."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
RESULTS_DIR = PROJECT_ROOT / "results"

DOCUMENTS_PATH = DATA_DIR / "documents.jsonl"
PASSAGES_PATH = DATA_DIR / "passages.jsonl"
LABELS_DIR = DATA_DIR / "labels"
