"""Central paths and settings, so every script and notebook uses the same values."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
QA_DIR = DATA / "qa"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

YEARS = [2022, 2023, 2024, 2025]

# Split by report year, never by random row: the test year is unseen during training.
SPLITS = {"train": [2022, 2023], "val": [2024], "test": [2025]}

# Chunking (words, not tokens: ~200 words is about 260 BERT tokens, well under the 512 limit)
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40
MIN_CHUNK_WORDS = 40

SEED = 42


def raw_pdf(year: int) -> Path:
    return RAW / f"PPL_AR_{year}.pdf"
