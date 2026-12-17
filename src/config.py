"""Central place for paths, so every script reads and writes the same files."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "reports.csv"
DB_PATH = Path(os.environ.get("RAG_DB_PATH", DATA_DIR / "rag.duckdb"))

# A page with fewer characters than this is probably an image, a chart
# or a blank separator page: we keep it but flag it in the summary.
LOW_TEXT_THRESHOLD = 50
