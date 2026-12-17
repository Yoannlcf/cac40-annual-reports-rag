"""Step 1 of the RAG pipeline: read the annual reports (PDF) page by page.

For every document listed in data/reports.csv we:
  1. check that the PDF is in data/raw/,
  2. compute its SHA-256 (to know later exactly which file was indexed),
  3. extract the text of each page with PyMuPDF,
  4. store everything in DuckDB: one row per document, one row per page.

The page number is kept on purpose: later, every answer will cite
"document X, page N" so that a human can check it.

Run:  python -m src.ingest_pdfs
"""

import csv
import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import duckdb
import pymupdf

from src.config import DB_PATH, LOW_TEXT_THRESHOLD, MANIFEST_PATH, RAW_DIR

REQUIRED_COLUMNS = ["doc_id", "company", "ticker", "sector", "year", "language", "filename"]

# French reports write "1 234,5" or "7 %" with special spaces (no-break,
# narrow no-break, thin, six-per-em...). Rather than listing them one by one,
# we take every Unicode "space separator" (category Zs) except the normal
# space, and turn them into normal spaces so that a search for "1 234" matches.
_SPACES = re.compile(
    "[" + "".join(chr(c) for c in range(0x110000)
                  if c != 0x20 and unicodedata.category(chr(c)) == "Zs") + "]"
)
# Some PDFs also contain invisible characters (zero-width space, byte order
# mark) in the middle of words: "Board\u200bof" would never match "Board of".
# We delete them.
_INVISIBLE = re.compile(r"[\u200b\ufeff]")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict]:
    """Read the list of reports and check it is usable."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"{path} has no rows")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    ids = [r["doc_id"] for r in rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate doc_id in {path}: {duplicates}")

    for r in rows:
        r["year"] = int(r["year"])
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(text: str) -> str:
    text = _SPACES.sub(" ", text)
    text = _INVISIBLE.sub("", text)
    text = _MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] with page numbers starting at 1."""
    with pymupdf.open(pdf_path) as doc:
        return [(i + 1, clean_text(page.get_text("text"))) for i, page in enumerate(doc)]


def create_tables(con: duckdb.DuckDBPyConnection) -> None:
    # We rebuild from scratch on each run: simple, and the result is
    # always exactly what the manifest says.
    con.execute("DROP TABLE IF EXISTS pages")
    con.execute("DROP TABLE IF EXISTS documents")
    con.execute("""
        CREATE TABLE documents (
            doc_id    VARCHAR PRIMARY KEY,
            company   VARCHAR NOT NULL,
            ticker    VARCHAR,
            sector    VARCHAR,
            year      INTEGER NOT NULL,
            language  VARCHAR,
            filename  VARCHAR NOT NULL,
            sha256    VARCHAR NOT NULL,
            n_pages   INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE pages (
            doc_id       VARCHAR NOT NULL REFERENCES documents (doc_id),
            page_number  INTEGER NOT NULL,
            text         VARCHAR NOT NULL,
            n_chars      INTEGER NOT NULL,
            PRIMARY KEY (doc_id, page_number)
        )
    """)


def ingest(manifest: list[dict], raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> dict:
    """Load every available PDF into DuckDB. Returns a small report."""
    available = [r for r in manifest if (raw_dir / r["filename"]).exists()]
    missing = [r["filename"] for r in manifest if r not in available]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        create_tables(con)
        for r in available:
            pdf_path = raw_dir / r["filename"]
            pages = extract_pages(pdf_path)
            con.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [r["doc_id"], r["company"], r["ticker"], r["sector"], r["year"],
                 r["language"], r["filename"], sha256_file(pdf_path), len(pages)],
            )
            con.executemany(
                "INSERT INTO pages VALUES (?, ?, ?, ?)",
                [(r["doc_id"], n, text, len(text)) for n, text in pages],
            )

    return {"loaded": [r["doc_id"] for r in available], "missing": missing}


def print_summary(db_path: Path = DB_PATH) -> None:
    with duckdb.connect(str(db_path), read_only=True) as con:
        rows = con.execute(f"""
            SELECT d.company, d.year, d.n_pages,
                   SUM(p.n_chars)                                   AS chars,
                   COUNT(*) FILTER (p.n_chars < {LOW_TEXT_THRESHOLD}) AS low_text_pages
            FROM documents d JOIN pages p USING (doc_id)
            GROUP BY ALL
            ORDER BY d.company
        """).fetchall()

    print(f"\n{'company':<16}{'year':>6}{'pages':>8}{'characters':>13}{'low-text':>10}")
    for company, year, n_pages, chars, low in rows:
        print(f"{company:<16}{year:>6}{n_pages:>8}{chars:>13,}{low:>10}")


def main() -> int:
    manifest = load_manifest()
    report = ingest(manifest)

    for filename in report["missing"]:
        print(f"MISSING  data/raw/{filename}  (download it, see the README)")
    if not report["loaded"]:
        print("No PDF found in data/raw/: nothing to ingest.")
        return 1

    print(f"Loaded {len(report['loaded'])} document(s) into {DB_PATH}")
    print_summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
