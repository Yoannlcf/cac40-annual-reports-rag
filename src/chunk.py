"""Step 2 of the RAG pipeline: cut every page into chunks.

Why not search whole pages? A page of an annual report holds several
topics (a table, two paragraphs, a footnote). Later, the language model
will only read the few best chunks: they must be short and on one topic.

Rules we follow:
  * a chunk never crosses a page: every chunk keeps ONE page number,
    so citations stay exact;
  * lines that the PDF broke in the middle of a sentence are glued back
    ("champagnes\\net vins" -> "champagnes et vins");
  * running headers and footers ("TotalEnergies — Document d'enregistrement
    universel 2025 213") are removed: a line repeated on many pages of the
    same report is layout, not content;
  * chunks are filled line by line up to CHUNK_MAX_CHARS, and the next
    chunk starts with the last ~CHUNK_OVERLAP_CHARS of the previous one.

Run:  python -m src.chunk
"""

import re
import sys

import duckdb

from src.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS, DB_PATH, LOW_TEXT_THRESHOLD

_DIGITS = re.compile(r"\d+")
# A line found on at least this share of the pages of a report is
# considered a running header or footer.
BOILERPLATE_MIN_SHARE = 0.2
# Table units ("En millions d'euros") repeat on many pages but are content.
_UNIT_LINE = re.compile(r"^en (milliers|millions|milliards) d")
_SENTENCE_END = re.compile(r"[.!?:;]$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _line_key(line: str) -> str:
    """Same key for "Rapport 2025 212" and "Rapport 2025 213" (page numbers)."""
    return _DIGITS.sub("#", line.strip().lower())


def find_boilerplate(pages: list[str], min_share: float = BOILERPLATE_MIN_SHARE) -> set[str]:
    """Line keys that appear on at least min_share of the pages of one report."""
    if len(pages) < 5:
        return set()  # too few pages to tell layout from content
    counts: dict[str, int] = {}
    for text in pages:
        for key in {_line_key(l) for l in text.split("\n") if l.strip()}:
            counts[key] = counts.get(key, 0) + 1
    return {k for k, n in counts.items()
            if n >= min_share * len(pages)
            and sum(c.isalpha() for c in k) >= 10   # never a lone number or word
            and not _UNIT_LINE.match(k)}


def remove_lines(text: str, keys: set[str]) -> str:
    return "\n".join(l for l in text.split("\n") if _line_key(l) not in keys)


def unwrap_lines(text: str) -> list[str]:
    """Glue back lines that the PDF layout cut in the middle of a sentence.

    A line is glued to the previous one when the previous line does not
    end a sentence AND the new line starts with a lowercase letter, a digit
    or an opening bracket. Table rows ("Résultat net (RNPG)" / "12 225")
    are glued too, which keeps a label next to its figures.
    """
    units: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        continues = units and not _SENTENCE_END.search(units[-1]) and (
            line[0].islower() or line[0].isdigit() or line[0] in "(%€$-–"
        )
        if continues:
            units[-1] = f"{units[-1]} {line}"
        else:
            units.append(line)
    return units


def _split_long(unit: str, max_chars: int) -> list[str]:
    """Cut a unit longer than max_chars: first on sentences, then on words."""
    if len(unit) <= max_chars:
        return [unit]
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(unit):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)
    return pieces


def chunk_text(text: str, max_chars: int = CHUNK_MAX_CHARS,
               overlap_chars: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Pack the lines of one page into chunks of at most max_chars."""
    units = [p for u in unwrap_lines(text) for p in _split_long(u, max_chars)]
    chunks: list[str] = []
    current: list[str] = []
    new_since_last = False  # does `current` hold anything not yet saved?

    for unit in units:
        if current and len(" ".join(current + [unit])) > max_chars:
            chunks.append(" ".join(current))
            # Overlap: keep the last units of the chunk we just closed,
            # as long as they fit in overlap_chars.
            tail: list[str] = []
            for u in reversed(current):
                if len(" ".join([u] + tail)) > overlap_chars:
                    break
                tail.insert(0, u)
            current = tail
            new_since_last = False
            # If the overlap + the new unit is still too long, drop the overlap.
            if len(" ".join(current + [unit])) > max_chars:
                current = []
        current.append(unit)
        new_since_last = True

    if current and new_since_last:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(db_path=DB_PATH, max_chars: int = CHUNK_MAX_CHARS,
                 overlap_chars: int = CHUNK_OVERLAP_CHARS) -> int:
    """Read table `pages`, write table `chunks`. Returns the number of chunks."""
    with duckdb.connect(str(db_path)) as con:
        pages = con.execute(
            "SELECT doc_id, page_number, text FROM pages "
            "WHERE n_chars >= ? ORDER BY doc_id, page_number",
            [LOW_TEXT_THRESHOLD],
        ).fetchall()

        by_doc: dict[str, list[tuple[int, str]]] = {}
        for doc_id, page_number, text in pages:
            by_doc.setdefault(doc_id, []).append((page_number, text))

        rows = []
        for doc_id, doc_pages in by_doc.items():
            boilerplate = find_boilerplate([t for _, t in doc_pages])
            for page_number, text in doc_pages:
                text = remove_lines(text, boilerplate)
                for i, chunk in enumerate(chunk_text(text, max_chars, overlap_chars)):
                    chunk_id = f"{doc_id}_p{page_number:04d}_c{i:02d}"
                    rows.append((chunk_id, doc_id, page_number, i, chunk,
                                 len(chunk), len(chunk.split())))

        con.execute("DROP TABLE IF EXISTS chunks")
        con.execute("""
            CREATE TABLE chunks (
                chunk_id     VARCHAR PRIMARY KEY,
                doc_id       VARCHAR NOT NULL,
                page_number  INTEGER NOT NULL,
                chunk_index  INTEGER NOT NULL,
                text         VARCHAR NOT NULL,
                n_chars      INTEGER NOT NULL,
                n_words      INTEGER NOT NULL
            )
        """)
        con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def print_summary(db_path=DB_PATH) -> None:
    with duckdb.connect(str(db_path), read_only=True) as con:
        rows = con.execute("""
            SELECT d.company, count(*) AS chunks,
                   round(avg(c.n_chars))            AS avg_chars,
                   quantile_cont(c.n_chars, 0.5)    AS median_chars,
                   max(c.n_chars)                   AS max_chars,
                   round(count(*) / count(DISTINCT c.page_number), 1) AS per_page
            FROM chunks c JOIN documents d USING (doc_id)
            GROUP BY ALL ORDER BY d.company
        """).fetchall()
    print(f"\n{'company':<16}{'chunks':>8}{'avg chars':>11}{'median':>8}{'max':>7}{'per page':>10}")
    for company, n, avg, med, mx, per_page in rows:
        print(f"{company:<16}{n:>8}{avg:>11.0f}{med:>8.0f}{mx:>7}{per_page:>10}")


def main() -> int:
    n = build_chunks()
    print(f"Built {n} chunks (max {CHUNK_MAX_CHARS} chars, overlap {CHUNK_OVERLAP_CHARS}).")
    print_summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
