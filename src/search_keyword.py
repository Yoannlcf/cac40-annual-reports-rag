"""A deliberately naive search: which pages contain these exact words?

This is our "before" picture. It shows why a RAG system needs more than
keyword matching (synonyms, numbers written differently, tables...).

Run:  python -m src.search_keyword "résultat net"
"""

import sys

import duckdb

from src.config import DB_PATH


def search(query: str, limit: int = 10, db_path=DB_PATH) -> list[tuple]:
    """Return (company, page_number, hits, snippet), most hits first."""
    q = query.lower()
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute("""
            WITH matches AS (
                SELECT doc_id, page_number, text,
                       (length(lower(text)) - length(replace(lower(text), $q, '')))
                           // length($q) AS hits
                FROM pages
                WHERE contains(lower(text), $q)
            )
            SELECT d.company, m.page_number, m.hits,
                   replace(substr(m.text, greatest(strpos(lower(m.text), $q) - 80, 1), 200),
                           chr(10), ' ') AS snippet
            FROM matches m JOIN documents d USING (doc_id)
            ORDER BY m.hits DESC, d.company, m.page_number
            LIMIT $limit
        """, {"q": q, "limit": limit}).fetchall()


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python -m src.search_keyword "résultat net"')
        return 1
    query = " ".join(sys.argv[1:])
    results = search(query)
    if not results:
        print(f"No page contains '{query}'.")
        return 0
    for company, page, hits, snippet in results:
        print(f"\n[{company}, p. {page}] {hits} hit(s)\n  ...{snippet}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
