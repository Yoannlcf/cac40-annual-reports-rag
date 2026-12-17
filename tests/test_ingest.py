"""Tests run on a tiny PDF built on the fly: no real report needed."""

import csv

import duckdb
import pymupdf
import pytest

from src.ingest_pdfs import clean_text, extract_pages, ingest, load_manifest
from src.search_keyword import search

COLUMNS = ["doc_id", "company", "ticker", "sector", "year", "language", "filename", "source_url"]


def make_pdf(path, pages_text):
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def write_manifest(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def row(doc_id, filename):
    return {"doc_id": doc_id, "company": "Demo SA", "ticker": "DEM", "sector": "Banking",
            "year": "2025", "language": "fr", "filename": filename, "source_url": ""}


def test_clean_text_normalises_french_number_spaces():
    assert clean_text("1\u202f234,5\u00a0M€") == "1 234,5 M€"
    assert clean_text("7\u2006%\u20094\u00a0et\u2007x") == "7 % 4 et x"
    assert clean_text("a\n\n\n\n\nb") == "a\n\nb"
    assert clean_text("\ufeffRésul\u200btat net") == "Résultat net"


def test_extract_pages_keeps_page_numbers(tmp_path):
    pdf = tmp_path / "demo.pdf"
    make_pdf(pdf, ["Rapport annuel", "Résultat net : 1 234 M€"])
    pages = extract_pages(pdf)
    assert [n for n, _ in pages] == [1, 2]
    assert "Résultat net" in pages[1][1]


def test_manifest_rejects_duplicate_ids(tmp_path):
    manifest = tmp_path / "reports.csv"
    write_manifest(manifest, [row("demo_2025", "a.pdf"), row("demo_2025", "b.pdf")])
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(manifest)


def test_ingest_loads_available_pdfs_and_reports_missing(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "demo.pdf", ["Sommaire", "Résultat net : 1 234 M€", ""])
    manifest = tmp_path / "reports.csv"
    write_manifest(manifest, [row("demo_2025", "demo.pdf"), row("ghost_2025", "ghost.pdf")])
    db = tmp_path / "test.duckdb"

    report = ingest(load_manifest(manifest), raw_dir=raw, db_path=db)

    assert report == {"loaded": ["demo_2025"], "missing": ["ghost.pdf"]}
    with duckdb.connect(str(db), read_only=True) as con:
        assert con.execute("SELECT n_pages FROM documents").fetchone() == (3,)
        assert con.execute("SELECT count(*) FROM pages WHERE n_chars = 0").fetchone() == (1,)


def test_ingest_is_idempotent(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "demo.pdf", ["page one", "page two"])
    manifest = tmp_path / "reports.csv"
    write_manifest(manifest, [row("demo_2025", "demo.pdf")])
    db = tmp_path / "test.duckdb"

    ingest(load_manifest(manifest), raw_dir=raw, db_path=db)
    ingest(load_manifest(manifest), raw_dir=raw, db_path=db)

    with duckdb.connect(str(db), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM pages").fetchone() == (2,)


def test_keyword_search_finds_the_right_page(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "demo.pdf", ["Sommaire", "Le résultat net progresse. Résultat net : 1 234 M€"])
    manifest = tmp_path / "reports.csv"
    write_manifest(manifest, [row("demo_2025", "demo.pdf")])
    db = tmp_path / "test.duckdb"
    ingest(load_manifest(manifest), raw_dir=raw, db_path=db)

    results = search("résultat net", db_path=db)

    assert len(results) == 1
    company, page, hits, snippet = results[0]
    assert (company, page, hits) == ("Demo SA", 2, 2)
