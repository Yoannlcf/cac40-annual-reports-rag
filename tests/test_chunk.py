import duckdb

from src.chunk import build_chunks, chunk_text, unwrap_lines


def test_unwrap_glues_lines_cut_mid_sentence():
    text = "La part des champagnes\net vins est de 58 %.\nCognac et spiritueux"
    assert unwrap_lines(text) == [
        "La part des champagnes et vins est de 58 %.",
        "Cognac et spiritueux",
    ]


def test_unwrap_keeps_table_label_next_to_its_figures():
    text = "Résultat net part du Groupe (RNPG)\n12 225\n11 688"
    assert unwrap_lines(text) == ["Résultat net part du Groupe (RNPG) 12 225 11 688"]


def test_unwrap_keeps_new_sentences_apart():
    assert unwrap_lines("Fin de phrase.\nNouvelle phrase") == ["Fin de phrase.", "Nouvelle phrase"]


def test_short_page_gives_one_chunk():
    assert chunk_text("Une seule phrase courte.") == ["Une seule phrase courte."]


def test_chunks_respect_max_size_and_overlap():
    lines = [f"Phrase numéro {i} du rapport annuel." for i in range(100)]
    chunks = chunk_text("\n".join(lines), max_chars=300, overlap_chars=80)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # the end of a chunk (up to 80 chars) is repeated at the start of the next one
    last_sentence = chunks[0].split(". ")[-1]
    assert last_sentence in chunks[1][:80]
    # nothing is lost
    assert "Phrase numéro 99 du rapport annuel." in chunks[-1]


def test_a_very_long_sentence_is_split_on_words():
    long_sentence = " ".join(["mot"] * 1000)
    chunks = chunk_text(long_sentence, max_chars=200, overlap_chars=0)
    assert all(len(c) <= 200 for c in chunks)
    assert sum(c.count("mot") for c in chunks) == 1000


def test_build_chunks_keeps_doc_and_page(tmp_path):
    db = tmp_path / "test.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE pages (doc_id VARCHAR, page_number INTEGER, text VARCHAR, n_chars INTEGER)")
        con.execute("CREATE TABLE documents (doc_id VARCHAR, company VARCHAR)")
        page = "\n".join(f"Ligne {i} avec un peu de texte pour remplir." for i in range(60))
        con.execute("INSERT INTO pages VALUES ('demo_2025', 7, ?, ?), ('demo_2025', 8, 'x', 1)",
                    [page, len(page)])

    n = build_chunks(db_path=db, max_chars=500, overlap_chars=100)

    with duckdb.connect(str(db), read_only=True) as con:
        rows = con.execute("SELECT chunk_id, page_number, n_chars FROM chunks ORDER BY chunk_id").fetchall()
    assert n == len(rows) > 1
    assert rows[0][0] == "demo_2025_p0007_c00"
    assert {r[1] for r in rows} == {7}          # page 8 is too short: skipped
    assert all(r[2] <= 500 for r in rows)


def test_running_footer_is_detected_and_removed():
    from src.chunk import find_boilerplate, remove_lines
    pages = [f"TotalEnergies — Document d'enregistrement universel 2025 {n}\nContenu unique {chr(65 + n)}"
             for n in range(10)]
    keys = find_boilerplate(pages)
    assert remove_lines(pages[3], keys) == "Contenu unique D"


def test_table_figures_and_units_are_not_boilerplate():
    from src.chunk import find_boilerplate, remove_lines
    pages = [f"En millions d'euros\n12 225\nTexte propre à la page {chr(65 + n)}\n"
             f"TotalEnergies — Document d'enregistrement universel 2025 {n}"
             for n in range(10)]
    keys = find_boilerplate(pages)
    assert remove_lines(pages[3], keys) == "En millions d'euros\n12 225\nTexte propre à la page D"
