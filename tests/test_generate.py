"""Generation tests use a fake API client: no network, no cost.

They check what OUR code does around the model: the prompt contains the
numbered extracts, cited numbers become (company, page) sources, and a
refusal or an empty answer is handled.
"""

from types import SimpleNamespace

import duckdb

from src.generate import Answer, format_extracts, generate_answer
from src.retrieve import ChunkRetriever
from tests.test_embed import FakeEmbedder

CHUNKS = [
    {"chunk_id": "a", "company": "BNP Paribas", "page_number": 196, "text": "Résultat net part du Groupe 12 225"},
    {"chunk_id": "b", "company": "BNP Paribas", "page_number": 8, "text": "Chiffres clés 2025"},
]


class FakeClient:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.calls = []
        usage = SimpleNamespace(input_tokens=100, output_tokens=20)
        self.messages = SimpleNamespace(parse=self._parse)
        self._response = SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason, usage=usage)

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def test_extracts_are_numbered_with_company_and_page():
    text = format_extracts(CHUNKS)
    assert text.startswith("[1] BNP Paribas, page 196\nRésultat net")
    assert "[2] BNP Paribas, page 8" in text


def test_cited_numbers_become_sources():
    client = FakeClient(Answer(found=True, answer="12 225 M€", cited_extracts=[1, 1, 7]))
    result = generate_answer(client, "Résultat net ?", CHUNKS, model="m", effort="low")
    assert result["found"] is True
    assert result["sources"] == [("BNP Paribas", 196)]          # duplicates and bad numbers dropped
    sent = client.calls[0]
    assert sent["model"] == "m" and sent["output_format"] is Answer
    assert "Question : Résultat net ?" in sent["messages"][0]["content"]


def test_refusal_is_reported_as_not_found():
    result = generate_answer(FakeClient(None, stop_reason="refusal"), "q", CHUNKS)
    assert result["found"] is False and result["sources"] == []


def test_chunk_retriever_fuses_keyword_and_semantic(tmp_path):
    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE documents (doc_id VARCHAR, company VARCHAR)")
        con.execute("INSERT INTO documents VALUES ('d', 'Demo SA')")
        con.execute("CREATE TABLE chunks (chunk_id VARCHAR, doc_id VARCHAR, page_number INTEGER, text VARCHAR)")
        con.executemany("INSERT INTO chunks VALUES (?, 'd', ?, ?)", [
            ("d_1", 1, "Le résultat net progresse fortement"),
            ("d_2", 2, "Jean-Laurent Bonnafé directeur général dirige le groupe"),
            ("d_3", 3, "Neutralité carbone en 2050 pour le climat"),
        ])
        from src.embed import build_embeddings
        embedder = FakeEmbedder()
        build_embeddings(embedder, db_path=db)
    with duckdb.connect(str(db), read_only=True) as con:
        top = ChunkRetriever(con, embedder).search("qui dirige le groupe ?", "d", k=2)
    assert top[0]["page_number"] == 2 and top[0]["company"] == "Demo SA"
