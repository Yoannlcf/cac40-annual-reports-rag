"""Step 4 of the RAG pipeline: write the answer with a language model.

The model only sees the few chunks found by the hybrid search, numbered
[1] [2] ... It must answer from them alone, cite the numbers it used, and
say it does not know when the extracts do not contain the answer.
We ask for a structured output (a Pydantic model), so the code gets the
answer, the cited extracts and a "found" flag without parsing free text.

Run:  python -m src.generate "Quel est le résultat net de BNP Paribas en 2025 ?" bnp_2025
      (needs ANTHROPIC_API_KEY in a .env file, or `ant auth login`: see the README)
"""

import sys

import duckdb
from pydantic import BaseModel, Field

from src.config import DB_PATH, LLM_EFFORT, LLM_MODEL, TOP_K_CHUNKS

SYSTEM_PROMPT = """Tu es un analyste financier. Tu réponds à des questions sur les documents \
d'enregistrement universel 2025 de grandes entreprises françaises.

Règles :
- Réponds uniquement à partir des extraits fournis, jamais de mémoire.
- Donne les chiffres exactement comme dans l'extrait, avec leur unité et leur période.
- Si plusieurs chiffres proches existent (publié, ajusté, proforma, organique...), \
dis lequel tu donnes.
- Cite les numéros des extraits que tu as utilisés.
- Si les extraits ne contiennent pas la réponse, mets found à false et dis simplement \
que l'information n'est pas dans les extraits. N'invente rien.
- Réponds en français, en une à trois phrases."""


class Answer(BaseModel):
    found: bool = Field(description="true si les extraits contiennent la réponse")
    answer: str = Field(description="la réponse en une à trois phrases")
    cited_extracts: list[int] = Field(description="numéros des extraits utilisés, ex. [1, 3]")


def format_extracts(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {c['company']}, page {c['page_number']}\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def generate_answer(client, question: str, chunks: list[dict],
                    model: str = LLM_MODEL, effort: str = LLM_EFFORT) -> dict:
    """Call the model and return the answer with its sources (company, page)."""
    response = client.messages.parse(
        model=model,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        output_config={"effort": effort},
        output_format=Answer,
        messages=[{
            "role": "user",
            "content": f"Extraits :\n\n{format_extracts(chunks)}\n\nQuestion : {question}",
        }],
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return {"found": False, "answer": f"(pas de réponse du modèle : {response.stop_reason})",
                "sources": [], "usage": response.usage}

    out: Answer = response.parsed_output
    cited = [chunks[i - 1] for i in out.cited_extracts if 1 <= i <= len(chunks)]
    sources = list(dict.fromkeys((c["company"], c["page_number"]) for c in cited))
    return {"found": out.found, "answer": out.answer, "sources": sources, "usage": response.usage}


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python -m src.generate "question" [doc_id]')
        return 1
    question = sys.argv[1]
    doc_id = sys.argv[2] if len(sys.argv) > 2 else None

    import anthropic
    from dotenv import load_dotenv

    # The API key lives in a .env file at the project root (ignored by git),
    # not in a global variable: other tools on the PC must not pick it up.
    load_dotenv()

    from src.embed import Embedder
    from src.rerank import load_reranker
    from src.retrieve import ChunkRetriever

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        retriever = ChunkRetriever(con, Embedder(), reranker=load_reranker())
        chunks = retriever.search(question, doc_id, k=TOP_K_CHUNKS)
    result = generate_answer(anthropic.Anthropic(), question, chunks)

    print(f"\nFound: {result['found']}")
    print(f"{result['answer']}\n")
    for company, page in result["sources"]:
        print(f"  source : {company}, page {page}")
    u = result["usage"]
    print(f"\n({LLM_MODEL}, {u.input_tokens} tokens in, {u.output_tokens} tokens out)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
