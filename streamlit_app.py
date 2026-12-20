"""Web interface: ask a question about the reports, see the answer and its sources.

Run:  streamlit run streamlit_app.py

The "Ask" tab calls the language model (needs ANTHROPIC_API_KEY in .env,
about $0.02 a question). The "Evaluation" tab only reads the saved
answers of data/answers/: it works without a key and costs nothing.

Demo mode: when the DuckDB database is absent (the online demo, which
publishes neither the reports' text nor an API key), the "Ask" tab is
replaced by "Examples": the answers saved during the evaluation.
"""

import os
import threading
import time

import streamlit as st
from dotenv import load_dotenv

from src.app_helpers import answer_cost, list_runs, load_companies, load_run
from src import config
from src.config import LLM_EFFORT, LLM_MODEL, RERANK_MODEL, TOP_K_CHUNKS

MAX_QUESTIONS_PER_SESSION = 20  # protects the API credit if the app is shared
MAX_QUESTION_CHARS = 300

load_dotenv()
st.set_page_config(page_title="CAC 40 annual reports RAG", page_icon="📑", layout="wide")


@st.cache_resource(show_spinner="Chargement des modèles de recherche (une seule fois)...")
def get_pipeline():
    """Heavy objects, loaded once for all users: DuckDB, embeddings, re-ranker, API client."""
    import anthropic
    import duckdb

    from src.embed import Embedder
    from src.rerank import load_reranker
    from src.retrieve import ChunkRetriever

    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    retriever = ChunkRetriever(con, Embedder(), reranker=load_reranker())
    # one DuckDB connection is shared: a lock makes users search one at a time
    return retriever, anthropic.Anthropic(), threading.Lock()


def ask_tab(companies: dict[str, str]) -> None:
    from src.generate import generate_answer

    st.write("Posez une question en français sur les documents d'enregistrement universel 2025. "
             "La réponse cite les pages d'où elle vient, ou dit que l'information n'y est pas.")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.warning("Pas de clé API (ANTHROPIC_API_KEY dans .env) : cet onglet ne peut pas répondre. "
                   "L'onglet « Évaluation » fonctionne sans clé.")

    options = {"": "Tous les rapports"} | companies
    doc_id = st.selectbox("Rapport", list(options), format_func=options.get, index=1)
    question = st.text_input("Question", max_chars=MAX_QUESTION_CHARS,
                             placeholder="Quel est le résultat net part du Groupe en 2025 ?")
    asked = st.session_state.setdefault("asked", 0)
    if not st.button("Répondre", type="primary", disabled=not question.strip()):
        st.caption(f"Exemples : « Qui est le directeur général ? », « Quelle est l'ambition climatique "
                   f"de long terme ? ». Chaque question coûte environ 0,02 $.")
        return
    if asked >= MAX_QUESTIONS_PER_SESSION:
        st.error(f"Limite de {MAX_QUESTIONS_PER_SESSION} questions par session atteinte.")
        return

    retriever, client, lock = get_pipeline()
    start = time.perf_counter()
    with st.spinner("Recherche des extraits puis rédaction de la réponse..."):
        with lock:
            chunks = retriever.search(question, doc_id or None, k=TOP_K_CHUNKS)
        result = generate_answer(client, question, chunks)
    st.session_state["asked"] = asked + 1
    seconds = time.perf_counter() - start

    if result["found"]:
        st.success(result["answer"])
        st.markdown("**Sources :** " + " · ".join(f"{c}, p. {p}" for c, p in result["sources"]))
    else:
        st.warning(result["answer"])
    u = result["usage"]
    st.caption(f"{LLM_MODEL} (effort {LLM_EFFORT}) · {u.input_tokens} tokens lus, "
               f"{u.output_tokens} écrits · environ {answer_cost(u.input_tokens, u.output_tokens, LLM_MODEL):.3f} $ "
               f"· {seconds:.1f} s")

    cited = set(result["sources"])
    with st.expander(f"Les {len(chunks)} extraits lus par le modèle"):
        for i, c in enumerate(chunks, start=1):
            tag = " · cité" if (c["company"], c["page_number"]) in cited else ""
            st.markdown(f"**[{i}] {c['company']}, page {c['page_number']}{tag}**")
            st.text(c["text"])


def examples_tab(companies: dict[str, str]) -> None:
    st.info("Démo en ligne : voici les réponses enregistrées lors de l'évaluation. Pour poser vos "
            "propres questions, lancez le projet en local ou avec Docker (voir le README).")
    runs = list_runs()
    if not runs:
        st.warning("Aucune réponse enregistrée.")
        return
    _, rows = load_run(runs[-1])  # the latest setting (with re-ranking)
    labels = {r["id"]: f"{companies.get(r['rapport'], r['rapport'])} : {r['question']}" for r in rows}
    chosen = st.selectbox("Question", list(labels), format_func=labels.get)
    row = next(r for r in rows if r["id"] == chosen)
    if row["type"] == "none" or row["pages citées"] == "":
        st.warning(row["réponse"])
    else:
        st.success(row["réponse"])
        st.markdown(f"**Pages citées :** {row['pages citées']}")
    st.caption(f"Réponse attendue : {row['attendu']} · juste : {row['juste']} · "
               f"bonne page : {row['bonne page']} · refus correct : {row['refus ok']}")


def evaluation_tab() -> None:
    st.write("Résultats enregistrés de l'évaluation sur le jeu de questions "
             "(aucun appel au modèle : cet onglet est gratuit).")
    runs = list_runs()
    if not runs:
        st.info("Aucune évaluation enregistrée : lancez python -m src.evaluate_answers.")
        return
    run = st.selectbox("Réglage", runs, index=len(runs) - 1)
    summary, rows = load_run(run)
    labels = {
        "answered when present": "Répond quand l'info existe",
        "refused when absent": "Refuse quand elle manque",
        "correct (rule-based)": "Réponse juste",
        "cites an expected page": "Cite une bonne page",
    }
    for col, (key, (value, n)) in zip(st.columns(len(summary)), summary.items()):
        col.metric(labels.get(key, key), "–" if value is None else f"{value:.0%}", help=f"{n} questions")
    st.dataframe(rows, hide_index=True, width="stretch")


def about_tab() -> None:
    st.markdown(f"""
**Comment une réponse est produite**

1. **Recherche hybride** dans le rapport choisi : mots-clés (BM25) et sens (embeddings
   multilingues), fusionnés par Reciprocal Rank Fusion.
2. **Reranking** : un cross-encoder relit les 30 meilleurs extraits avec la question
   (`{RERANK_MODEL}`).
3. **Génération** : les {TOP_K_CHUNKS} meilleurs extraits sont envoyés à `{LLM_MODEL}`, qui doit
   répondre uniquement à partir d'eux, citer ses sources, ou dire que l'information manque.

Code et méthode : [github.com/Yoannlcf/cac40-annual-reports-rag](https://github.com/Yoannlcf/cac40-annual-reports-rag)
""")


st.title("Rapports annuels du CAC 40 : questions-réponses")
companies = load_companies()
live = config.DB_PATH.is_file()  # no database file = online demo (a folder created by a Docker mount does not count)
first = "Poser une question" if live else "Exemples de réponses"
tab_ask, tab_eval, tab_about = st.tabs([first, "Évaluation", "Comment ça marche"])
with tab_ask:
    if live:
        ask_tab(companies)
    else:
        examples_tab(companies)
with tab_eval:
    evaluation_tab()
with tab_about:
    about_tab()
