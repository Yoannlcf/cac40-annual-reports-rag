# CAC 40 Annual Reports RAG

[![tests](https://github.com/Yoannlcf/cac40-annual-reports-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Yoannlcf/cac40-annual-reports-rag/actions/workflows/tests.yml)

Ask a question in French about the 2025 annual reports of five CAC 40 companies, get a short answer **with the page it comes from**, or an honest "not in the reports". And measure how often it is right.

**Live demo:** https://cac40-rag-yoann.streamlit.app/ (saved answers and evaluation, no API key needed)

**Documentation (in French, 22 pages):** [docs/documentation_fr.pdf](docs/documentation_fr.pdf), design choices, formulas, results question by question and lessons learned.

## Key results

Measured on an evaluation set of 29 questions (26 answerable, 3 traps whose answer is not in the reports). Each question is searched in the report of its own company, not in the five at once (see [Evaluation set](#evaluation-set)):

| | |
|---|---|
| Correct answers (figures, names, dates) | **20 / 23** |
| Correct answers (open questions, read one by one with AI assistance) | **3 / 3** |
| Refuses when the answer is not in the reports | **3 / 3**, no invented figure |
| Cites a correct page | **24 / 26** |
| Cost per question | **about $0.02** (Claude Opus 5.5) |
| Corpus | 5 reports, 3,209 pages, 14,104 chunks |
| Tests | 52, run on GitHub Actions at every push, with no API key |

The 3 remaining errors all come from retrieval (the answer was not in the 6 extracts given to the model), not from the model: see [Where the errors come from](#where-the-wrong-answers-come-from).

## How it works

```
PDF reports ──> page text ──> chunks ──> embeddings ──> DuckDB
                                                          │
question ──> hybrid search: BM25 + embeddings, fused with RRF
                  │
                  └──> re-ranking (cross-encoder) ──> 6 best chunks ──> Claude ──> answer + (company, page)

evaluation set ──> retrieval metrics (hit@k, MRR) and answer metrics (correct, cited, refused, cost)
```

| Step | Tool | Why |
|---|---|---|
| PDF reading | PyMuPDF | text page by page, so every answer keeps its page number |
| Storage and vector search | DuckDB (`FLOAT[384]`, `array_cosine_similarity`) | one file, SQL, no server |
| Keyword search | BM25 written from scratch | exact figures such as "12 225" |
| Semantic search | `intfloat/multilingual-e5-small`, local | reformulations ("Qui dirige..." vs "Directeur Général") |
| Fusion | Reciprocal Rank Fusion | combines ranks without comparing scores of different scales |
| Re-ranking | multilingual MiniLM cross-encoder, local | reads question and chunk together, +3 correct answers |
| Answer | Claude Opus 5.5, structured output (Pydantic) | `found`, `answer`, cited extracts; pages come from the code, not the model |
| Interface | Streamlit | ask, evaluation, how it works |
| Quality | pytest, GitHub Actions, Docker | fakes for models and API, image built in CI |

## What I learned

- **Measure what the model actually receives.** Page-level retrieval said 88% hit@5, but only 21 of 26 questions had a right page in the 6 chunks sent to the model. A dedicated metric (`evaluate_context`) showed it, and re-ranking raised it to 24/26.
- **Check the evaluation set itself.** A correct answer was first scored wrong because the same figure appears on several pages. Expected pages were widened to every page that states the same answer, each one checked, before measuring answers.
- **Never pay twice for the same answer.** Every model answer is saved per setting (`data/answers/`), so scores can be recomputed for free on any machine, and the online demo shows them without an API key.
- **Keep secrets and data out of artifacts.** The API key lives in an ignored `.env`; the Docker image contains neither key nor database; the online demo runs without both.
- **A cleaning rule can destroy data.** The first header/footer filter deleted table figures that looked like page numbers; the fix is in `src/chunk.py`, with a test in `tests/test_chunk.py`.

## The problem

A Universal Registration Document (URD) runs to several hundred pages (492 to 936 in this corpus), and an analyst usually needs one figure from it. Retrieval-augmented generation (RAG) first retrieves the relevant pages, then lets a language model answer using only those pages and cite them.

Building that is not the hard part. Proving that the answers are reliable is, so the project includes an evaluation set from the start.

## Scope (V1)

| Item | V1 choice |
|---|---|
| Corpus | 2025 URDs, French version: BNP Paribas, AXA, TotalEnergies, LVMH, Safran |
| Questions | In French, factual and descriptive |
| Answer | Short text + citations (company, page), or "I don't know" |
| Evaluation | Question set with the expected answer and page (see [Evaluation set](#evaluation-set)) |

The PDFs are not stored in the repository (size and copyright). The list of documents and where they come from is in [`data/reports.csv`](data/reports.csv).

## Evaluation set

29 questions in [`data/eval_questions.csv`](data/eval_questions.csv): 26 with an expected page, and 3 whose answer is not in the reports.

- `source = manual`: 10 questions, written and checked by hand in the PDFs.
- `source = assisted`: 19 questions, drafted with AI assistance from randomly drawn pages and checked automatically against the page text.

Page numbers are PDF page numbers. When several pages are correct, they are separated by `;`.

**Limit:** every score below is measured inside the report the question is about (its `doc_id`), as in the app when you choose a company. The "all reports" option of the app works, but it has not been measured yet.

## Retrieval results

| Search | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| bm25_pages | 0.42 | 0.73 | 0.81 | 0.88 | 0.57 |
| bm25_chunks | 0.50 | 0.69 | 0.73 | 0.88 | 0.62 |
| semantic_chunks | 0.50 | 0.69 | 0.77 | 0.81 | 0.60 |
| hybrid_pages | 0.38 | 0.77 | 0.88 | 0.92 | 0.59 |
| hybrid_chunks | 0.46 | 0.77 | 0.88 | 0.96 | 0.64 |

Measured on the 26 questions with an expected page, so one question weighs about 4 points. The gold pages were widened to every page found that states the same answer, so these numbers are higher than with the first, narrower gold pages.

Hybrid search puts a right page in the top 5 for 88% of the questions (best single method: 81%). For the very first result, `bm25_chunks` and `semantic_chunks` are slightly ahead. One question, q016, is missed by every method.

## Re-ranking

BM25 and embeddings score the question and each chunk separately. A cross-encoder reads the two together, which is more precise but too slow for the whole corpus. So `src/rerank.py` only re-orders the 30 best hybrid candidates, and the model receives the first 6.

```bash
python -m src.evaluate_context
```

This command measures what the model really receives. Context hit@k means that at least one of the first k **chunks** is on an expected page (the table above ranks pages instead). It makes no API call.

| Search | hit@3 | hit@6 | hit@10 | hit@15 | MRR | s/question |
|---|---|---|---|---|---|---|
| hybrid | 0.77 | 0.81 | 0.92 | 0.96 | 0.72 | 0.1 |
| +rerank_minilm | 0.85 | 0.92 | 0.96 | 0.96 | 0.81 | 2.2 |
| +rerank_bge | 0.88 | 0.92 | 0.96 | 0.96 | 0.81 | 19.7 |

Same 26 questions, timed on a laptop CPU. MiniLM (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) is the default: it has the same hit@6 as the much larger BGE (`BAAI/bge-reranker-v2-m3`) and runs about 9 times faster. `RAG_RERANK_MODEL=none` turns re-ranking off.

**Limit:** a context hit means a right page, not a right chunk. For q007, the model receives a chunk of a right page that does not contain the answer, so hit@6 is slightly optimistic.

## Answer generation

1. `src/retrieve.py` runs the hybrid search on chunks (BM25 + embeddings, fused with RRF), re-ranks the 30 best and returns the first 6.
2. `src/generate.py` sends them, numbered, to Claude Opus 5.5 (`claude-opus-5-5`, effort `low`). The model must answer from these extracts only.
3. The reply is a structured output with three fields: `found`, `answer` and `cited_extracts`. The sources (company, page) come from the cited extracts.

If the answer is not in the extracts, the model returns `found = false` and says so.

```bash
python -m src.generate "Quel est le résultat net part du Groupe de BNP Paribas en 2025 ?" bnp_2025
```

The model answered 12 225 millions d'euros (+4.6% vs 2024), source: BNP Paribas, page 155.

## Answer evaluation

```bash
python -m src.evaluate_answers
```

The script runs the full pipeline on every question of the evaluation set and measures:

- **Refusal**: the model says the answer is missing when it is, and answers when it is not.
- **Correctness**: simple rules check that the expected figure, name or date is in the answer. No rule can judge the `text` questions, so they are read one by one.
- **Citation**: at least one cited page is an expected page.
- **Cost**: tokens in and out, converted to dollars.

Each answer is saved in `data/answers/<model>_<effort>[_<reranker>].jsonl`, one file per setting, so running the script again only re-scores and makes no API call. `--fresh` asks everything again.

Results with Claude Opus 5.5, effort `low`, on the 29 questions:

| Measure | Without re-ranking | With re-ranking (MiniLM) |
|---|---|---|
| Answered when the answer is in the reports | 0.81 (21/26) | 0.88 (23/26) |
| Refused when it is not | 1.00 (3/3) | 1.00 (3/3) |
| Correct (figures, names, dates) | 0.74 (17/23) | 0.87 (20/23) |
| Correct (`text` questions, read one by one with AI assistance) | 2/3 | 3/3 |
| Cites an expected page | 0.81 (21/26) | 0.92 (24/26) |
| Cost of the run | about $0.50 | about $0.50 |

Re-ranking fixes 3 questions (q023, q026, q027) and breaks none. With a single run per setting on 26 questions, this is encouraging but still to be confirmed. Both answer files are in [`data/answers/`](data/answers/).

### Where the wrong answers come from

All 3 are retrieval failures: the answer was not in the 6 chunks given to the model.

- q007: right page, wrong chunk. The useful chunk is 45th in the hybrid ranking, and the re-ranker reads only the first 30.
- q016: the question and the report use different words ("mis de côté pour ses contentieux" vs "provisions pour litiges"), so the chunk is not among the candidates.
- q022: the right chunk is 7th, just after the 6 that are sent.

None of the 3 invents a figure: the model says that the information is missing.

`evaluate_retrieval` fuses the rankings by page, while the answering pipeline fuses them by chunk. The retrieval hit@5 (0.88) therefore says little about what the model receives: without re-ranking, a right page is in its 6 chunks for only 21 questions out of 26 (0.81). `evaluate_context` measures this directly.

## Web app

```bash
streamlit run streamlit_app.py
# Windows, without activating the venv: .venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The app opens on http://localhost:8501, after the setup described in [Getting started](#getting-started). The interface is in French, like the reports, and has three tabs:

- **Ask** ("Poser une question"): choose one report or all of them and type a question. The app shows the answer, its sources (company, page), the cost, the time taken, and the 6 extracts the model read, with the cited ones marked. A question costs about $0.02. To protect the API credit, a session is limited to 20 questions of 300 characters at most.
- **Evaluation** ("Évaluation"): the scores and a table with one row per question, for the setting you choose. It only reads the answers saved in `data/answers/`, so it needs no API key and costs nothing.
- **How it works** ("Comment ça marche"): a short description of the pipeline.

The search models are loaded once, at the first question, and shared by all users (`st.cache_resource`). They also share one DuckDB connection, so a lock lets only one search run at a time. Without an API key, the Ask tab shows a warning and the other two tabs still work.

## Docker

```bash
docker compose up --build      # then open http://localhost:8501
docker compose down            # stop the app
```

Build the database first (see [Getting started](#getting-started)): the container uses `data/rag.duckdb` from your machine.

- **No secret and no data in the image.** The API key is read from `.env` when the container starts (optional: without it, the Evaluation tab still works). The database is mounted read-only.
- **Models are downloaded once**, at the first question, and kept in the `hf-models` volume.
- **CPU-only PyTorch**, because the default Linux build ships CUDA for nothing. The image still takes about 3.2 GB on disk.
- The app runs as a non-root user, and a healthcheck tells Docker whether it responds.

GitHub Actions also builds the image on every push (`docker` job).

## Online demo

Live demo: https://cac40-rag-yoann.streamlit.app/

The app runs on a free plan, so it goes to sleep when nobody visits it. If so, click the button on the page to wake it up and wait a moment.

When the database is absent, the app switches to demo mode by itself. The question tab is replaced by "Exemples de réponses", which shows the answers saved during the evaluation, and the Evaluation tab stays available. The demo needs no API key, costs nothing, and does not publish the text of the reports.

Its entry point is `demo/streamlit_app.py`, with a light `demo/requirements.txt` (no PyTorch, no models).

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Download the reports listed in `data/reports.csv` and put them in `data/raw/` under the given file names. Then:

```bash
python -m src.ingest_pdfs                     # read the PDFs into data/rag.duckdb
python -m src.chunk                           # cut the pages into chunks
python -m src.embed                           # embed the chunks (first run downloads the model and takes ~20 min
                                              # on a laptop CPU, then only changed chunks are recomputed)
python -m src.evaluate_retrieval              # hit@k and MRR on the evaluation set
python -m src.evaluate_context                # context hit@k with and without re-ranking (first run downloads ~3 GB of models)
python -m src.evaluate_answers                # answer quality (calls the API for answers not saved yet)
python -m src.search_keyword "résultat net"   # naive keyword search
python -m src.search_semantic "Qui dirige BNP Paribas ?" bnp_2025   # semantic search
streamlit run streamlit_app.py                # web app (calls the API when you ask a question)
python -m pytest                              # run the tests (no API call)
```

### API key (answer generation only)

Copy `.env.example` to `.env` and paste your key from [platform.claude.com](https://platform.claude.com) after `ANTHROPIC_API_KEY=`. Git ignores `.env`.

A question costs about $0.02 with Claude Opus 5.5 (around 3,700 input tokens and 130 output tokens).

Three environment variables change the model, the effort or the re-ranker:

| Variable | Default | Example |
|---|---|---|
| `RAG_LLM_MODEL` | `claude-opus-5-5` | `claude-haiku-5-5` |
| `RAG_LLM_EFFORT` | `low` | `medium` |
| `RAG_RERANK_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `none` |

## Automated tests

GitHub Actions runs all the tests on every push (Python 3.14, Ubuntu, CPU-only PyTorch). The workflow is in [`.github/workflows/tests.yml`](.github/workflows/tests.yml).

The tests need no PDFs, no database, no real models and no API key: fake objects (`FakeEmbedder`, `FakeReranker`, `FakeClient`) stand in for the models and the API, and Streamlit's `AppTest` checks the web page without a browser.

To run them locally:

```bash
python -m pytest -q
```

## Next steps

- Wider re-ranking pool and 8 chunks instead of 6 (q007, q022), query reformulation (q016).
- Measure the search across the five reports at once, not only inside the right one.
- A larger evaluation set (target 50 questions) and several runs per setting.
- Compare a cheaper model (`RAG_LLM_MODEL=claude-haiku-5-5`) on the same questions.

## Project structure

```
.
├── .github/workflows/tests.yml # runs the tests and builds the Docker image on GitHub at every push
├── data/
│   ├── reports.csv          # list of documents (manifest)
│   ├── eval_questions.csv   # evaluation set: question, expected answer, PDF page
│   ├── answers/             # saved model answers, one file per model, effort and re-ranker
│   └── raw/                 # the PDFs (not in git)
├── demo/
│   ├── streamlit_app.py     # entry point of the online demo, runs the real app
│   └── requirements.txt     # light dependencies, no PyTorch
├── src/
│   ├── config.py            # paths and settings
│   ├── app_helpers.py       # functions behind the web app, testable without a browser
│   ├── ingest_pdfs.py       # PDF -> page text -> DuckDB
│   ├── chunk.py             # pages -> chunks, removes running headers/footers
│   ├── bm25.py              # BM25 ranking, written from scratch
│   ├── embed.py             # chunk -> 384-dim vector, stored in DuckDB FLOAT[384], incremental
│   ├── hybrid.py            # merges both rankings (Reciprocal Rank Fusion)
│   ├── retrieve.py          # hybrid search on chunks + re-ranking, returns the text to send to the model
│   ├── rerank.py            # cross-encoder: reads question and chunk together
│   ├── generate.py          # chunks -> Claude -> answer + sources
│   ├── evaluate_retrieval.py # hit@k and MRR on data/eval_questions.csv
│   ├── evaluate_context.py  # context hit@k: what the model really receives
│   ├── evaluate_answers.py  # correctness, citations, refusals and cost of the answers
│   ├── search_keyword.py    # naive keyword search (baseline)
│   └── search_semantic.py   # semantic search (closest chunks by meaning)
├── tests/
│   ├── test_app.py          # the page renders without API key or model (Streamlit AppTest)
│   ├── test_ingest.py
│   ├── test_chunk.py
│   ├── test_embed.py        # fake embedding model, offline
│   ├── test_evaluate_answers.py # scoring rules and cache, offline
│   ├── test_generate.py     # fake API client, offline
│   ├── test_hybrid.py
│   ├── test_rerank.py       # fake re-ranker, offline
│   └── test_retrieval.py
├── streamlit_app.py         # web app: ask, evaluation, how it works
├── Dockerfile               # image of the web app, without key or database
├── compose.yaml             # port, API key, database and model volume
├── .dockerignore            # keeps secrets and data out of the build
├── .env.example             # template for the API key
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Author

**Yoann Lehong Cheffson** – Engineering student at EFREI Paris, looking for a 24-month data engineering apprenticeship from September 2027.
[Portfolio](https://yoannlcf.github.io) · [GitHub](https://github.com/Yoannlcf)
