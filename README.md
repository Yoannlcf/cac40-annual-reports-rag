# CAC 40 Annual Reports RAG

Ask questions in plain language about the annual reports of large French companies, get an answer with the page it comes from, and measure how often the system is right.

**Status:** V1 in progress. Session 6 done: answer evaluation (correctness, citations, refusals, cost).

## The problem

A Universal Registration Document (URD) runs to 400-700 pages, and an analyst usually needs one figure from it. Retrieval-augmented generation (RAG) first retrieves the relevant pages, then lets a language model answer using only those pages and cite them.

Building that is not the hard part. Proving that the answers are reliable is, so the project includes an evaluation set from the start.

## Scope (V1)

| Item | V1 choice |
|---|---|
| Corpus | 2025 URDs, French version: BNP Paribas, AXA, TotalEnergies, LVMH, Safran |
| Questions | In French, factual and descriptive |
| Answer | Short text + citations (company, page), or "I don't know" |
| Evaluation | Question set with the expected answer and page (see [Evaluation set](#evaluation-set)) |

The PDFs are not stored in the repository (size and copyright). The list of documents and where they come from is in [`data/reports.csv`](data/reports.csv).

## Planned architecture

```
PDF reports ──> page text ──> chunks ──> embeddings ──> DuckDB
                                                          │
question ──> hybrid search (keywords + vectors) <─────────┘
                  │
                  └──> top chunks ──> LLM ──> answer + citations

evaluation set ──> run questions ──> metrics (retrieval and answers)
```

## Roadmap

- [x] Scope, repository, PDF ingestion page by page
- [x] Chunking (size, overlap, tables)
  - Done too: a BM25 keyword baseline and retrieval metrics (hit@k, MRR)
- [x] Local embeddings + vector search in DuckDB
- [ ] Evaluation set (29 questions so far, target 30-50) + retrieval metrics (recall@k, MRR)
- [x] Hybrid search: BM25 + embeddings, fused with Reciprocal Rank Fusion (RRF)
- [x] Answer generation with citations
- [x] Answer evaluation
- [ ] Better retrieval for answering (measure the chunks the model receives, more chunks, reranking)
- [ ] Streamlit interface
- [ ] Tests in CI, Docker, online demo

## Evaluation set

29 questions in [`data/eval_questions.csv`](data/eval_questions.csv): 26 with an expected page, and 3 whose answer is not in the reports.

- `source = manual`: 10 questions, written and checked by hand in the PDFs.
- `source = assisted`: 19 questions, drafted with AI assistance from randomly drawn pages and checked automatically against the page text.

Page numbers are PDF page numbers. When several pages are correct, they are separated by `;`.

## Results so far

| Search | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| bm25_pages | 0.42 | 0.73 | 0.81 | 0.88 | 0.57 |
| bm25_chunks | 0.50 | 0.69 | 0.73 | 0.88 | 0.62 |
| semantic_chunks | 0.50 | 0.69 | 0.77 | 0.81 | 0.60 |
| hybrid_pages | 0.38 | 0.77 | 0.88 | 0.92 | 0.59 |
| hybrid_chunks | 0.46 | 0.77 | 0.88 | 0.96 | 0.64 |

Measured on the 26 questions with an expected page, so one question weighs about 4 points. The gold pages were widened to every page found that states the same answer, so these numbers are not comparable with earlier sessions.

Hybrid search puts a right page in the top 5 for 88% of the questions (best single method: 81%). For the very first result, `bm25_chunks` and `semantic_chunks` are slightly ahead. One question, q016, is missed by every method.

## Answer generation

1. `src/retrieve.py` runs the hybrid search on chunks (BM25 + embeddings, fused with RRF) and returns the 6 best ones.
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

Each answer is saved in `data/answers/<model>_<effort>.jsonl`, so running the script again only re-scores and makes no API call. `--fresh` asks everything again.

Results with Claude Opus 5.5, effort `low`, on the 29 questions:

| Measure | Result |
|---|---|
| Answered when the answer is in the reports | 0.81 (21/26) |
| Refused when it is not | 1.00 (3/3) |
| Correct (figures, names, dates) | 0.74 (17/23) |
| Correct (`text` questions, read one by one with AI assistance) | 2/3 |
| Cites an expected page | 0.81 (21/26) |
| Cost of the run | about $0.50 (about 100k input tokens) |

**Where the 6 wrong answers come from**

- 5 are retrieval failures: no right page was among the 6 chunks given to the model (q007, q016, q022, q026, q027).
- 1 is a chunking failure: the right page was found, but the sentence was in another chunk (q023).

None of the 6 invents a figure: the model says that the information is missing.

`evaluate_retrieval` fuses the rankings by page, while the answering pipeline fuses them by chunk. The retrieval hit@5 (0.88) therefore overstates what the model receives: a right page is in its 6 chunks for 21 questions out of 26 (0.81).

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
python -m src.evaluate_answers                # answer quality (calls the API for answers not saved yet)
python -m src.search_keyword "résultat net"   # naive keyword search
python -m src.search_semantic "Qui dirige BNP Paribas ?" bnp_2025   # semantic search
python -m pytest                              # run the tests (no API call)
```

### API key (answer generation only)

Copy `.env.example` to `.env` and paste your key from [platform.claude.com](https://platform.claude.com) after `ANTHROPIC_API_KEY=`. Git ignores `.env`.

A question costs about $0.02 with Claude Opus 5.5 (around 3,700 input tokens and 130 output tokens).

Two environment variables change the model or the effort:

| Variable | Default | Example |
|---|---|---|
| `RAG_LLM_MODEL` | `claude-opus-5-5` | `claude-haiku-5-5` |
| `RAG_LLM_EFFORT` | `low` | `medium` |

## Project structure

```
.
├── data/
│   ├── reports.csv          # list of documents (manifest)
│   ├── eval_questions.csv   # evaluation set: question, expected answer, PDF page
│   ├── answers/             # saved model answers, one file per model and effort
│   └── raw/                 # the PDFs (not in git)
├── src/
│   ├── config.py            # paths and settings
│   ├── ingest_pdfs.py       # PDF -> page text -> DuckDB
│   ├── chunk.py             # pages -> chunks, removes running headers/footers
│   ├── bm25.py              # BM25 ranking, written from scratch
│   ├── embed.py             # chunk -> 384-dim vector, stored in DuckDB FLOAT[384], incremental
│   ├── hybrid.py            # merges both rankings (Reciprocal Rank Fusion)
│   ├── retrieve.py          # hybrid search on chunks, returns the text to send to the model
│   ├── generate.py          # chunks -> Claude -> answer + sources
│   ├── evaluate_retrieval.py # hit@k and MRR on data/eval_questions.csv
│   ├── evaluate_answers.py  # correctness, citations, refusals and cost of the answers
│   ├── search_keyword.py    # naive keyword search (baseline)
│   └── search_semantic.py   # semantic search (closest chunks by meaning)
├── tests/
│   ├── test_ingest.py
│   ├── test_chunk.py
│   ├── test_embed.py        # fake embedding model, offline
│   ├── test_evaluate_answers.py # scoring rules and cache, offline
│   ├── test_generate.py     # fake API client, offline
│   ├── test_hybrid.py
│   └── test_retrieval.py
├── .env.example             # template for the API key
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```
