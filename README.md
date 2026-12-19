# CAC 40 Annual Reports RAG

Ask questions in plain language about the annual reports of large French companies, get an answer with the page it comes from, and measure how often the system is right.

**Status:** V1 in progress. Session 5 done: answer generation, with the pages each answer comes from.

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
- [ ] Re-ranking
- [x] Answer generation with citations
- [ ] Answer evaluation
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
| bm25_pages | 0.38 | 0.65 | 0.77 | 0.85 | 0.53 |
| bm25_chunks | 0.46 | 0.62 | 0.65 | 0.81 | 0.57 |
| semantic_chunks | 0.42 | 0.65 | 0.69 | 0.73 | 0.53 |
| hybrid_pages | 0.38 | 0.73 | 0.85 | 0.85 | 0.57 |
| hybrid_chunks | 0.38 | 0.73 | 0.85 | 0.88 | 0.58 |

Measured on the 26 questions with an expected page, so one question weighs about 4 points. Hybrid search puts the right page in the top 5 for 85% of the questions (best single method: 77%), which matters because the language model will read about 5 passages. For the very first result, `bm25_chunks` is still ahead.

Some exact figures are still hard to find: q007 and q016 are missed by every method, and q001 is only found by `bm25_pages`, in 7th place.

## Answer generation

1. `src/retrieve.py` runs the hybrid search on chunks (BM25 + embeddings, fused with RRF) and returns the 6 best ones.
2. `src/generate.py` sends them, numbered, to Claude Opus 5.5 (`claude-opus-5-5`, effort `low`). The model must answer from these extracts only.
3. The reply is a structured output with three fields: `found`, `answer` and `cited_extracts`. The sources (company, page) come from the cited extracts.

If the answer is not in the extracts, the model returns `found = false` and says so.

```bash
python -m src.generate "Quel est le résultat net part du Groupe de BNP Paribas en 2025 ?" bnp_2025
```

The model answered 12 225 millions d'euros (+4.6% vs 2024), source: BNP Paribas, page 155. The quality of the answers has not been measured on the evaluation set yet.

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
│   ├── search_keyword.py    # naive keyword search (baseline)
│   └── search_semantic.py   # semantic search (closest chunks by meaning)
├── tests/
│   ├── test_ingest.py
│   ├── test_chunk.py
│   ├── test_embed.py        # fake embedding model, offline
│   ├── test_generate.py     # fake API client, offline
│   ├── test_hybrid.py
│   └── test_retrieval.py
├── .env.example             # template for the API key
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```
