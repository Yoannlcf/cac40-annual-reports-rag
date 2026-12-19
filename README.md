# CAC 40 Annual Reports RAG

Ask questions in plain language about the annual reports of large French companies, get an answer with the page it comes from, and measure how often the system is right.

**Status:** V1 in progress. Session 2: chunking, BM25 baseline and retrieval metrics.

## The problem

A Universal Registration Document (URD) runs to 400-700 pages, and an analyst usually needs one figure from it. Retrieval-augmented generation (RAG) first retrieves the relevant pages, then lets a language model answer using only those pages and cite them.

Building that is not the hard part. Proving that the answers are reliable is, so the project includes an evaluation set from the start.

## Scope (V1)

| Item | V1 choice |
|---|---|
| Corpus | 2025 URDs, French version: BNP Paribas, AXA, TotalEnergies, LVMH, Safran |
| Questions | In French, factual and descriptive |
| Answer | Short text + citations (company, page), or "I don't know" |
| Evaluation | Hand-written question set with the expected answer and page |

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
- [ ] Local embeddings + vector search in DuckDB
- [ ] Evaluation set (10 questions written, target 30-50) + retrieval metrics (recall@k, MRR)
- [ ] Hybrid search + re-ranking
- [ ] Answer generation with citations
- [ ] Answer evaluation
- [ ] Streamlit interface
- [ ] Tests in CI, Docker, online demo

## Results so far

| Search | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| BM25 on pages | 0.33 | 0.56 | 0.67 | 0.78 | 0.49 |
| BM25 on chunks | 0.33 | 0.44 | 0.44 | 0.67 | 0.42 |

9 questions, so one question moves hit@k by 11 points: the gap is not significant yet. Chunks are kept because the language model and the embedding model can only read short passages; they will be judged with semantic search.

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
python -m src.evaluate_retrieval              # hit@k and MRR on the evaluation set
python -m src.search_keyword "résultat net"   # naive keyword search
python -m pytest                              # run the tests
```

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
│   ├── evaluate_retrieval.py # hit@k and MRR on data/eval_questions.csv
│   └── search_keyword.py    # naive keyword search (baseline)
├── tests/
│   ├── test_ingest.py
│   ├── test_chunk.py
│   └── test_retrieval.py
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```
