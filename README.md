# CAC 40 Annual Reports RAG

Ask questions in plain language about the annual reports of large French companies, get an answer with the page it comes from, and measure how often the system is right.

**Status:** V1 in progress. Session 1: project scope, PDF ingestion and a first evaluation set (10 questions).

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
- [ ] Chunking
- [ ] Local embeddings + vector search in DuckDB
- [ ] Evaluation set (10 questions written, target 30-50) + retrieval metrics (recall@k, MRR)
- [ ] Hybrid search + re-ranking
- [ ] Answer generation with citations
- [ ] Answer evaluation
- [ ] Streamlit interface
- [ ] Tests in CI, Docker, online demo

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Download the reports listed in `data/reports.csv` and put them in `data/raw/` under the given file names. Then:

```bash
python -m src.ingest_pdfs                     # read the PDFs into data/rag.duckdb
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
│   └── search_keyword.py    # naive keyword search (baseline)
├── tests/
│   └── test_ingest.py
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```
