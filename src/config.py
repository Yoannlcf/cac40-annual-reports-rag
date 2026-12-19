"""Central place for paths, so every script reads and writes the same files."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "reports.csv"
DB_PATH = Path(os.environ.get("RAG_DB_PATH", DATA_DIR / "rag.duckdb"))

# A page with fewer characters than this is probably an image, a chart
# or a blank separator page: we keep it but flag it in the summary.
LOW_TEXT_THRESHOLD = 50

EVAL_PATH = DATA_DIR / "eval_questions.csv"

# Chunking: a chunk is at most CHUNK_MAX_CHARS characters (about 250-300
# tokens in French) and repeats up to CHUNK_OVERLAP_CHARS of the previous
# chunk, so that a sentence cut in two is still complete somewhere.
CHUNK_MAX_CHARS = 1200
CHUNK_OVERLAP_CHARS = 200

# Embeddings: a small multilingual model that runs on a laptop CPU.
# E5 models expect "query: " before a question and "passage: " before a text.
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

# Generation: the language model that writes the answer from the retrieved
# chunks. Change it with an environment variable to compare models.
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "claude-opus-5-5")
LLM_EFFORT = os.environ.get("RAG_LLM_EFFORT", "low")  # extracting a fact needs little reasoning
TOP_K_CHUNKS = 6  # how many chunks the model reads for each question

# Re-ranking (session 7): a cross-encoder re-orders the best hybrid results.
# MiniLM put a right page in the 6 chunks as often as the large BGE model
# (24/26 questions vs 21 without re-ranking) and runs about 9x faster.
# RAG_RERANK_MODEL=none turns re-ranking off.
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
