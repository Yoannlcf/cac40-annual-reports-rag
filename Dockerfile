# Image of the web app. The API key and the DuckDB database are NOT copied
# into the image: the key comes from .env at run time, the database is
# mounted read-only (see compose.yaml). The image can be shared safely.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Dependencies first: this layer is rebuilt only when requirements.txt changes.
# CPU-only PyTorch: the default Linux build ships CUDA (several GB) for nothing.
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY src/ src/
COPY streamlit_app.py .
COPY data/reports.csv data/eval_questions.csv data/
COPY data/answers/ data/answers/

# Run as a normal user, not root. /models keeps the downloaded
# embedding and re-ranking models (a volume, so they survive restarts).
RUN useradd --create-home app && mkdir -p /models && chown app /models
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
