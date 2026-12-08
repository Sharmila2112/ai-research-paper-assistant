FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    CHROMA_PERSIST_DIR=/data/chroma_db

WORKDIR /app

# CPU-only PyTorch first: avoids pulling several GB of CUDA libraries.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so containers start without a download.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY . .

RUN useradd --create-home appuser && mkdir -p /data && chown -R appuser /data /opt/hf-cache
USER appuser

EXPOSE 8501 8000

# Default: the Streamlit UI. docker-compose.yml also runs the REST API.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
