FROM python:3.11-slim

WORKDIR /app

# Install dependencies (sentence-transformers + PyTorch CPU index to minimize image size)
RUN pip install --no-cache-dir "numpy<2.0.0" fastapi uvicorn sentence-transformers --extra-index-url https://download.pytorch.org/whl/cpu

# Pre-download/cache the BAAI/bge-m3 model so it is baked into the image.
# This prevents downloading it during runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

COPY main.py .

EXPOSE 8081

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8081"]
