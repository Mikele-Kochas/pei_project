from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

app = FastAPI(title="BGE-M3 Embedding Service")

try:
    from sentence_transformers import SentenceTransformer
    # Load model (it should be cached during Docker image build)
    model = SentenceTransformer("BAAI/bge-m3")
except Exception as e:
    print(f"Error loading model BAAI/bge-m3: {e}")
    model = None

class EmbeddingRequest(BaseModel):
    inputs: List[str]

@app.post("/embed")
def get_embeddings(request: EmbeddingRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Embedding model is not loaded.")
    
    if not request.inputs:
        return {"embeddings": []}
    
    try:
        # Generate dense embeddings (normalize_embeddings=True for cosine distance)
        embeddings = model.encode(request.inputs, normalize_embeddings=True)
        # Convert numpy arrays to list of floats
        results = [emb.tolist() for emb in embeddings]
        return {"embeddings": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    if model is None:
        return {"status": "unhealthy", "error": "Model not loaded"}
    return {"status": "ok", "model": "BAAI/bge-m3 (sentence-transformers)"}
