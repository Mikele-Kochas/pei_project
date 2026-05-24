import os
import json
import uuid
import hashlib
import time
import urllib.request
import urllib.error
import secrets
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

# App initialization
app = FastAPI(
    title="PEI RAG AI Assistant API",
    description="Komponent KA-07 - Demo Asystenta AI dla sektora ochrony zdrowia",
    version="1.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper function to load environment variables from .env manually
def load_env():
    env_vars = {}
    env_path = ".env"
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        env_vars[parts[0].strip()] = parts[1].strip()
    return env_vars

ENV = load_env()

# Configuration
RUNPOD_API_KEY = ENV.get("RUNPOD_API_KEY")
# Default to public runpod API endpoint if not custom defined
LLM_BASE_URL = ENV.get("LLM_BASE_URL", "https://api.runpod.ai/v2/nw4vw8pt5700cs")
EMBEDDING_URL = ENV.get("EMBEDDING_URL", "http://localhost:8081")
QDRANT_URL = ENV.get("QDRANT_URL", "http://localhost:6333")
AUDIT_LOG_PATH = ENV.get("AUDIT_LOG_PATH", "./data/audit/interactions.jsonl")

# Ensure audit log directory exists
os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)

# Basic Auth setup
security = HTTPBasic()

AUTH_USER = ENV.get("APP_USERNAME", "admin")
AUTH_PASS = ENV.get("APP_PASSWORD", "pei2026")

def authenticate_user(credentials: HTTPBasicCredentials = Depends(security)):
    current_username_bytes = credentials.username.encode("utf8")
    correct_username_bytes = AUTH_USER.encode("utf8")
    is_correct_username = secrets.compare_digest(
        current_username_bytes, correct_username_bytes
    )
    current_password_bytes = credentials.password.encode("utf8")
    correct_password_bytes = AUTH_PASS.encode("utf8")
    is_correct_password = secrets.compare_digest(
        current_password_bytes, correct_password_bytes
    )
    if not (is_correct_username and is_correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Błędny login lub hasło",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username

# Pydantic schemas
class ChatFilter(BaseModel):
    category: Optional[str] = None
    doc_type: Optional[str] = None
    publisher: Optional[str] = None
    tags: Optional[List[str]] = None

class ChatRequest(BaseModel):
    query: str = Field(..., description="Pytanie użytkownika po polsku")
    session_id: str = Field(..., description="ID sesji rozmowy")
    user_id: str = Field(..., description="ID użytkownika")
    filters: Optional[ChatFilter] = None
    top_k: Optional[int] = Field(5, ge=1, le=10, description="Liczba zwracanych fragmentów")
    language: Optional[str] = "pl"

class SourceResponse(BaseModel):
    ref: int
    doc_id: str
    doc_title: str
    category: str
    section: str
    page: int
    score: float
    snippet: str
    url: str

class MetricsResponse(BaseModel):
    latency_ms: int
    tokens_prompt: Optional[int] = 0
    tokens_completion: Optional[int] = 0
    retrieval_time_ms: int
    llm_time_ms: int

class ChatResponse(BaseModel):
    interaction_uid: str
    answer: str
    sources: List[SourceResponse]
    model: str
    metrics: MetricsResponse
    transparency_notice: str

class DocumentIngest(BaseModel):
    doc_id: str
    doc_title: str
    doc_type: str
    category: str
    publisher: str
    publication_date: str
    section: str
    page: int
    text: str
    tags: List[str] = []
    source_url: str

# Helper functions
def http_request(url: str, method: str = "GET", data: Any = None, headers: Dict[str, str] = None) -> Any:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
        
    req_data = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=req_data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_msg = e.read().decode("utf-8")
        print(f"HTTPError on {method} {url}: {e.code} - {error_msg}")
        raise HTTPException(status_code=e.code, detail=f"Błąd zewnętrznej usługi: {error_msg}")
    except Exception as e:
        print(f"Exception on {method} {url}: {e}")
        raise HTTPException(status_code=500, detail=f"Błąd połączenia z usługą zewnętrzną: {str(e)}")

def get_query_embedding(query_text: str) -> List[float]:
    try:
        res = http_request(f"{EMBEDDING_URL}/embed", "POST", {"inputs": [query_text]})
        return res["embeddings"][0]
    except Exception as e:
        print(f"Embedding service failed: {e}")
        raise HTTPException(status_code=500, detail="Nie udało się wygenerować wektora zapytania. Sprawdź status usługi embeddingu.")

def search_qdrant(vector: List[float], filters: Optional[ChatFilter], top_k: int) -> List[Dict[str, Any]]:
    url = f"{QDRANT_URL}/collections/pei_knowledge_base/points/search"
    
    payload: Dict[str, Any] = {
        "vector": vector,
        "limit": top_k,
        "with_payload": True,
        "score_threshold": 0.5
    }
    
    # Map filters to Qdrant filter structure if present
    if filters:
        must_filters = []
        if filters.category:
            must_filters.append({"key": "category", "match": {"value": filters.category}})
        if filters.doc_type:
            must_filters.append({"key": "doc_type", "match": {"value": filters.doc_type}})
        if filters.publisher:
            must_filters.append({"key": "publisher", "match": {"value": filters.publisher}})
        if filters.tags:
            for tag in filters.tags:
                must_filters.append({"key": "tags", "match": {"value": tag}})
                
        if must_filters:
            payload["filter"] = {"must": must_filters}
            
    try:
        res = http_request(url, "POST", payload)
        return res.get("result", [])
    except Exception as e:
        print(f"Qdrant search failed: {e}")
        raise HTTPException(status_code=500, detail="Nie udało się przeszukać bazy Qdrant. Sprawdź status bazy danych.")

def call_runpod_llm(prompt: str) -> Dict[str, Any]:
    if not RUNPOD_API_KEY:
        raise HTTPException(status_code=500, detail="Brak klucza RUNPOD_API_KEY w konfiguracji serwera.")
        
    run_url = f"{LLM_BASE_URL}/run"
    status_url_template = f"{LLM_BASE_URL}/status/{{job_id}}"
    
    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}"
    }
    
    payload = {
        "input": {
            "prompt": prompt,
            "sampling_params": {
                "max_tokens": 500,
                "temperature": 0.2,
                "top_p": 0.9,
                "stop": ["<|im_end|>", "<|im_start|>"]
            }
        }
    }
    
    # Inicjalizacja zadania
    job_res = http_request(run_url, "POST", payload, headers)
    job_id = job_res.get("id")
    status = job_res.get("status")
    
    if not job_id:
        raise HTTPException(status_code=500, detail=f"Nie udało się zainicjować zadania w RunPod. Odpowiedź: {job_res}")
        
    # Odpytywanie o status zadania (polling)
    retries = 40
    for _ in range(retries):
        status_url = status_url_template.format(job_id=job_id)
        status_res = http_request(status_url, "GET", None, headers)
        current_status = status_res.get("status")
        
        if current_status == "COMPLETED":
            return status_res.get("output", {})
        elif current_status in ["FAILED", "CANCELLED"]:
            raise HTTPException(status_code=500, detail=f"Zadanie generowania tekstu nie powiodło się: {status_res}")
            
        time.sleep(1.5)
        
    raise HTTPException(status_code=508, detail="Przekroczono limit czasu oczekiwania na odpowiedź z modelu LLM.")

def calculate_hash_chain(query: str, response: str, sources: List[Dict[str, Any]], created_at: str) -> tuple[str, str]:
    # Read last line to get previous hash
    previous_hash = "0" * 64
    if os.path.exists(AUDIT_LOG_PATH):
        try:
            with open(AUDIT_LOG_PATH, "rb") as f:
                # Seek near the end to find the last line
                f.seek(0, os.SEEK_END)
                size = f.tell()
                if size > 0:
                    # Read backwards a bit to catch the last complete line
                    offset = min(4096, size)
                    f.seek(size - offset)
                    lines = f.read(offset).decode("utf-8").strip().split("\n")
                    if lines:
                        last_line = lines[-1].strip()
                        if last_line:
                            last_entry = json.loads(last_line)
                            previous_hash = last_entry.get("audit_hash", "0" * 64)
        except Exception as e:
            print(f"Error reading last audit entry for hash chain: {e}")
            
    # Serialize sources for deterministic hashing
    sources_str = json.dumps(sources, sort_keys=True, ensure_ascii=False)
    
    # Calculate audit hash
    data_to_hash = f"{query}||{response}||{sources_str}||{created_at}"
    audit_hash = hashlib.sha256(data_to_hash.encode("utf-8")).hexdigest()
    
    # Calculate chain hash (incorporating previous hash)
    chain_data = f"{previous_hash}||{audit_hash}"
    current_chain_hash = hashlib.sha256(chain_data.encode("utf-8")).hexdigest()
    
    return audit_hash, current_chain_hash

def write_audit_log(
    interaction_uid: str,
    user_id: str,
    session_id: str,
    query: str,
    response: str,
    sources: List[Dict[str, Any]],
    model_name: str,
    tokens_prompt: int,
    tokens_completion: int,
    latency_ms: int
):
    created_at = datetime.now(timezone.utc).isoformat()
    audit_hash, chain_hash = calculate_hash_chain(query, response, sources, created_at)
    
    entry = {
        "interaction_uid": interaction_uid,
        "user_id": user_id,
        "session_id": session_id,
        "query": query,
        "response": response,
        "sources": sources,
        "model_name": model_name,
        "tokens_prompt": tokens_prompt,
        "tokens_completion": tokens_completion,
        "latency_ms": latency_ms,
        "created_at": created_at,
        "audit_hash": audit_hash,
        "chain_hash": chain_hash
    }
    
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

# Endpoints
@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, username: str = Depends(authenticate_user)):
    start_time = time.time()
    interaction_uid = str(uuid.uuid4())
    
    # 1. Embed query
    retrieval_start = time.time()
    query_vector = get_query_embedding(request.query)
    
    # 2. Search Qdrant
    search_results = search_qdrant(query_vector, request.filters, request.top_k)
    retrieval_time_ms = int((time.time() - retrieval_start) * 1000)
    
    # Fallback if no matching documents are found above threshold
    if not search_results:
        answer = "Nie znajduję w dostępnej bazie wiedzy informacji pozwalających odpowiedzieć na to pytanie."
        sources = []
        latency_ms = int((time.time() - start_time) * 1000)
        
        # Log to audit file
        write_audit_log(
            interaction_uid=interaction_uid,
            user_id=request.user_id,
            session_id=request.session_id,
            query=request.query,
            response=answer,
            sources=[],
            model_name="bielik-11b-v3.0-instruct",
            tokens_prompt=0,
            tokens_completion=0,
            latency_ms=latency_ms
        )
        
        return ChatResponse(
            interaction_uid=interaction_uid,
            answer=answer,
            sources=sources,
            model="bielik-11b-v3.0-instruct",
            metrics=MetricsResponse(
                latency_ms=latency_ms,
                tokens_prompt=0,
                tokens_completion=0,
                retrieval_time_ms=retrieval_time_ms,
                llm_time_ms=0
            ),
            transparency_notice="To jest automatyczna odpowiedź systemu AI (Bielik-11B-v3.0-Instruct) działającego w oparciu o bazę wiedzy PEI. Odpowiedzi mogą zawierać błędy. Interakcje są rejestrowane."
        )
        
    # 3. Build context & prompt
    sources_list = []
    context_chunks = []
    
    for idx, hit in enumerate(search_results):
        ref = idx + 1
        payload = hit["payload"]
        score = hit["score"]
        
        sources_list.append(SourceResponse(
            ref=ref,
            doc_id=payload["doc_id"],
            doc_title=payload["doc_title"],
            category=payload.get("category", ""),
            section=payload["section"],
            page=payload["page"],
            score=score,
            snippet=payload["text"],
            url=payload.get("source_url", "")
        ))
        
        context_chunks.append(
            f"[{ref}] Źródło: {payload['doc_title']}, Sekcja: {payload['section']}, Strona: {payload['page']}\n"
            f"Treść: {payload['text']}"
        )
        
    context_str = "\n\n---\n\n".join(context_chunks)
    
    # System prompt
    system_prompt = (
        "Jesteś ekspertem i asystentem AI dla Platformy Edukacyjno-Informacyjnej (PEI) ochrony zdrowia w Polsce. "
        "Twoim zadaniem jest odpowiadanie na pytania użytkownika wyłącznie na podstawie dostarczonego kontekstu z bazy wiedzy.\n\n"
        "Zasady, których MUSISZ bezwzględnie przestrzegać:\n"
        "1. Odpowiadaj wyłącznie w języku polskim.\n"
        "2. Odpowiadaj zwięźle (maksymalnie około 300 słów), w sposób prosty, jasny i przystępny dla odbiorcy (unikaj nadmiernie skomplikowanego języka urzędowego lub medycznego), zachowując profesjonalny i neutralny ton.\n"
        "3. Każdy fakt, który podajesz w odpowiedzi, MUSI być opatrzony cytowaniem w formacie [N], gdzie N to numer źródła z listy dostarczonego kontekstu (np. [1], [2]).\n"
        "4. Nie wymyślaj informacji ani nie wykraczaj poza dostarczony kontekst. Jeśli dostarczone fragmenty nie zawierają odpowiedzi pozwalającej rozwiązać problem, powiedz: \"Nie znajduję w dostępnej bazie wiedzy informacji pozwalających odpowiedzieć na to pytanie.\"\n"
        "5. Nie udzielaj porad medycznych ani opinii politycznych.\n\n"
        f"Kontekst z bazy wiedzy:\n{context_str}"
    )
    
    # ChatML Template for Bielik-11B-v3.0-Instruct
    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\nPytanie: {request.query}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    
    # 4. Call Bielik via RunPod
    llm_start = time.time()
    llm_output = call_runpod_llm(prompt)
    llm_time_ms = int((time.time() - llm_start) * 1000)
    
    # Extract output text and usage
    if isinstance(llm_output, list) and len(llm_output) > 0:
        llm_output = llm_output[0]
        
    choices = llm_output.get("choices", []) if isinstance(llm_output, dict) else []
    tokens_text = ""
    if choices:
        tokens = choices[0].get("tokens", [])
        if tokens:
            tokens_text = tokens[0]
            
    usage = llm_output.get("usage", {}) if isinstance(llm_output, dict) else {}
    tokens_prompt = usage.get("input", 0)
    tokens_completion = usage.get("output", 0)
    
    # Cleanup response text
    answer = tokens_text.strip()
    
    # 5. Save interaction to audit log
    latency_ms = int((time.time() - start_time) * 1000)
    audit_sources = [s.model_dump() for s in sources_list]
    
    write_audit_log(
        interaction_uid=interaction_uid,
        user_id=request.user_id,
        session_id=request.session_id,
        query=request.query,
        response=answer,
        sources=audit_sources,
        model_name="bielik-11b-v3.0-instruct",
        tokens_prompt=tokens_prompt,
        tokens_completion=tokens_completion,
        latency_ms=latency_ms
    )
    
    return ChatResponse(
        interaction_uid=interaction_uid,
        answer=answer,
        sources=sources_list,
        model="bielik-11b-v3.0-instruct",
        metrics=MetricsResponse(
            latency_ms=latency_ms,
            tokens_prompt=tokens_prompt,
            tokens_completion=tokens_completion,
            retrieval_time_ms=retrieval_time_ms,
            llm_time_ms=llm_time_ms
        ),
        transparency_notice="To jest automatyczna odpowiedź systemu AI (Bielik-11B-v3.0-Instruct) działającego w oparciu o bazę wiedzy PEI. Odpowiedzi mogą zawierać błędy. Interakcje są rejestrowane."
    )

@app.get("/admin/audit/download")
def download_audit_log(username: str = Depends(authenticate_user)):
    if not os.path.exists(AUDIT_LOG_PATH):
        raise HTTPException(status_code=404, detail="Plik audytu nie został jeszcze utworzony.")
    return FileResponse(
        path=AUDIT_LOG_PATH,
        filename="interactions.jsonl",
        media_type="application/x-jsonlines"
    )

@app.get("/health")
def health_check():
    health_status = {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dependencies": {
            "embedding_service": "unknown",
            "qdrant": "unknown",
            "llm_runpod": "ok" if RUNPOD_API_KEY else "missing_api_key"
        }
    }
    
    overall_ok = True
    
    # 1. Check Embedding service
    try:
        req = urllib.request.Request(f"{EMBEDDING_URL}/health", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            emb_res = json.loads(resp.read().decode("utf-8"))
            if emb_res.get("status") == "ok":
                health_status["dependencies"]["embedding_service"] = "ok"
            else:
                health_status["dependencies"]["embedding_service"] = "unhealthy"
                overall_ok = False
    except Exception as e:
        health_status["dependencies"]["embedding_service"] = f"offline: {str(e)}"
        overall_ok = False
        
    # 2. Check Qdrant
    try:
        req = urllib.request.Request(f"{QDRANT_URL}/collections", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            # If we can connect and get collections list, it's ok
            health_status["dependencies"]["qdrant"] = "ok"
    except Exception as e:
        health_status["dependencies"]["qdrant"] = f"offline: {str(e)}"
        overall_ok = False
        
    if not overall_ok:
        health_status["status"] = "error"
        raise HTTPException(status_code=503, detail=health_status)
        
    return health_status

@app.post("/admin/ingest")
def ingest_document(doc: DocumentIngest, background_tasks: BackgroundTasks, username: str = Depends(authenticate_user)):
    # This endpoint allows direct injection of single chunks to Qdrant
    # 1. Generate embedding for the chunk text
    vector = get_query_embedding(doc.text)
    
    # 2. Prepare payload
    point_uuid = str(uuid.uuid4())
    payload = {
        "doc_id": doc.doc_id,
        "doc_title": doc.doc_title,
        "doc_type": doc.doc_type,
        "category": doc.category,
        "publisher": doc.publisher,
        "publication_date": doc.publication_date,
        "language": "pl",
        "tags": doc.tags,
        "source_url": doc.source_url,
        "section": doc.section,
        "page": doc.page,
        "text": doc.text,
        "chunk_id": f"ingested_{doc.doc_id}_{int(time.time())}"
    }
    
    # 3. Upsert to Qdrant
    url = f"{QDRANT_URL}/collections/pei_knowledge_base/points?wait=true"
    payload_qdrant = {
        "points": [
            {
                "id": point_uuid,
                "vector": vector,
                "payload": payload
            }
        ]
    }
    
    try:
        http_request(url, "PUT", payload_qdrant)
        return {"status": "success", "point_id": point_uuid, "message": "Dokument został pomyślnie zaimportowany i zaindeksowany."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Błąd podczas zapisu do Qdrant: {str(e)}")

# Serve static frontend files
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

@app.get("/")
def read_index(username: str = Depends(authenticate_user)):
    index_path = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail="index.html not found")

app.mount("/", StaticFiles(directory=frontend_dir), name="frontend")

