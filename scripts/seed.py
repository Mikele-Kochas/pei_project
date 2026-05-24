import os
import json
import uuid
import argparse
import urllib.request
import urllib.error
import time

def call_embedding_service(texts, embedding_url):
    payload = {"inputs": texts}
    req = urllib.request.Request(
        f"{embedding_url}/embed",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["embeddings"]
    except urllib.error.HTTPError as e:
        print(f"Error calling embedding service: {e.code} - {e.read().decode('utf-8')}")
        raise
    except Exception as e:
        print(f"Failed to connect to embedding service: {e}")
        raise

def qdrant_request(url, method="GET", data=None):
    req_data = json.dumps(data).encode("utf-8") if data else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=req_data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # For check if collection exists, we might get 404
        if method == "GET" and e.code == 404:
            return None
        print(f"Qdrant API error: {e.code} - {e.read().decode('utf-8')}")
        raise
    except Exception as e:
        print(f"Failed to connect to Qdrant: {e}")
        raise

def setup_qdrant_collection(qdrant_url, collection_name):
    check_url = f"{qdrant_url}/collections/{collection_name}"
    print(f"Checking if Qdrant collection '{collection_name}' exists...")
    
    resp = qdrant_request(check_url, "GET")
    if resp is not None:
        print(f"Collection '{collection_name}' already exists.")
        return
    
    print(f"Creating collection '{collection_name}' with 1024-dim vectors...")
    create_url = f"{qdrant_url}/collections/{collection_name}"
    payload = {
        "vectors": {
            "size": 1024,
            "distance": "Cosine"
        }
    }
    qdrant_request(create_url, "PUT", payload)
    print("Collection created successfully.")
    
    # Create payload indexes for filtering
    fields_to_index = ["doc_id", "doc_type", "category", "publisher", "language", "tags", "publication_date"]
    for field in fields_to_index:
        print(f"Creating index for field: {field}...")
        index_url = f"{qdrant_url}/collections/{collection_name}/index"
        index_payload = {
            "field_name": field,
            "field_schema": "keyword"
        }
        qdrant_request(index_url, "PUT", index_payload)

def seed_data(data_path, qdrant_url, embedding_url, collection_name):
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return
    
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    documents = data.get("documents", [])
    print(f"Loaded {len(documents)} documents from seed data.")
    
    points = []
    texts_to_embed = []
    chunk_metadatas = []
    
    for doc in documents:
        doc_meta = {
            "doc_id": doc.get("doc_id"),
            "doc_title": doc.get("doc_title"),
            "doc_type": doc.get("doc_type"),
            "category": doc.get("category"),
            "publisher": doc.get("publisher"),
            "publication_date": doc.get("publication_date"),
            "language": doc.get("language", "pl"),
            "tags": doc.get("tags", []),
            "source_url": doc.get("source_url")
        }
        
        for chunk in doc.get("chunks", []):
            chunk_id = chunk.get("chunk_id")
            section = chunk.get("section")
            page = chunk.get("page")
            text = chunk.get("text")
            
            # Construct a deterministic UUID based on chunk_id so it is idempotent
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
            
            payload = {
                **doc_meta,
                "chunk_id": chunk_id,
                "section": section,
                "page": page,
                "text": text
            }
            
            texts_to_embed.append(text)
            chunk_metadatas.append((point_uuid, payload))
            
    print(f"Generating embeddings for {len(texts_to_embed)} chunks...")
    
    # Process in batches to avoid extremely large HTTP requests
    batch_size = 8
    embeddings = []
    for i in range(0, len(texts_to_embed), batch_size):
        batch_texts = texts_to_embed[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(texts_to_embed)-1)//batch_size + 1}...")
        batch_embs = call_embedding_service(batch_texts, embedding_url)
        embeddings.extend(batch_embs)
        
    print("Embedding generation completed. Preparing Qdrant points...")
    for (point_uuid, payload), vector in zip(chunk_metadatas, embeddings):
        points.append({
            "id": point_uuid,
            "vector": vector,
            "payload": payload
        })
        
    print(f"Upserting {len(points)} points to Qdrant collection '{collection_name}'...")
    upsert_url = f"{qdrant_url}/collections/{collection_name}/points?wait=true"
    
    # Upsert in batches
    qdrant_batch_size = 20
    for i in range(0, len(points), qdrant_batch_size):
        batch_points = points[i:i+qdrant_batch_size]
        upsert_payload = {"points": batch_points}
        qdrant_request(upsert_url, "PUT", upsert_payload)
        print(f"Upserted points {i} to {i + len(batch_points)}...")
        
    print("Data seeding completed successfully!")

def main():
    parser = argparse.ArgumentParser(description="Seed Qdrant Vector DB with PEI knowledge base")
    parser.add_argument("--data", default="seed_data.json", help="Path to seed data json file")
    parser.add_argument("--qdrant-url", default="http://localhost:6333", help="Qdrant API base URL")
    parser.add_argument("--embedding-url", default="http://localhost:8081", help="Embedding Service API base URL")
    parser.add_argument("--collection", default="pei_knowledge_base", help="Qdrant collection name")
    
    args = parser.parse_args()
    
    # Wait for services to be ready
    print("Verifying Qdrant and Embedding services are healthy...")
    retries = 30
    qdrant_ready = False
    embedding_ready = False
    
    for i in range(retries):
        if not qdrant_ready:
            try:
                # Check Qdrant
                qdrant_request(f"{args.qdrant_url}/collections", "GET")
                qdrant_ready = True
                print("Qdrant service is online!")
            except Exception:
                pass
                
        if not embedding_ready:
            try:
                # Check Embedding
                req = urllib.request.Request(f"{args.embedding_url}/health", method="GET")
                with urllib.request.urlopen(req) as resp:
                    status = json.loads(resp.read().decode("utf-8")).get("status")
                    if status == "ok":
                        embedding_ready = True
                        print("Embedding service is online!")
            except Exception:
                pass
                
        if qdrant_ready and embedding_ready:
            break
            
        print(f"Waiting for services... ({i+1}/{retries})")
        time.sleep(3)
        
    if not (qdrant_ready and embedding_ready):
        print("Error: Services are not ready. Please make sure docker containers are running.")
        return
        
    setup_qdrant_collection(args.qdrant_url, args.collection)
    seed_data(args.data, args.qdrant_url, args.embedding_url, args.collection)

if __name__ == "__main__":
    main()
