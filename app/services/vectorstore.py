from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct

import os
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

client = QdrantClient(url=f"http://{QDRANT_HOST}:{QDRANT_PORT}")

COLLECTION_PREFIX = "fitness_agent_"

def collection_name(user_id: str):
    return COLLECTION_PREFIX + user_id

def ensure_collection(user_id: str, dim: int):
    name = collection_name(user_id)
    try:
        client.get_collection(name)
    except Exception:
        client.recreate_collection(collection_name=name, vectors_config={"size": dim, "distance": "Cosine"})

def upsert_vector(user_id: str, text: str, vector):
    name = collection_name(user_id)
    ensure_collection(user_id, dim=len(vector))
    point = PointStruct(id=None, vector=vector, payload={"text": text})
    client.upsert(collection_name=name, points=[point])

def query_vectors(user_id: str, vector, top_k=4):
    name = collection_name(user_id)
    try:
        res = client.search(collection_name=name, query_vector=vector, limit=top_k)
        return [hit.point for hit in res]
    except Exception:
        return []
