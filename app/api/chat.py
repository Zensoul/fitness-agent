from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.embeddings import get_embedding
from app.services.vectorstore import upsert_vector, query_vectors
from app.services.llm_client import call_local_llm

router = APIRouter()

class ChatRequest(BaseModel):
    user_id: str
    message: str

@router.post("/chat")
async def chat(req: ChatRequest):
    # 1) embed user message (local model)
    emb = get_embedding(req.message)

    # 2) upsert into qdrant for memory (user-specific collection)
    upsert_vector(user_id=req.user_id, text=req.message, vector=emb)

    # 3) retrieve top-k similar docs (RAG)
    hits = query_vectors(user_id=req.user_id, vector=emb, top_k=4)

    # 4) build prompt with retrieved context
    context = "\n\n".join([h['payload']['text'] for h in hits])
    prompt = f"Context:\n{context}\n\nUser message:\n{req.message}\n\nAnswer as a friendly fitness coach."

    # 5) call local LLM server (text-generation-webui or other)
    reply = call_local_llm(prompt)

    return {"reply": reply}
