from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")  # small & fast; change if you want

def get_embedding(text: str):
    vec = model.encode(text, normalize_embeddings=True)
    return vec.tolist()
