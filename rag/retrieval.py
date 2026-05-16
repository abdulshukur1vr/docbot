import numpy as np
import ollama
from config import EMBED_MODEL

def retrieve(query, chunks, index, k=3):
    q = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    q_vec = np.array([q]).astype("float32")

    _, idx = index.search(q_vec, k)

    return [chunks[i] for i in idx[0]]
