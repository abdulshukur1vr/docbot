import ollama
import numpy as np
from config import EMBED_MODEL

def embed(texts):
    vectors = []

    for t in texts:
        res = ollama.embeddings(model=EMBED_MODEL, prompt=t)
        vectors.append(res["embedding"])

    return np.array(vectors).astype("float32")
