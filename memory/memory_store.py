import pickle, os
import numpy as np
import faiss
import ollama
from config import EMBED_MODEL, MEMORY_FILE

memory_texts = []
memory_index = None


def load_memory():
    global memory_texts, memory_index

    if not os.path.exists(MEMORY_FILE):
        return

    with open(MEMORY_FILE, "rb") as f:
        memory_texts = pickle.load(f)

    if memory_texts:
        vectors = embed_memory(memory_texts)
        memory_index = build_memory_index(vectors)


def save_memory():
    with open(MEMORY_FILE, "wb") as f:
        pickle.dump(memory_texts, f)


def embed_memory(texts):
    return np.array([
        ollama.embeddings(model=EMBED_MODEL, prompt=t)["embedding"]
        for t in texts
    ]).astype("float32")


def build_memory_index(vectors):
    index = faiss.IndexFlatL2(len(vectors[0]))
    index.add(vectors)
    return index


def add_memory(text):
    global memory_index

    emb = ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]
    vec = np.array([emb]).astype("float32")

    memory_texts.append(text)

    if memory_index is None:
        memory_index = faiss.IndexFlatL2(len(emb))

    memory_index.add(vec)


def retrieve_memory(query, k=3):
    if memory_index is None:
        return []

    q = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    q_vec = np.array([q]).astype("float32")

    _, idx = memory_index.search(q_vec, k)

    results = [(i, memory_texts[i]) for i in idx[0]]
    results.sort(key=lambda x: x[0], reverse=True)

    return [r[1] for r in results[:3]]
