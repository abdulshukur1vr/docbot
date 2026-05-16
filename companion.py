import requests
from bs4 import BeautifulSoup
import numpy as np
import faiss
import ollama
import os
from pypdf import PdfReader

from playwright.sync_api import sync_playwright

def load_pdfs_from_folder(folder_path="RAG"):
    texts = []

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            path = os.path.join(folder_path, file)
            reader = PdfReader(path)

            pdf_text = ""
            for page in reader.pages:
                pdf_text += page.extract_text() or ""

            if pdf_text.strip():
                texts.append(pdf_text)

    if not texts:
        raise ValueError("No usable PDF text found in RAG folder.")

    return "\n".join(texts)

# ------ smart fetch ---------
def smart_fetch_page(url, use_browser=False, storage_path="auth.json"):
    # Try fast path first
    if not use_browser:
        try:
            res = requests.get(url, timeout=10)
            res.raise_for_status()

            # If page is suspiciously empty → fallback
            if len(res.text) < 1000:
                raise ValueError("Content too small, likely JS page")

            return res.text
        except Exception as e:
            print("⚠️ Requests failed, switching to browser:", e)

    # Browser fallback
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        context = browser.new_context(
            storage_state=storage_path if storage_path else None
        )

        page = context.new_page()
        page.goto(url)

        page.wait_for_load_state("networkidle")

        html = page.content()
        browser.close()
        return html

# -------- save login session ----------
def save_login_session(login_url, storage_path="auth.json"):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)  # visible for login
        context = browser.new_context()
        page = context.new_page()

        page.goto(login_url)

        print("👉 Please log in manually in the opened browser...")
        input("Press ENTER after logging in...")

        context.storage_state(path=storage_path)
        print(f"✅ Session saved to {storage_path}")

        browser.close()

# -------- Fetch --------
def fetch_page(url):
    res = requests.get(url)
    res.raise_for_status()
    print(res.text)
    return res.text

# -------- Clean --------
def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)

# -------- Chunk --------
def chunk_text(text, chunk_size=200):
    words = text.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]

# -------- Embeddings (LOCAL) --------
def embed_texts(texts):
    vectors = []
    for t in texts:
        res = ollama.embeddings(
            model="nomic-embed-text",
            prompt=t
        )
        vectors.append(res["embedding"])
    return np.array(vectors).astype("float32")

# -------- Index --------
'''
def build_index(vectors):
    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index
'''

def build_index(vectors):
    if len(vectors) == 0:
        raise ValueError("Cannot build index: no vectors found.")

    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index

# -------- Retrieve --------
def retrieve(query, chunks, index, k=3):
    res = ollama.embeddings(
        model="nomic-embed-text",
        prompt=query
    )
    q_vec = np.array([res["embedding"]]).astype("float32")

    _, idx = index.search(q_vec, k)
    return [chunks[i] for i in idx[0]]

# -------- Ask LLM (LOCAL) --------
def ask_llm(question, context_chunks):
    # context = "\n\n".join(context_chunks)
    context = ""

    for chunk in context_chunks:
        if len(context) + len(chunk) > 6000:
            print("Info: context length is more than 6000")
            break
        context += chunk + "\n\n"


    prompt = f"""
You are a helpful assistant.

Use both:
- Document context
- Conversation memory

If answer is not found, say: Not found in context

CONTEXT:
{context}

QUESTION:
{question}
"""

    res = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return res["message"]["content"]

# -------- Main --------
'''
def main():
    url = input("🔗 Enter URL: ").strip()

    print("\n📥 Fetching page...")
    html = smart_fetch_page(url)

    print("🧹 Cleaning...")
    # text = clean_html(html)
    text = clean_html(html) + "\n" + load_pdfs_from_folder("RAG")
    
    print("✂️ Chunking...")
    chunks = chunk_text(text)

    print(f"📊 {len(chunks)} chunks created")

    print("🧠 Embedding...")
    vectors = embed_texts(chunks)

    print("📚 Indexing...")
    index = build_index(vectors)

    print("\n💬 Ready! Ask questions (type 'exit')\n")

    while True:
        q = input("You: ")

        if q.lower() in ["exit", "quit"]:
            break

        relevant = retrieve(q, chunks, index)
        answer = ask_llm(q, relevant)

        print("\n🤖 Answer:\n", answer, "\n")
'''

memory_texts = []
memory_vectors = []
memory_index = None

def add_to_memory(text):
    global memory_index, memory_texts, memory_vectors

    emb = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )["embedding"]

    vec = np.array([emb]).astype("float32")

    memory_texts.append(text)
    memory_vectors.append(vec[0])

    # rebuild index (simple version)
    if len(memory_vectors) == 1:
        dim = len(memory_vectors[0])
        memory_index = faiss.IndexFlatL2(dim)

    memory_index.add(vec)

def retrieve_memory(query, k=3):
    if memory_index is None or len(memory_texts) == 0:
        return []

    q_emb = ollama.embeddings(
        model="nomic-embed-text",
        prompt=query
    )["embedding"]

    q_vec = np.array([q_emb]).astype("float32")

    _, idx = memory_index.search(q_vec, k)

    return [memory_texts[i] for i in idx[0] if i < len(memory_texts)]

import os
import pickle

MEMORY_FILE = "memory.pkl"

def save_memory():
    with open(MEMORY_FILE, "wb") as f:
        pickle.dump(memory_texts, f)

def load_memory():
    global memory_index, memory_texts, memory_vectors

    if not os.path.exists(MEMORY_FILE):
        return

    with open(MEMORY_FILE, "rb") as f:
        memory_texts = pickle.load(f)

    # rebuild vectors + index
    memory_vectors = embed_texts(memory_texts)
    memory_index = build_index(memory_vectors)

def retrieve_memory(query, k=5):
    if memory_index is None or len(memory_texts) == 0:
        return []

    q_emb = ollama.embeddings(
        model="nomic-embed-text",
        prompt=query
    )["embedding"]

    q_vec = np.array([q_emb]).astype("float32")

    distances, idx = memory_index.search(q_vec, k)

    results = []
    for i in idx[0]:
        if i < len(memory_texts):
            results.append((i, memory_texts[i]))

    # 🔥 prioritize recent
    results.sort(key=lambda x: x[0], reverse=True)

    return [r[1] for r in results[:3]]

def summarize_memory():
    global memory_texts, memory_index, memory_vectors

    joined = "\n".join(memory_texts[-20:])  # last 20 entries

    prompt = f"""
Summarize this conversation into key facts and useful context:

{joined}
"""

    res = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    summary = res["message"]["content"]

    # replace old memory with summary
    memory_texts = [f"SUMMARY: {summary}"]

    memory_vectors = embed_texts(memory_texts)
    memory_index = build_index(memory_vectors)


def main():
    load_memory()

    url = input("🔗 Enter URL: ").strip()

    print("\n📥 Fetching page...")

    try:
        html = smart_fetch_page(url)
        print("🧹 Cleaning...")
        text = clean_html(html)

        if not text.strip():
            raise ValueError("Empty page content")

        print("✅ Using web page data")

    except Exception as e:
        print(f"⚠️ Web fetch failed: {e}")
        print("📄 Falling back to PDFs in RAG folder...")

        text = load_pdfs_from_folder("RAG")

        print("✅ Loaded PDF data")

    print("🧹 Cleaning...")

    if not text.strip():
        raise ValueError("No text extracted. Page may require login or JS.")

    print("✂️ Chunking...")
    chunks = chunk_text(text)

    print(f"📊 {len(chunks)} chunks created")

    if not chunks:
        raise ValueError("No chunks created.")

    print("🧠 Embedding...")
    vectors = embed_texts(chunks)

    print("📚 Indexing...")
    index = build_index(vectors)

    print("\n💬 Ready! Ask questions (type 'exit')\n")

    turn_count = 0

    while True:
        turn_count += 1

        if turn_count % 10 == 0:
            summarize_memory()

        q = input("You: ")

        if q.lower() in ["exit", "quit"]:
            break
        
        doc_context = retrieve(q, chunks, index)
        mem_context = retrieve_memory(q)
        
        context = doc_context + mem_context

        answer = ask_llm(q, context)

        print("\n🤖 Answer:\n", answer, "\n")

if __name__ == "__main__":
    main()


