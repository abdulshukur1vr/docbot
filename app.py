from ingestion.fetch import smart_fetch_page
from ingestion.cleaner import clean_html
from ingestion.pdf_loader import load_pdfs

from rag.chunking import chunk_text
from rag.embeddings import embed
from rag.index import build_index
from rag.retrieval import retrieve

from memory.memory_store import *
from memory.summarizer import summarize

from llm.generator import generate
from config import *

def main():
    load_memory()

    url = input("🔗 URL: ")

    try:
        html = smart_fetch_page(url)
        text = clean_html(html)
    except:
        text = load_pdfs(PDF_FOLDER)

    chunks = chunk_text(text, CHUNK_SIZE)
    vectors = embed(chunks)
    index = build_index(vectors)

    turn = 0

    while True:
        q = input("You: ")

        if q == "exit":
            break

        doc_ctx = retrieve(q, chunks, index)
        mem_ctx = retrieve_memory(q)

        context = mem_ctx + doc_ctx

        ans = generate(q, context)

        print("\n🤖", ans, "\n")

        add_memory(f"Q: {q}\nA: {ans}")
        save_memory()

        turn += 1
        if turn % 10 == 0:
            summarize()

if __name__ == "__main__":
    main()
