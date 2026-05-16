import ollama
from config import LLM_MODEL
from memory.memory_store import memory_texts, build_memory_index, embed_memory

def summarize():
    global memory_texts

    joined = "\n".join(memory_texts[-20:])

    prompt = f"Summarize:\n{joined}"

    res = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    summary = res["message"]["content"]

    memory_texts = [f"SUMMARY: {summary}"]
