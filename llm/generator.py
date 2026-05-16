import ollama
from config import LLM_MODEL, MAX_CONTEXT_CHARS

def generate(question, context_chunks):
    context = ""

    for c in context_chunks:
        if len(context) + len(c) > MAX_CONTEXT_CHARS:
            break
        context += c + "\n\n"

    prompt = f"""
Use context to answer.

{context}

Q: {question}
"""

    res = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return res["message"]["content"]
