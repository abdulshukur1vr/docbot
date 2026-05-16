import os
from pypdf import PdfReader

def load_pdfs(folder):
    texts = []

    for file in os.listdir(folder):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(folder, file))

            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""

            if text.strip():
                texts.append(text)

    if not texts:
        raise ValueError("No PDF content found")

    return "\n".join(texts)
