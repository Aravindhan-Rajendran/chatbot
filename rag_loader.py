# rag_loader.py
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# Embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Example: scrape one page
def scrape_page(url):
    page = requests.get(url)
    soup = BeautifulSoup(page.content, "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    print(f"📄 Extracted from {url}:\n{text}\n")  # full text
    return text

# Split text into chunks
def chunk_text(text, chunk_size=300):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

# Build FAISS index
def build_index(urls):
    documents = []
    for url in urls:
        text = scrape_page(url)
        documents.extend(chunk_text(text))

    embeddings = model.encode(documents)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings)) # pyright: ignore[reportCallIssue]

    # Save index + docs
    faiss.write_index(index, "docs.index")
    with open("docs.pkl", "wb") as f:
        pickle.dump(documents, f)

    print("✅ Index built with", len(documents), "documents")

if __name__ == "__main__":
    urls = [
        "https://quote2cash.com/"
    ]
    build_index(urls)
