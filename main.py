# main.py (your FastAPI file)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests, os, traceback, pickle, faiss
from sentence_transformers import SentenceTransformer
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Load FAISS + docs
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("docs.index")
with open("docs.pkl", "rb") as f:
    documents = pickle.load(f)

class ChatRequest(BaseModel):
    message: str

def search_docs(query, k=3):
    q_embed = model.encode([query])
    D, I = index.search(np.array(q_embed), k)
    return [documents[i] for i in I[0]]

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        # Step 1: Retrieve relevant docs
        context_docs = search_docs(request.message, k=3)
        context = "\n".join(context_docs)

        # Step 2: Send to OpenRouter
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "My GPT Chatbot"
        }
        payload = {
            "model": "openai/gpt-3.5-turbo",
            "messages": [
                {"role": "system", "content": "You are a helpful chatbot for Agarwal Packers and Movers. Only answer using the provided context."},
                {"role": "user", "content": f"Question: {request.message}\n\nContext: {context}"}
            ],
            "max_tokens": 200,
            "temperature": 0.3
        }

        res = requests.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers)
        res.raise_for_status()
        data = res.json()
        reply = data["choices"][0]["message"]["content"].strip()
        return {"reply": reply}

    except Exception as e:
        print("ERROR OCCURRED:", e)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
