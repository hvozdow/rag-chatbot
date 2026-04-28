# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from rag.vector_store import get_collection, search, add_documents
from rag.document_loader import load_document, split_into_chunks
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
app = FastAPI(title="RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

openai_client = OpenAI()
collection = get_collection()

# ==========================================
# Схеми
# ==========================================
class AskRequest(BaseModel):
    question: str
    history: list[dict] = []  # [{"role": "user", "content": "..."}]

class IngestRequest(BaseModel):
    path: str  # шлях до файлу

# ==========================================
# Завантаження документів
# ==========================================
@app.post("/ingest")
def ingest(req: IngestRequest):
    text = load_document(req.path)
    chunks = split_into_chunks(text)
    add_documents(chunks, source=req.path, collection=collection)
    return {"status": "ok", "chunks": len(chunks)}

# ==========================================
# Питання-відповідь з пам'яттю
# ==========================================
@app.post("/ask")
def ask(req: AskRequest):
    # 1. Знаходимо релевантні документи
    docs = search(req.question, collection, n_results=3)
    context = "\n\n".join([f"[{d['source']}]\n{d['text']}" for d in docs])

    # 2. Будуємо messages з історією
    system_prompt = f"""You are a customer support assistant. 
CRITICAL RULE: Always respond in the SAME language as the user's question.
If question is in English - answer in English.
If question is in Ukrainian - answer in Ukrainian.
Answer ONLY based on the provided context.
If the answer is not in the context - say you don't know.

Context:
{context}"""

    messages = [{"role": "system", "content": system_prompt}]
    messages += req.history  # додаємо попередні повідомлення
    messages.append({"role": "user", "content": req.question})

    # 3. Генеруємо відповідь
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0
    )
    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": [d["source"] for d in docs],
        "docs_used": [d["text"][:100] + "..." for d in docs]
    }

@app.get("/")
def root():
    return {"status": "RAG Chatbot running"}