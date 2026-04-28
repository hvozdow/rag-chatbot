# rag/vector_store.py
# vector_store.py — додай на самий верх ДО OpenAI()
from dotenv import load_dotenv
load_dotenv()  # ← це має бути ДО OpenAI()

from openai import OpenAI
client = OpenAI()
import chromadb
from openai import OpenAI
from pathlib import Path

client = OpenAI()
CHROMA_PATH = "./chroma_db"  # зберігається на диску

def get_collection(name: str = "documents"):
    """Повертає або створює persistent колекцію"""
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return chroma_client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"}
    )

def get_embedding(text: str) -> list:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def add_documents(chunks: list[str], source: str, collection):
    """Додає chunks до колекції, уникає дублікатів"""
    existing = collection.get()["ids"]
    
    new_chunks, new_embeddings, new_ids, new_metas = [], [], [], []
    
    for i, chunk in enumerate(chunks):
        doc_id = f"{source}_{i}"
        if doc_id in existing:
            continue  # пропускаємо якщо вже є
        
        new_chunks.append(chunk)
        new_embeddings.append(get_embedding(chunk))
        new_ids.append(doc_id)
        new_metas.append({"source": source, "chunk": i})
    
    if new_chunks:
        collection.add(
            documents=new_chunks,
            embeddings=new_embeddings,
            ids=new_ids,
            metadatas=new_metas
        )
        print(f"✅ Додано {len(new_chunks)} chunks з '{source}'")
    else:
        print(f"⏭️ '{source}' вже є в базі, пропускаємо")

def search(query: str, collection, n_results: int = 3) -> list[dict]:
    """Повертає релевантні chunks з метаданими"""
    query_emb = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
    return [
        {"text": doc, "source": meta["source"], "score": 1 - dist}
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )
    ]