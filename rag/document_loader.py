# rag/document_loader.py
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path

def load_pdf(path: str) -> str:
    """Читає PDF і повертає весь текст"""
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def load_txt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")

def load_document(path: str) -> str:
    """Автоматично визначає тип файлу"""
    if path.endswith(".pdf"):
        return load_pdf(path)
    elif path.endswith(".txt"):
        return load_txt(path)
    else:
        raise ValueError(f"Непідтримуваний формат: {path}")

def split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Ділить текст на шматки з перекриттям.
    overlap потрібен щоб не втрачати контекст на межах chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_text(text)