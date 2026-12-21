import os
import re
import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pathlib import Path

RAG_DIR = Path(__file__).parent       # the rag/ folder
ROOT = RAG_DIR.parent                 # the project folder

INDEX_DIR = os.environ.get("RAG_INDEX_DIR", str(RAG_DIR / "chroma_db"))
REPORTS = {"RELIANCE.NS": str(ROOT / "reports" / "RELIANCE_2025-26.pdf")}

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

def load_report(path, ticker):
    docs = []
    for number, page in enumerate(pymupdf.open(path), start=1):
        r = page.rect
        if r.width > r.height * 1.2:          # two printed pages side by side
            mid = r.x0 + r.width / 2
            parts = [("left", pymupdf.Rect(r.x0, r.y0, mid, r.y1)),
                     ("right", pymupdf.Rect(mid, r.y0, r.x1, r.y1))]
        else:
            parts = [("full", r)]

        for side, area in parts:
            text = page.get_text("text", clip=area)
            text = re.sub(r"(?<![A-Za-z])I (?=\d)", "₹", text)
            text = text.replace("(J Crore)", "(₹ Crore)")
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"ticker": ticker, "pdf_page": number, "side": side},
                ))
    return docs


def get_store():
    return Chroma(
        collection_name="reports",
        embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
        persist_directory=INDEX_DIR,
    )


def build_index():
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for ticker, path in REPORTS.items():
        chunks += splitter.split_documents(load_report(path, ticker))

    store = get_store()
    for i in range(0, len(chunks), 100):
        store.add_documents(chunks[i:i + 100])
        print(f"embedded {min(i + 100, len(chunks))}/{len(chunks)}")


if __name__ == "__main__":
    build_index()