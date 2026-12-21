import sys
from rag.index import get_store

term = sys.argv[1]
data = get_store().get()

for text, meta in zip(data["documents"], data["metadatas"]):
    flat = " ".join(text.split())
    i = flat.find(term)
    if i != -1:
        print(meta["ticker"], "PDF page", meta["pdf_page"], meta["side"])
        print("   ...", flat[max(0, i - 80): i + 120], "...")