import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from rag.index import get_store


def tokenize(text):
    tokens = re.findall(r"[a-z0-9][a-z0-9.,%+\-/]*", text.lower())
    return [t.rstrip(".,-") for t in tokens]      # keeps 11,75,919 and 10.1% whole


class HybridSearch:
    def __init__(self, ticker):
        self.ticker = ticker
        self.store = get_store()
        data = self.store.get(where={"ticker": ticker})
        self.docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(data["documents"], data["metadatas"])
        ]
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def search(self, question, k=5, pool=20):
        vector = self.store.similarity_search(
            question, k=pool, filter={"ticker": self.ticker}
        )
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)[:pool]
        keyword = [self.docs[i] for i in order if scores[i] > 0]

        # reciprocal rank fusion: a chunk near the top of either list scores well
        fused = {}
        for ranking in (vector, keyword):
            for rank, doc in enumerate(ranking, start=1):
                key = (doc.metadata["pdf_page"], doc.metadata["side"], doc.page_content)
                score, _ = fused.get(key, (0.0, doc))
                fused[key] = (score + 1 / (60 + rank), doc)

        best = sorted(fused.values(), key=lambda item: item[0], reverse=True)
        return [doc for _, doc in best[:k]]