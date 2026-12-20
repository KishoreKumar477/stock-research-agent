from RAG.index import get_store

import os
from RAG.index import get_store, INDEX_DIR

K = int(os.environ.get("K", "5"))   # keep K=5 to match search_reports in app.py
print("index:", INDEX_DIR, "| K =", K)
# (search question, phrase that must appear in the results)
CASES = [
    ("outlook for oil and gas", "6% to 15% by 2030"),
    ("oil and gas EBITDA change", "10.1%"),
    ("outlook for media business", "next era of entertainment"),
    ("EBITDA of the media and entertainment segment", "5,842"),
    ("oil and gas strategic objective", "resilient growth and sustainable stakeholder value"),
    ("KG D6 infill wells planned", "four infill wells"),
]

store = get_store()
passed = 0

for question, phrase in CASES:
    docs = store.similarity_search(question, k=K, filter={"ticker": "RELIANCE.NS"})
    rank = next(
        (i for i, d in enumerate(docs, 1) if phrase in " ".join(d.page_content.split())),
        None,
    )
    ok = rank is not None
    passed += ok
    print("PASS" if ok else "FAIL", question, f"(rank {rank})" if ok else "")

print(f"\n{passed}/{len(CASES)} passed")