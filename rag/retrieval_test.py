import os
from rag.index import get_store, INDEX_DIR

K = int(os.environ.get("K", "5"))
TICKER = "RELIANCE.NS"

# (search question, phrase that must appear, group)  group = "tune" or "held"
CASES = [
    # outlook / text questions
    ("outlook for oil and gas", "6% to 15% by 2030", "tune"),
    ("outlook for media business", "next era of entertainment", "tune"),
    ("oil and gas strategic objective", "resilient growth", "tune"),
    ("KG D6 infill wells planned", "four infill wells", "tune"),
    # exact figures, media page
    ("oil and gas EBITDA change", "10.1%", "tune"),
    ("EBITDA of the media and entertainment segment", "5,842", "tune"),
    ("digital advertising growth in Indian media", "94,700", "tune"),
    ("connected TV households in India", "68 million", "tune"),
    ("JioHotstar monthly active users", "451 million", "tune"),
    ("Network18 TV viewership share", "14.1%", "tune"),
    # exact figures, oil and gas page
    ("oil and gas revenue FY 2025-26", "23,861", "tune"),
    ("oil and gas EBITDA margin", "79.8%", "tune"),
    ("KG D6 gas price realisation", "9.81", "tune"),
    ("coal bed methane average output", "0.88 MMSCMD", "tune"),
    ("Reliance Gas Pipeline Limited length", "304-km", "tune"),
    ("global oil demand increase in 2025", "800 kb/d", "tune"),
    # exact figures, group financials
    ("Reliance consolidated revenue FY 2025-26", "11,75,919", "tune"),
    ("Reliance consolidated net profit FY 2025-26", "95,754", "tune"),
    ("Digital Services EBITDA", "76,560", "tune"),
    ("Reliance Retail EBITDA", "27,034", "tune"),
    ("O2C EBITDA", "60,546", "tune"),
    ("number of Reliance Retail stores", "20,160", "tune"),
    ("renewable energy capacity target by 2030", "100 GW", "tune"),
    # held back: check only at the end
    ("Reliance Retail registered customers", "387 million", "held"),
    ("O2C production meant for sale", "70.9 MMT", "held"),
    ("Dhurandhar box office", "Dhurandhar", "held"),
    ("Reliance workforce size", "4,19,911", "held"),
    ("Reliance CSR spend", "2,248 crore", "held"),
]

store = get_store()


MODE = os.environ.get("MODE", "vector")

if MODE == "hybrid":
    from rag.hybrid import HybridSearch
    hybrid = HybridSearch(TICKER)

    def search(question):
        return hybrid.search(question, k=K)
else:
    def search(question):
        return store.similarity_search(question, k=K, filter={"ticker": TICKER})


def flat(text):
    return " ".join(text.split())


print("index:", INDEX_DIR, "| mode:", MODE, "| K =", K)

scores = {"tune": [0, 0], "held": [0, 0]}

for question, phrase, group in CASES:
    docs = search(question)
    rank = next((i for i, d in enumerate(docs, 1) if phrase in flat(d.page_content)), None)
    ok = rank is not None
    scores[group][0] += ok
    scores[group][1] += 1
    if group == "tune":
        print("PASS" if ok else "FAIL", question, f"(rank {rank})" if ok else "")

print()
for group, (passed, total) in scores.items():
    print(f"{group}: {passed}/{total}")