from index import get_store

# (search question, phrase taken from the answers you pasted)
CANDIDATES = [
    ("Reliance consolidated revenue FY 2025-26", "11,75,919"),
    ("Reliance consolidated net profit FY 2025-26", "95,754"),
    ("Digital Services EBITDA", "76,560"),
    ("Reliance Retail EBITDA", "27,034"),
    ("O2C EBITDA", "60,546"),
    ("number of Reliance Retail stores", "20,160"),
    ("Reliance Retail registered customers", "387 million"),
    ("O2C production meant for sale", "70.9 MMT"),
    ("Dhurandhar box office", "Dhurandhar"),
    ("Reliance clean energy commitment", "75,000 crore"),
    ("renewable energy capacity target by 2030", "100 GW"),
    ("Reliance workforce size", "4,19,911"),
    ("Reliance CSR spend", "2,248 crore"),
]

data = get_store().get()
docs = [(" ".join(t.split()), m) for t, m in zip(data["documents"], data["metadatas"])]

for question, phrase in CANDIDATES:
    pages = sorted({(m["pdf_page"], m["side"]) for t, m in docs
                    if m["ticker"] == "RELIANCE.NS" and phrase in t})
    if pages:
        print("FOUND    ", phrase, "->", ", ".join(f"{p} {s}" for p, s in pages[:4]))
    else:
        print("NOT FOUND", phrase)
