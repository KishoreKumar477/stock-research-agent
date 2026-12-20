from index import get_store

store = get_store()


def flat(text):
    return " ".join(text.split())          # remove line breaks


PHRASE = "next era of entertainment"        # from the Outlook box

# 1. Is the Outlook text in the index at all?
page = store.get(where={"$and": [{"pdf_page": 11}, {"side": "right"}]})
print("chunks on that page:", len(page["documents"]))
print("Outlook text in index:", any(PHRASE in flat(t) for t in page["documents"]))

# 2. Where does it rank for our question?
docs = store.similarity_search(
    "outlook for media business", k=8, filter={"ticker": "RELIANCE.NS"}
)
for rank, d in enumerate(docs, 1):
    print(rank, d.metadata, "| Outlook:", PHRASE in flat(d.page_content))