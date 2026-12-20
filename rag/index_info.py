from rag.index import get_store, INDEX_DIR

store = get_store()
lengths = [len(t) for t in store.get()["documents"]]

print("index folder:", INDEX_DIR)
print("chunks:", len(lengths), "| longest chunk:", max(lengths))