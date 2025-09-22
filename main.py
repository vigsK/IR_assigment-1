import os
from search.index import Index
from search.retrieval import search

# Always resolve path to "data" folder relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Build the index
index = Index()
for fname in os.listdir(DATA_DIR):
    if fname.endswith(".txt"):
        with open(os.path.join(DATA_DIR, fname), "r", encoding="utf-8") as f:
            index.add_document(fname, f.read())

# Precompute weights for documents
doc_vectors = index.compute_weights()

# Example query
if __name__ == "__main__":
    query = "Warwickshire, came from an ancient family"
    results = search(query, index, doc_vectors)

    print("Top results:")
    for doc, score in results:
        print(f"{doc}: {score:.4f}")
