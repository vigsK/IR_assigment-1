import math
from .utils import tokenize

class Index:
    def __init__(self):
        self.postings = {}     # term -> list of (doc_id, tf)
        self.doc_lengths = {}  # doc_id -> length
        self.idf = {}          # term -> idf
        self.N = 0             # total documents

    def add_document(self, doc_id: str, text: str):
        tokens = tokenize(text)
        freqs = {}
        for t in tokens:
            freqs[t] = freqs.get(t, 0) + 1
        for term, tf in freqs.items():
            self.postings.setdefault(term, []).append((doc_id, tf))
        self.N += 1

    def compute_weights(self):
        """
        Compute IDF and normalize document vectors (lnc).
        """
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log10(self.N / df)

        doc_vectors = {}
        for term, plist in self.postings.items():
            for doc_id, tf in plist:
                w = 1 + math.log10(tf)
                doc_vectors.setdefault(doc_id, {})[term] = w

        for doc_id, vec in doc_vectors.items():
            norm = math.sqrt(sum(v*v for v in vec.values())) or 1.0
            for t in vec:
                vec[t] /= norm
            self.doc_lengths[doc_id] = norm

        return doc_vectors
