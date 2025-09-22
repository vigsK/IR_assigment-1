import math
from .soundex import soundex
from .utils import tokenize

def search(query, index, doc_vectors):
    """
    Ranked retrieval with lnc.ltc cosine similarity.
    """
    tokens = tokenize(query)

    corrected = []
    for t in tokens:
        if t in index.idf:
            corrected.append(t)
        else:
            code = soundex(t)
            matches = [w for w in index.idf if soundex(w) == code]
            if matches:
                corrected.append(matches[0])

    q_tf = {}
    for t in corrected:
        q_tf[t] = q_tf.get(t, 0) + 1

    q_vec = {}
    for t, freq in q_tf.items():
        if t in index.idf:
            w = (1 + math.log10(freq)) * index.idf[t]
            q_vec[t] = w

    norm = math.sqrt(sum(v*v for v in q_vec.values())) or 1.0
    for t in q_vec:
        q_vec[t] /= norm

    scores = []
    for doc_id, d_vec in doc_vectors.items():
        score = sum(q_vec.get(t, 0) * d_vec.get(t, 0) for t in q_vec)
        if score > 0:
            scores.append((doc_id, score))

    scores.sort(key=lambda x: (-x[1], x[0]))
    return scores[:10]
