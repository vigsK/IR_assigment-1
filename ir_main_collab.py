
"""IR_refactored.ipynb"""


from google.colab import files as gfiles
import os as os_module

try:
    os_module.makedirs('./MyCorpus', exist_ok=True)
    print("Corpus folder created successfully.")
    print("Select files to upload:")
    uploaded_files = gfiles.upload()

    for fname in uploaded_files.keys():
        src = fname
        dst = f'./MyCorpus/{fname}'
        os_module.rename(src, dst)
        print(f"Moved {fname} to ./MyCorpus/")

    print(f"{len(uploaded_files)} files uploaded successfully.")

except Exception as exc:
    print(f"Upload Error: {exc}")

corpus_path = './MyCorpus'



import zipfile as zf

zip_file_path = './MyCorpus/Corpus-20230203T210935Z-001.zip'
extract_folder = './MyCorpus/unzipped/'

os_module.makedirs(extract_folder, exist_ok=True)

with zf.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(extract_folder)
    print("ZIP extraction done!")

print("Files extracted:")
for root_dir, dirs, files in os_module.walk(extract_folder):
    for f in files:
        print(os_module.path.join(root_dir, f))

corpus_path = extract_folder

# ==== Libraries and Preprocessing ====
import math as m
import re as regex
from collections import defaultdict as ddict, Counter as cnt
import nltk as nltk_module
from nltk.corpus import stopwords as sw
from nltk.stem import PorterStemmer as Stemmer

nltk_module.download('stopwords')

stop_words_set = set(sw.words('english'))
stemmer_tool = Stemmer()

# ==== Text Cleaning ====
def clean_text(text_data):
    text_data = text_data.lower()
    text_data = regex.sub(r'[^\w\s]', ' ', text_data)
    text_data = regex.sub(r'\s+', ' ', text_data)
    words = text_data.strip().split()
    processed_words = [stemmer_tool.stem(w) for w in words if w not in stop_words_set]
    return " ".join(processed_words)

# ==== Load Documents ====
def read_documents(folder_path):
    docs = {}
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']

    for root_dir, dirs, files in os_module.walk(folder_path):
        for file_name in files:
            full_path = os_module.path.join(root_dir, file_name)
            doc_id, ext = os_module.path.splitext(file_name)

            if os_module.path.isdir(full_path):
                continue
            if ext.lower() not in ['.txt', '.text', '']:
                continue

            content = None
            for enc in encodings:
                try:
                    with open(full_path, 'r', encoding=enc) as f:
                        content = f.read()
                    break
                except:
                    continue

            if content and content.strip():
                docs[doc_id] = clean_text(content)

    return docs




def compute_idf(docs):
    idf_vals = {}
    doc_freq = ddict(int)
    total_docs = len(docs)

    for txt in docs.values():
        terms = set(txt.split())
        for t in terms:
            doc_freq[t] += 1

    for term, freq in doc_freq.items():
        idf_vals[term] = m.log10(total_docs / freq)

    return idf_vals, doc_freq

def make_doc_vectors(docs):
    vectors = ddict(dict)
    for doc_id, txt in docs.items():
        tf_count = cnt(txt.split())
        for term, f in tf_count.items():
            vectors[doc_id][term] = 1 + m.log10(f)

        norm_factor = m.sqrt(sum(w ** 2 for w in vectors[doc_id].values()))
        if norm_factor > 0:
            for term in vectors[doc_id]:
                vectors[doc_id][term] /= norm_factor

    return vectors



def query_to_vector(query_text, idf_map):
    term_counts = cnt(query_text.split())
    q_vector = {}
    for t, f in term_counts.items():
        if f > 0:
            tf_weight = 1 + m.log10(f)
            q_vector[t] = tf_weight * idf_map.get(t, 0)
    norm_q = m.sqrt(sum(w ** 2 for w in q_vector.values()))
    if norm_q > 0:
        for t in q_vector:
            q_vector[t] /= norm_q
    return q_vector
    

def save_postings(doc_freq_map, docs):
    with open("inverted_postings.txt", "w") as pf:
        for term, freq in doc_freq_map.items():
            pf.write(f"Term: {term}\n")
            pf.write(f"Document Frequency: {freq}\n")
            pf.write("Posting List:\n")
            for doc_id, txt in docs.items():
                term_count = cnt(txt.split())
                if term in term_count:
                    pf.write(f"  ({doc_id}, {term_count[term]})\n")
            pf.write("\n")


def compute_cosine(q_vec, d_vec):
    num = sum(q_vec.get(t,0)*d_vec.get(t,0) for t in q_vec)
    q_norm = m.sqrt(sum(v**2 for v in q_vec.values()))
    d_norm = m.sqrt(sum(v**2 for v in d_vec.values()))
    return num / (q_norm * d_norm) if q_norm and d_norm else 0

def soundex_code(word):
    word = word.upper()
    code = word[0]
    mapping_dict = {"BFPV":"1","CGJKQSXZ":"2","DT":"3","L":"4","MN":"5","R":"6"}

    prev = ""
    for ch in word[1:]:
        digit = next((mapping_dict[k] for k in mapping_dict if ch in k), "0")
        if digit != "0" and digit != prev:
            code += digit
        prev = digit

    return code.ljust(4, "0")[:4]

def match_names(query_terms, names_list):
    matched = []
    name_codes = {n:soundex_code(n) for n in names_list}
    for term in query_terms:
        t_code = soundex_code(term)
        for n, c in name_codes.items():
            if t_code == c:
                matched.append(n)
                break
    return matched

proper_names_list = ["ridhima", "adnan", "alex", "robert"]

def rank_docs(query, doc_vecs, idf_map, vocab):
    query = clean_text(query)
    q_terms = query.split()

    exact_terms = [t for t in q_terms if t in vocab]
    name_terms = match_names(q_terms, proper_names_list)

    all_terms = list(set(exact_terms + name_terms))
    if not all_terms:
        return []

    query_vector = query_to_vector(" ".join(all_terms), idf_map)
    if all(weight==0 for weight in query_vector.values()):
        return []

    scores = []
    for doc_id, d_vec in doc_vecs.items():
        score = compute_cosine(query_vector, d_vec)
        if score > 0:
            scores.append((doc_id, score))

    scores.sort(key=lambda x: (-x[1], x[0]))
    return scores[:10]

def highlight_snippets(doc_txt, query_terms, window=30):
    words = doc_txt.split()
    highlights = []
    query_set = set(query_terms)

    for idx, word in enumerate(words):
        if word in query_set:
            start = max(0, idx-window)
            end = min(len(words), idx+window+1)
            snippet = ["**"+w+"**" if w in query_set else w for w in words[start:end]]
            highlights.append(" ".join(snippet))
    return " ... ".join(highlights[:3])

from nltk.corpus import wordnet as wn
nltk_module.download('wordnet')

def get_syns(word):
    syns = set()
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            s = lemma.name().replace("_"," ").lower()
            if s != word.lower():
                syns.add(s)
    return syns

def expand_query(query_text, max_per_word=3):
    terms = query_text.strip().split()
    expanded = list(terms)
    for t in terms:
        syns = list(get_syns(t))[:max_per_word]
        expanded.extend(syns)
    return list(set(expanded))
