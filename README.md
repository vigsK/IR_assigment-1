<h1 align="center">
  <img src=".github/banner.svg" alt="Information Retrieval System: TF-IDF ranking with Soundex phonetic matching" width="100%">
</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NLTK-0F766E?style=for-the-badge" alt="NLTK">
  <img src="https://img.shields.io/badge/Colab-B45309?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Colab">
</p>

**Name:** Kondra Vignesh  
**Roll Number:** 2310110151 

---

## 💡 Introduction
This project implements a basic **Information Retrieval (IR) system** using Python. The system allows users to upload a corpus of text documents, preprocess them, and perform search queries with ranked results. It includes classical IR techniques such as **TF-IDF weighting**, **cosine similarity**, and **inverted index construction**, along with additional features like **phonetic name matching (Soundex)** and **synonym-based query expansion**.  

The goal of this system is to retrieve the most relevant documents for a given search query and to highlight important matches within those documents.  

---

## 🧩 Features
- Upload and extract text documents in `.txt` or zipped format  
- Preprocess documents (lowercase, punctuation removal, stopwords removal, stemming)  
- Build **TF-IDF vectors** for documents  
- Construct **inverted index** and save postings to `posting.txt`  
- Search with **cosine similarity ranking**  
- Handle proper names using **Soundex phonetic matching**  
- Expand queries with **synonyms** using WordNet  
- Highlight matched query terms in **document snippets**  
- Visualize **top terms by TF-IDF score**  

---

## 🧩 Function Descriptions

### Text Preprocessing
- **preprocess_text(text)**: Cleans text by removing punctuation and stopwords, converts to lowercase, and applies stemming.  

### Document Loading
- **load_documents(corpus_dir)**: Loads all text files from the corpus directory and preprocesses them for further analysis.  

### TF-IDF Calculations
- **calculate_idf(documents)**: Computes document frequency (df) and inverse document frequency (idf) for all terms.  
- **calculate_document_vectors(documents)**: Creates normalized TF vectors for each document using log-based term frequency.  

### Query Handling
- **build_query_vector(query, idf)**: Builds a TF-IDF weighted vector for the search query.  
- **rank_documents(query, doc_vectors, idf, vocabulary)**: Ranks documents based on cosine similarity, exact term matches, and Soundex name matches.  

### Inverted Index
- **write_postings_to_file(df, documents)**: Writes the inverted index, including document frequency and posting list, to `posting.txt`.  

### Similarity and Matching
- **cosine_similarity(query_vector, doc_vector)**: Calculates similarity between a query vector and a document vector.  
- **soundex(word)**: Converts a word into its phonetic Soundex code for approximate matching.  
- **apply_soundex_names(query_terms, name_list)**: Matches query terms with a list of proper names using Soundex.  
- **highlight_matches(doc_text, query_terms, snippet_length=30)**: Highlights matched query terms in a snippet from the document.  

### Query Expansion
- **get_synonyms(word)**: Retrieves synonyms for a word using WordNet.  
- **expand_query_with_synonyms(query, max_synonyms_per_word=3)**: Expands a search query with synonyms to improve recall.  

---

## 🧠 How Soundex Improves Search
Soundex is a **phonetic algorithm** that converts words into codes based on how they sound rather than how they are spelled. This helps the IR system retrieve documents even if **names are misspelled**.  

For example:  
- Searching for **“vignes”** can still match **“vignesh”**.  

This improves search **recall** for proper names in documents and ensures that relevant documents are not missed due to minor spelling errors.  

---

## 📈 Visualization
The system can visualize the **most important terms** in the corpus using **TF-IDF scores**. This helps understand which terms are most significant across documents and can be displayed in a bar chart.  

---

## 💻 Usage
1. Upload your corpus files or a zipped corpus.  
2. Preprocess the documents and build TF-IDF vectors.  
3. Enter a search query in the console.  
4. Retrieve and view **ranked documents** with highlighted query matches.

---

## 💻 Running the local version

```mermaid
flowchart LR
    Q["Query"]:::a --> T["Tokenize"]:::b --> K{"Word in<br/>corpus?"}:::b
    K -- yes --> C["Cosine similarity<br/>lnc.ltc"]:::d
    K -- no --> S["Soundex match"]:::e --> C
    C --> R["Top 10 documents"]:::c
    classDef a fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef b fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef c fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef d fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef e fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
```
The modular version (`main.py`, `index.py`, `retrieval.py`, `soundex.py`, `utils.py`) uses only the Python standard library.

1. Create a `data/` folder next to `main.py` and put your `.txt` documents in it.
2. Change `query` in `main.py` if you want a different search.
3. Run:

```bash
python main.py
```

It prints up to 10 documents ranked by lnc.ltc cosine similarity. Query words missing from the corpus fall back to a Soundex match.

`ir_main_collab.py` is the full Google Colab version, with stemming, synonym expansion, snippets and plots.
