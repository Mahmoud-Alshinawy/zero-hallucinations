"""
rag.py - from documents to a searchable index.

    documents  ->  chunks  ->  embeddings  ->  index  ->  search_docs()

search_docs() returns a list of {"id", "text", "source", "chunk", "score"}, best first.
answer.py and tools.py use it.

    import rag
    for hit in rag.search_docs("What is the minimum high school GPA?", k=3):
        print(round(hit["score"], 2), hit["source"], hit["chunk"], hit["text"][:80])
"""
import glob
import os
import re
from pathlib import Path

import numpy as np

import config

try:
    import chromadb  # ChromaDB: a vector database
except ImportError:  # no chromadb on this computer: plain numpy below does the same job
    chromadb = None

_embedders = {}  # embedding models we already loaded, by name
_index = None    # the index get_index() built last


# ---------------------------------------------------------------- load
def read_file(path):
    """Return the text of one file, or None if this kind of file cannot be read.

    path: a str or Path. Returns: str, or None.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    
    if suffix in ('.md', '.txt'):
        with open(path, encoding="utf-8") as f:
            return f.read()
    elif suffix == '.pdf':
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix in (".html", ".htm"):
        import html
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        text = re.sub(r"<(script|style).*?</\1>", " ", raw, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        return html.unescape(re.sub(r"\s+", " ", text)).strip()
    else:
        return None


def load_documents(folder=None):
    """Read every document in a folder.

    folder: a folder path, or None for config.CORPUS_DIR. The documents are directly
    in this folder (there is no docs/ subfolder).
    Returns: a list of dicts, one per readable file, in file-name order:
        [{"source": "KSU_admission_criteria.txt", "text": "Source: https://... The applicant must ..."}, ...]
    "source" is the file name only (os.path.basename), never a full path.
    """
    folder = Path(folder or config.CORPUS_DIR)
    docs = []
    skipped = []
    
    for path_str in sorted(glob.glob(str(folder / "*"))):
        text = read_file(path_str)
        if text is None:
            skipped.append(os.path.basename(path_str))
        else:
            docs.append({"source": os.path.basename(path_str), "text": text})
    
    print(f"Loaded {len(docs)} documents from {folder}")
    if skipped:
        print("Skipped:", "\n  ".join([""] + skipped))
    
    return docs


# ---------------------------------------------------------------- chunk
def chunk_text(text, chunk_size=None, overlap=None):
    """Cut a text into chunks of `chunk_size` words. Neighbouring chunks share `overlap` words.

    chunk_size: words per chunk (None = config.CHUNK_SIZE). overlap: shared words (None = config.CHUNK_OVERLAP).
    Returns: a list of str, each chunk being its words joined with one space. Empty text gives [].

    chunk_text("one two three four five six seven eight nine ten", 4, 1)
    -> ['one two three four', 'four five six seven', 'seven eight nine ten']
    """
    if chunk_size is None:
        chunk_size = config.CHUNK_SIZE
    if overlap is None:
        overlap = config.CHUNK_OVERLAP
    
    if overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    
    words = text.split()
    if not words:
        return []
    
    step = chunk_size - overlap
    chunks = []
    
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    
    return chunks


def make_chunks(documents):
    """Chunk every document. Each chunk remembers where it came from.

    documents: the list from load_documents().
    Returns: a list of dicts, numbered from 0 inside each document:
        {"id": "KSU_admission_criteria.txt#0", "source": "KSU_admission_criteria.txt",
         "chunk": 0, "text": "..."}
    The id MUST be exactly f"{source}#{number}" with a plain integer: the citation code only accepts ids
    like "file.txt#3" (never "file.txt#3-1").
    """
    chunks = []
    
    for doc in documents:
        if config.CHUNK_BY_SECTION:
            pieces = chunk_by_section(doc)
        else:
            pieces = chunk_text(doc["text"])
        
        for number, text in enumerate(pieces):
            chunk = {
                "id": f"{doc['source']}#{number}",
                "source": doc["source"],
                "chunk": number,
                "text": text
            }
            chunks.append(chunk)
    
    return chunks


# ---------------------------------------------------------------- embed
def embed(texts):
    """Turn texts into meaning-vectors: a numpy array with one row per text, dtype float32,
    each row of length 1 (normalized), so a dot product of two rows is their cosine similarity.

    texts: a list of str. Returns: np.ndarray of shape (len(texts), 384) for all-MiniLM-L6-v2.
    """
    name = config.EMBEDDING_MODEL
    if name not in _embedders:
        from huggingface_hub.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        from sentence_transformers import SentenceTransformer
        _embedders[name] = SentenceTransformer(name)
    
    model = _embedders[name]
    vectors = model.encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")


def similarity(text_a, text_b):
    """Cosine similarity of two texts: about 1 = same meaning, about 0 = unrelated."""
    a, b = embed([text_a, text_b])
    return float(a @ b)


def keyword_search(query, chunks, k=3):
    """The old way, to compare: count the words a chunk shares with the query.
    It has no idea that "quit" means "withdraw"."""
    query_words = set(re.findall(r"\w+", query.lower()))
    scored = []
    for chunk in chunks:
        shared = query_words & set(re.findall(r"\w+", chunk["text"].lower()))
        scored.append({**chunk, "score": len(shared), "shared": sorted(shared)})
    return sorted(scored, key=lambda hit: -hit["score"])[:k]


# ---------------------------------------------------------------- index & search
def numpy_search(query, chunks, vectors, k=3):
    """Search by hand: compare the query with every chunk, sort, keep the top k.

    chunks: the list from make_chunks(). vectors: embed([chunk["text"] for chunk in chunks]).
    Returns: the k best chunks, best first, each a copy of the chunk dict plus "score" (a Python float):
        [{**chunk, "score": 0.71}, ...]
    """
    query_vector = embed([query])[0]
    scores = vectors @ query_vector
    best = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


class NumpyCollection:
    """The same job as a Chroma collection, in plain numpy. Used only when chromadb is missing."""

    def add(self, ids, embeddings, documents, metadatas):
        self.ids, self.documents, self.metadatas = ids, documents, metadatas
        self.vectors = np.asarray(embeddings, dtype="float32")

    def count(self):
        return len(self.ids)

    def query(self, query_embeddings, n_results, where=None):
        rows = [i for i, meta in enumerate(self.metadatas)
                if not where or all(meta.get(key) == value for key, value in where.items())]
        distances = 1 - self.vectors[rows] @ np.asarray(query_embeddings[0], dtype="float32")
        best = [rows[i] for i in np.argsort(distances)[:n_results]]
        return {"ids": [[self.ids[i] for i in best]],
                "documents": [[self.documents[i] for i in best]],
                "metadatas": [[self.metadatas[i] for i in best]],
                "distances": [sorted(distances)[:n_results]]}


def new_collection():
    """An empty collection that measures cosine distance (ChromaDB, or numpy when it is missing).
    The index lives in memory; chromadb.PersistentClient(path="index") would save it to disk."""
    if chromadb is None:
        print("chromadb is not installed: using plain numpy search instead (same results)")
        return NumpyCollection()
    client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    try:
        client.delete_collection("docs")  # start empty, also when we rebuild
    except Exception:
        pass
    # embedding_function=None: we give Chroma our own vectors (from embed())
    return client.create_collection("docs", metadata={"hnsw:space": "cosine"}, embedding_function=None)


def build_index(chunks):
    """Embed every chunk and store it in a vector database (ChromaDB, or the numpy fallback).

    chunks: the list from make_chunks().
    Returns: a dict with exactly these keys (get_index() and search_docs() rely on them):
        {"collection": <the collection>, "chunks": chunks, "vectors": <the embed() array>,
         "settings": _settings()}
    """
    vectors = embed([chunk["text"] for chunk in chunks])
    collection = new_collection()
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        embeddings=vectors.tolist(),
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[{"source": chunk["source"], "chunk": chunk["chunk"]} for chunk in chunks]
    )
    print(f"Indexed {len(chunks)} chunks (CHUNK_SIZE={config.CHUNK_SIZE} words, "
          f"CHUNK_OVERLAP={config.CHUNK_OVERLAP}, CHUNK_BY_SECTION={config.CHUNK_BY_SECTION})")
    return {
        "collection": collection,
        "chunks": chunks,
        "vectors": vectors,
        "settings": _settings()
    }


def search_docs(query, k=None, index=None):
    """Find the k chunks closest in meaning to the query, best first.

    k: how many (None = config.TOP_K). index: the dict from build_index() (None = get_index()).
    Returns: a list of dicts with exactly these keys, highest score first:
        [{"id": "x.txt#3", "text": "...", "source": "x.txt", "chunk": 3, "score": 0.68}, ...]
    "score" is a Python float, 1 - distance (higher = closer in meaning). "chunk" is an int.
    """
    k = k or config.TOP_K
    index = index or get_index()
    
    if index["settings"] != _settings():
        print("Warning: config settings changed since index was built (CHUNK_SIZE, CHUNK_OVERLAP, etc.)")
    
    found = index["collection"].query(
        query_embeddings=embed([query]).tolist(),
        n_results=min(k, index["collection"].count())
    )
    
    results = []
    for chunk_id, text, meta, distance in zip(
        found["ids"][0],
        found["documents"][0],
        found["metadatas"][0],
        found["distances"][0]
    ):
        results.append({
            "id": chunk_id,
            "text": text,
            "source": meta["source"],
            "chunk": int(meta["chunk"]),
            "score": 1 - float(distance)
        })
    
    return results


# ---------------------------------------------------------------- The fix: chunk by section
HEADING = re.compile(r"^\s*(?:#{1,6}\s+(.+?)|=+\s*(.+?)\s*=+)\s*$")  # "## Refunds" or "== Refunds =="


def split_sections(text):
    """Split a text at its headings (lines that match HEADING, e.g. "## Refunds" or "== Refunds ==").

    Returns: a list of (heading, body) tuples in order. heading is the heading text without the "#" or "="
    marks, stripped; text before the first heading gets heading None. Sections whose body is empty or only
    whitespace are left out.
        split_sections("intro\n## A\nfirst\n## B\nsecond") -> [(None, "intro"), ("A", "first"), ("B", "second")]
    """
    sections = []
    heading, lines = None, []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            sections.append((heading, "\n".join(lines)))
            heading = (match.group(1) or match.group(2)).strip()
            lines = []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines)))
    return [(h, body) for h, body in sections if body.strip()]


def chunk_by_section(doc):
    """One chunk per section, each starting with its address (label), for CHUNK_BY_SECTION = True.

    doc: one dict from load_documents().
    Returns: a list of str (NOT dicts: make_chunks() adds the id, source and chunk number), e.g.
        ["Ksu admission criteria > Admission requirements: The applicant must hold a high school ...", ...]
    """
    title = Path(doc["source"]).stem.replace("_", " ").capitalize()
    pieces = []
    for heading, body in split_sections(doc["text"]):
        label = f"{title} > {heading}" if heading else title
        for piece in chunk_text(body):
            pieces.append(f"{label}: {piece}")
    return pieces


# ---------------------------------------------------------------- one shared index
def _settings():
    return (config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.CHUNK_BY_SECTION,
            config.EMBEDDING_MODEL, str(config.CORPUS_DIR))


def build_store(documents=None):
    """Load, chunk, embed and index the whole corpus in one call."""
    documents = load_documents() if documents is None else documents
    return build_index(make_chunks(documents))


def get_index(rebuild=False):
    """The index of the corpus in config.py: built the first time, then reused.
    It is rebuilt automatically when you change CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_BY_SECTION,
    EMBEDDING_MODEL or CORPUS_DIR, and when you ask for it with rebuild=True."""
    global _index
    if rebuild or _index is None or _index["settings"] != _settings():
        _index = build_store()
    return _index


# Name used by tools.py, agent.py and the chat server.
get_store = get_index


def search(store, query, k=None):
    """search_docs() on a given index."""
    return search_docs(query, k, index=store)
