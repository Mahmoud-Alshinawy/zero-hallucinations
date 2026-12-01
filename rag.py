"""
rag.py - from documents to a searchable index.

    documents  ->  chunks (with a university header)  ->  embeddings  ->  index  ->  search_docs()

search_docs() returns a list of {"id", "text", "source", "chunk", "university", "url", "score"},
best first. answer.py and tools.py use it.

    import rag
    for hit in rag.search_docs("What is the minimum high school GPA?", university="KSU"):
        print(round(hit["score"], 2), hit["id"], hit["text"][:80])
"""
import glob
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

import config
import universities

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


def split_source_line(text):
    """'Source: <url>\\n...' -> (url, rest). A text without that first line gives (None, text)."""
    first, _, rest = text.partition("\n")
    if first.startswith("Source:"):
        return first.split()[1], rest
    return None, text


def load_documents(folder=None):
    """Read every document in a folder (None = config.CORPUS_DIR), in file-name order.

    Returns: [{"source": "KSU_admission_criteria.txt", "university": "KSU", "url": "https://...",
               "text": "The applicant must ..."}, ...]
    The "Source: <url>" first line is moved into "url", so it is stored, not searched.
    """
    folder = Path(folder or config.CORPUS_DIR)
    docs = []
    skipped = []

    for path_str in sorted(glob.glob(str(folder / "*"))):
        text = read_file(path_str)
        if text is None:
            skipped.append(os.path.basename(path_str))
            continue
        source = os.path.basename(path_str)
        url, text = split_source_line(text)
        docs.append({"source": source, "university": universities.prefix_of(source),
                     "url": url or "", "text": text})

    print(f"Loaded {len(docs)} documents from {folder}")
    if skipped:
        print("Skipped:", "\n  ".join([""] + skipped))

    return docs


# ---------------------------------------------------------------- chunk
HEADING_MAX_WORDS = 6   # a heading is a short line...
HEADING_NEXT_WORDS = 6  # ...followed by a line at least this long (so a list of short lines has no headings)
SENTENCE_END = re.compile(r"[.,;:،؛]$")


def is_heading(words, next_words):
    """A short line without closing punctuation, directly before a longer line ("Steps", "Requirements")."""
    return (0 < len(words) <= HEADING_MAX_WORDS and len(next_words) >= HEADING_NEXT_WORDS
            and not SENTENCE_END.search(words[-1]) and any(c.isalpha() for c in "".join(words)))


def chunk_text(text, chunk_size=None, overlap=None):
    """Cut a text into chunks of at most `chunk_size` words, keeping lines whole.

    - Lines are packed whole; a line longer than chunk_size - overlap is cut into word pieces.
    - Neighbouring chunks share up to `overlap` words: the last whole lines that fit, else the last words.
    - A chunk that starts in the middle of a section gets "<heading>:" in front (inside chunk_size;
      left out when there is no room), so "Steps" stays attached to the steps that follow it.
      A heading ends at the next blank line (page break): PDF layout can put a title after its text.
    chunk_size: None = config.CHUNK_SIZE. overlap: None = config.CHUNK_OVERLAP.
    Returns: a list of str, words joined with one space. Empty text gives [].

    chunk_text("Steps\\none two three four five six\\nseven eight", 8, 0)
    -> ['Steps one two three four five six', 'Steps: seven eight']
    """
    size = config.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be smaller than the chunk size ({size})")

    lines = [line.split() for line in text.splitlines()]  # [] = a blank line (page or paragraph break)
    piece = size - overlap  # a piece plus the overlap always fits in one chunk
    units = []              # (words, heading in force, is the heading line itself)
    heading = None
    for i, words in enumerate(lines):
        if not words:
            heading = None  # a heading never runs past a page/paragraph break
            continue
        is_head = is_heading(words, lines[i + 1] if i + 1 < len(lines) else [])
        if is_head:
            heading = " ".join(words)
        for start in range(0, len(words), piece):
            units.append((words[start:start + piece], heading, is_head))

    chunks, carry, i = [], [], 0
    while i < len(units):
        _, head, is_head = units[i]
        prefix = [] if (head is None or is_head) else (head + ":").split()
        if " ".join(carry).startswith(head or "\0"):
            prefix = []  # the overlap already starts with the heading line
        if len(prefix) + len(carry) + len(units[i][0]) > size:
            prefix = []  # no room for the heading
        body, first = list(carry), i
        while i < len(units) and len(prefix) + len(body) + len(units[i][0]) <= size:
            body += units[i][0]
            i += 1
        chunks.append(" ".join(prefix + body))
        carry = []
        for words, _, _ in reversed(units[first:i]):  # whole trailing lines that fit in the overlap
            if len(carry) + len(words) > overlap:
                break
            carry = words + carry
        if not carry and overlap:
            carry = units[i - 1][0][-overlap:]
    return chunks


def make_chunks(documents):
    """Chunk every document. Each chunk starts with its university's header and remembers where it
    came from. The header counts INSIDE config.CHUNK_SIZE, so a chunk never grows past it.

    Returns: a list of dicts, numbered from 0 inside each document:
        {"id": "KSU_admission_criteria.txt#0", "source": "KSU_admission_criteria.txt", "chunk": 0,
         "university": "KSU", "url": "https://...",
         "text": "King Saud University (KSU) جامعة الملك سعود admission: The applicant must ..."}
    The id MUST be exactly f"{source}#{number}" with a plain integer: the citation code only accepts ids
    like "file.txt#3" (never "file.txt#3-1").
    """
    table = universities.load()
    chunks = []

    for doc in documents:
        header = universities.header(doc["university"], table, source=doc["source"])
        body_size = config.CHUNK_SIZE - len(header.split())
        if body_size <= config.CHUNK_OVERLAP:
            raise ValueError(f"CHUNK_SIZE {config.CHUNK_SIZE} leaves only {body_size} words after the "
                             f"{doc['university']} header; it must leave more than CHUNK_OVERLAP")
        # Two blank lines mark a curated passage boundary with no overlap across it.
        bodies = (body for passage in doc["text"].split("\n\n\n")
                  for body in chunk_text(passage, body_size, config.CHUNK_OVERLAP))
        for number, body in enumerate(bodies):
            chunks.append({
                "id": f"{doc['source']}#{number}",
                "source": doc["source"],
                "chunk": number,
                "university": doc["university"],
                "url": doc["url"],
                "text": f"{header} {body}" if header else body,
            })

    return chunks


# ---------------------------------------------------------------- embed
def embedder():
    """The sentence-transformers model named in config.EMBEDDING_MODEL (loaded once)."""
    name = config.EMBEDDING_MODEL
    if name not in _embedders:
        from huggingface_hub.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        from sentence_transformers import SentenceTransformer
        _embedders[name] = SentenceTransformer(name)
    return _embedders[name]


def embed(texts):
    """Turn texts into meaning-vectors: a float32 numpy array, one normalized row per text,
    so a dot product of two rows is their cosine similarity."""
    vectors = embedder().encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")


def check_chunk_tokens(chunks, limit=None):
    """Count each chunk's tokens with the embedding model's own tokenizer. The model ignores everything
    after `limit` tokens (None = config.MAX_CHUNK_TOKENS), so a longer chunk is only partly searched.
    Prints a report and returns the offenders: [(chunk id, tokens), ...]."""
    limit = limit or config.MAX_CHUNK_TOKENS
    tokenizer = embedder().tokenizer
    counts = [(chunk["id"], len(tokenizer(chunk["text"])["input_ids"])) for chunk in chunks]
    over = [(chunk_id, n) for chunk_id, n in counts if n > limit]
    longest = max((n for _, n in counts), default=0)
    print(f"Token check: {len(over)} of {len(chunks)} chunks over {limit} tokens (longest {longest})")
    for chunk_id, n in over:
        print(f"  WARNING {chunk_id}: {n} tokens")
    return over


# ---------------------------------------------------------------- index & search
class NumpyCollection:
    """The same job as a Chroma collection, in plain numpy. Used only when chromadb is missing.
    `where` supports {"key": value} and {"key": {"$in": [values]}}."""

    def add(self, ids, embeddings, documents, metadatas):
        self.ids, self.documents, self.metadatas = ids, documents, metadatas
        self.vectors = np.asarray(embeddings, dtype="float32")

    def count(self):
        return len(self.ids)

    @staticmethod
    def _matches(meta, where):
        for key, wanted in (where or {}).items():
            if isinstance(wanted, dict) and "$in" in wanted:
                if meta.get(key) not in wanted["$in"]:
                    return False
            elif meta.get(key) != wanted:
                return False
        return True

    def query(self, query_embeddings, n_results, where=None):
        rows = [i for i, meta in enumerate(self.metadatas) if self._matches(meta, where)]
        distances = 1 - self.vectors[rows] @ np.asarray(query_embeddings[0], dtype="float32")
        order = np.argsort(distances)[:n_results]
        best = [rows[i] for i in order]
        return {"ids": [[self.ids[i] for i in best]],
                "documents": [[self.documents[i] for i in best]],
                "metadatas": [[self.metadatas[i] for i in best]],
                "distances": [[float(distances[i]) for i in order]]}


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
    """Embed every chunk, store it in a vector database, and check its token length.

    Returns: {"collection", "chunks", "vectors", "settings", "over_limit": [(id, tokens), ...]}
    """
    vectors = embed([chunk["text"] for chunk in chunks])
    collection = new_collection()
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        embeddings=vectors.tolist(),
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[{"source": chunk["source"], "chunk": chunk["chunk"],
                    "university": chunk["university"], "url": chunk["url"]} for chunk in chunks],
    )
    print(f"Indexed {len(chunks)} chunks (CHUNK_SIZE={config.CHUNK_SIZE} words incl. header, "
          f"CHUNK_OVERLAP={config.CHUNK_OVERLAP})")
    over = check_chunk_tokens(chunks)
    return {"collection": collection, "chunks": chunks, "vectors": vectors, "bm25": bm25_index(chunks),
            "settings": _settings(), "over_limit": over, "query_names": _query_names()}


# ---------------------------------------------------------------- keyword search (BM25)
# The embedding model is weak on exact tokens: numbers ("1350", "65"), test names ("STEP"), one-word
# queries. BM25 counts matching words, so a hybrid score fixes those without a new library.
# hybrid = (1 - BM25_WEIGHT) * vector + BM25_WEIGHT * bm25. 0 leaves the keyword term off.
# Off for now: on eval/retrieval_questions.csv at 50/10, 0.3 lost hit@4 0.86 -> 0.76 (results/hybrid.csv),
# but it is what ranks one-word queries like "STEP" first (check_search 5b).
BM25_WEIGHT = 0.0
BM25_K1, BM25_B = 1.5, 0.75
ARABIC_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})
ARABIC_PREFIX = re.compile(r"^(?:وال|بال|فال|كال|لل|ال)(?=\w{3,})")


# question words and glue: they match FAQ-style chunks ("Do I need ...") instead of the rule itself
STOPWORDS = set("""
a an the is are was be been do does did i my me you your we our can could will would should must may to of in
on at for from with by and or not no if as it its this that these those what which who whom when where why how
many much there their they he she his her have has had am about into than then so also any all
ما ماذا هل هي هو هم في من على الى إلى عن مع او أو و ثم كم كيف متى اين أين لماذا التي الذي الذين هذا هذه ذلك تلك
ان أن إن لا لم لن قد كل اي أي بعد قبل عند يمكن يمكنني
""".translate(ARABIC_FOLD).split())


def keywords(text):
    """Lowercased words for BM25, without stopwords. Arabic: alef/ta marbuta/ya folded, the article "ال"
    (+ و/ب/ف/ك/ل) cut."""
    words = re.findall(r"\w+", text.lower().translate(ARABIC_FOLD))
    return [ARABIC_PREFIX.sub("", word) for word in words if word not in STOPWORDS]


def _body(chunk):
    """The chunk text without its university header: the header is the same in every chunk of a university,
    so its words would only add noise to keyword matching (the filter already handles universities)."""
    header = universities.header(chunk["university"], source=chunk["source"])
    return chunk["text"][len(header):] if header and chunk["text"].startswith(header) else chunk["text"]


def bm25_index(chunks):
    """Per-chunk word counts and document frequencies for bm25_scores()."""
    counts = []
    df = {}
    for chunk in chunks:
        words = keywords(_body(chunk))
        count = {}
        for word in words:
            count[word] = count.get(word, 0) + 1
        counts.append((count, len(words)))
        for word in count:
            df[word] = df.get(word, 0) + 1
    n = len(chunks)
    idf = {word: float(np.log(1 + (n - d + 0.5) / (d + 0.5))) for word, d in df.items()}
    avg_len = sum(length for _, length in counts) / max(n, 1)
    return {"counts": counts, "idf": idf, "avg_len": avg_len}


def bm25_scores(query, bm25):
    """Keyword score of every chunk for the query, 0..1, as a numpy array.

    BM25 divided by the query's own ceiling (the sum of its words' idf: what a chunk of average length
    holding every query word once would score). A query word that is not in the corpus counts with the
    highest idf, so a weak match stays a weak score (an English question against an Arabic chunk that only
    shares "STEP" gets a small boost, not the full weight)."""
    words = set(keywords(query))
    if not words:
        return np.zeros(len(bm25["counts"]), dtype="float32")
    rarest = max(bm25["idf"].values(), default=1.0)
    ceiling = sum(bm25["idf"].get(word, rarest) for word in words)
    scores = np.zeros(len(bm25["counts"]), dtype="float32")
    for row, (count, length) in enumerate(bm25["counts"]):
        for word in words & count.keys():
            tf = count[word]
            norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * length / bm25["avg_len"])
            scores[row] += bm25["idf"][word] * tf * (BM25_K1 + 1) / norm
    return np.minimum(scores / ceiling, 1.0)


def university_filter(university, include_general=True):
    """The Chroma `where` for one university.
        None                          -> None (no filter)
        "ksu"                         -> {"university": {"$in": ["KSU", "GENERAL"]}}
        "ksu", include_general=False  -> {"university": "KSU"}
        "GENERAL"                     -> {"university": "GENERAL"} (only the rules for all universities)
    A prefix that is not in universities.csv (and is not GENERAL) raises ValueError."""
    if university is None:
        return None
    prefix = university.strip().upper()
    if prefix == universities.GENERAL:
        return {"university": universities.GENERAL}
    known = universities.load()
    if prefix not in known:
        raise ValueError(f"unknown university {university!r}; use one of: {', '.join(known)}")
    if not include_general:
        return {"university": prefix}
    return {"university": {"$in": [prefix, universities.GENERAL]}}


def strip_university_names(query, prefix):
    """Remove one university's names and aliases (universities.csv) from a query.

    With a university filter on, every chunk of that university starts with the same header holding its
    name, so the name in the query matches all of them equally and drowns the words that matter:
    "STEP جامعة الملك عبدالعزيز" ranked the KAU STEP chunk 13th. An Arabic name also takes a glued
    prefix letter with it (بجامعة -> gone). If nothing is left, the query is returned unchanged.
    """
    table = universities.load()
    if prefix not in table:
        return query
    names = sorted(universities._names(table[prefix]), key=len, reverse=True)  # longest first
    stripped = query
    for name in names:
        if re.search(r"[A-Za-z]", name):
            stripped = universities._pattern(name).sub(" ", stripped)
        else:
            stripped = re.sub(rf"(?:[وفبلك]{{1,2}})?{re.escape(name)}", " ", stripped)
    stripped = " ".join(stripped.split())
    return stripped if re.search(r"\w", stripped) else query


# Explicit source names carry scope even when the caller does not select a university. All sources
# remain eligible. Archived guidance has a smaller priority for questions without a named scope or year.
NAMED_SCOPE_BONUS = 0.18
OLDER_CYCLE_PENALTY = 0.12
QUBOOL_QUERY = re.compile(
    r"\b(?:qubool|unified admission platform)\b|القبول الموحد|منصة قبول", re.IGNORECASE
)
HISTORICAL_QUERY = re.compile(
    r"\b(?:14\d{2}|20\d{2}|older|historical|previous|last year)\b|العام السابق|العام الماضي",
    re.IGNORECASE,
)
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _query_names():
    """Include unambiguous three-word Arabic abbreviations used in questions."""
    table = universities.load()
    shortened = {prefix: " ".join(row["name_ar"].split()[:3]) for prefix, row in table.items()}
    counts = Counter(shortened.values())
    for prefix, short in shortened.items():
        row = table[prefix]
        if short != row["name_ar"] and len(short.split()) == 3 and counts[short] == 1:
            row["aliases"].append(short)
    return table


def _scope_adjustments(query, chunks, names):
    """Soft source preference for unfiltered search."""
    named = set(universities.mentioned(query, names))
    if not named and QUBOOL_QUERY.search(query):
        named.add(universities.GENERAL)
    dates_requested = bool(HISTORICAL_QUERY.search(query.translate(ARABIC_DIGITS)))
    adjustments = np.zeros(len(chunks), dtype="float32")
    for i, chunk in enumerate(chunks):
        if chunk["university"] in named:
            adjustments[i] = NAMED_SCOPE_BONUS
        elif not dates_requested and "admission (older cycle " in universities.FILE_HEADERS.get(chunk["source"], ""):
            adjustments[i] = -OLDER_CYCLE_PENALTY
    return adjustments


def search_docs(query, k=None, index=None, university=None, include_general=True):
    """Find the k chunks closest in meaning to the query, best first.

    k: how many (None = config.TOP_K). index: the dict from build_index() (None = get_index()).
    university: a prefix from universities.csv; only that university's chunks count, plus the GENERAL ones
    unless include_general=False. university="GENERAL" searches only the GENERAL documents.
    Returns: [{"id", "text", "source", "chunk", "university", "url", "score", "hybrid"}, ...], best first.
    "score" is cosine similarity, used with config.MIN_SCORE. "hybrid" adds any BM25 contribution.
    Unfiltered ranking also prefers the scope named in the question and downranks older-cycle sources
    when the question names neither that university nor a year.
    Fewer than k results can come back when the filter leaves fewer chunks.
    With a university filter, that university's names are removed from the query first
    (strip_university_names): the filter already does their job.
    """
    k = k or config.TOP_K
    where = university_filter(university, include_general)  # before get_index(): fails fast
    if university is not None:
        query = strip_university_names(query, university.strip().upper())
    index = index or get_index()

    if index["settings"] != _settings():
        print("Warning: config settings changed since index was built (CHUNK_SIZE, CHUNK_OVERLAP, etc.)")

    if BM25_WEIGHT or where is None:
        return _ranked_search(query, k, index, where)

    collection = index["collection"]
    query_args = {"query_embeddings": embed([query]).tolist(), "n_results": min(k, collection.count())}
    if where:
        query_args["where"] = where
    found = collection.query(**query_args)

    results = []
    for chunk_id, text, meta, distance in zip(
        found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0]
    ):
        results.append({
            "id": chunk_id,
            "text": text,
            "source": meta["source"],
            "chunk": int(meta["chunk"]),
            "university": meta["university"],
            "url": meta["url"],
            "score": 1 - float(distance),
            "hybrid": 1 - float(distance),
        })

    return results


def _ranked_search(query, k, index, where):
    """Rank every eligible vector, with optional keyword and source scope preferences."""
    chunks = index["chunks"]
    allowed = np.array([NumpyCollection._matches(chunk, where) for chunk in chunks])
    if not allowed.any():
        return []
    vector = index["vectors"] @ embed([query])[0]
    hybrid = vector
    if BM25_WEIGHT:
        keyword = bm25_scores(query, index["bm25"])
        hybrid = (1 - BM25_WEIGHT) * vector + BM25_WEIGHT * keyword
    ranking = hybrid.copy()
    if where is None:
        ranking += _scope_adjustments(query, chunks, index["query_names"])
    ranking[~allowed] = -np.inf
    order = np.argsort(-ranking)[:min(k, int(allowed.sum()))]
    return [{"id": chunks[i]["id"], "text": chunks[i]["text"], "source": chunks[i]["source"],
             "chunk": chunks[i]["chunk"], "university": chunks[i]["university"], "url": chunks[i]["url"],
             "score": float(vector[i]), "hybrid": float(hybrid[i])} for i in order]


# ---------------------------------------------------------------- one shared index
def _settings():
    return (config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.EMBEDDING_MODEL, str(config.CORPUS_DIR),
            universities.HEADER_STYLE)


def build_store(documents=None):
    """Load, chunk, embed and index the whole corpus in one call."""
    documents = load_documents() if documents is None else documents
    return build_index(make_chunks(documents))


def get_index(rebuild=False):
    """The index of the corpus in config.py: built the first time, then reused.
    It is rebuilt automatically when you change CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL or
    CORPUS_DIR, and when you ask for it with rebuild=True."""
    global _index
    if rebuild or _index is None or _index["settings"] != _settings():
        _index = build_store()
    return _index


# Name used by tools.py, agent.py and the chat server.
get_store = get_index


def search(store, query, k=None, university=None, include_general=True):
    """search_docs() on a given index."""
    return search_docs(query, k, index=store, university=university, include_general=include_general)
