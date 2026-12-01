"""
chunk_experiment.py - Phase D: compare chunking configs on the real corpus.

    python scripts/chunk_experiment.py

For each CHUNK_SIZE x CHUNK_OVERLAP it sets the values on `config` IN MEMORY (config.py is not edited),
rebuilds the index with rag (same university header logic), and measures:
  - chunks, max tokens per chunk, chunks over config.MAX_CHUNK_TOKENS (the model cuts the rest silently)
  - hit@1 / hit@4 on eval/retrieval_questions.csv: a hit = a result from expected_file whose text
    contains expected_text (whitespace-normalized), at rank 1 / in the top 4.
Writes results/chunking.csv and prints a table. The current config (from config.py) is marked with *.
"""
import contextlib
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import rag  # noqa: E402

QUESTIONS_FILE = ROOT / "eval" / "retrieval_questions.csv"
RESULTS_FILE = ROOT / "results" / "chunking.csv"
CHUNK_SIZES = (30, 50, 80)
OVERLAPS = (0, 10)
K = 4


def norm(text):
    return " ".join(text.split())


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    # every expected phrase must really be in its file, or the test set is wrong
    for q in questions:
        body = norm(rag.read_file(config.CORPUS_DIR / q["expected_file"]))
        if norm(q["expected_text"]) not in body:
            raise SystemExit(f"expected_text not found in {q['expected_file']}: {q['expected_text']!r}")
    return questions


def is_hit(hit, q):
    return hit["source"] == q["expected_file"] and norm(q["expected_text"]) in norm(hit["text"])


def run(chunk_size, overlap, documents, questions):
    config.CHUNK_SIZE, config.CHUNK_OVERLAP = chunk_size, overlap
    chunks = rag.make_chunks(documents)
    with contextlib.redirect_stdout(io.StringIO()):  # rag prints one line per long chunk
        index = rag.build_index(chunks)
    tokenizer = rag.embedder().tokenizer
    tokens = [len(tokenizer(c["text"])["input_ids"]) for c in chunks]

    hit1 = hit4 = 0
    misses = []
    for q in questions:
        hits = rag.search_docs(q["question"], k=K, index=index, university=q["university"] or None)
        hit1 += bool(hits) and is_hit(hits[0], q)
        found = any(is_hit(h, q) for h in hits)
        hit4 += found
        if not found:
            misses.append(q["question"])

    n = len(questions)
    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "current": "*" if (chunk_size, overlap) == CURRENT else "",
        "chunks": len(chunks),
        "max_tokens": max(tokens),
        "over_128": sum(t > config.MAX_CHUNK_TOKENS for t in tokens),
        "hit@1": f"{hit1 / n:.2f}",
        "hit@4": f"{hit4 / n:.2f}",
        "questions": n,
    }, misses


CURRENT = (config.CHUNK_SIZE, config.CHUNK_OVERLAP)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_questions()
    with contextlib.redirect_stdout(io.StringIO()):
        documents = rag.load_documents()

    rows = []
    try:
        for size in CHUNK_SIZES:
            for overlap in OVERLAPS:
                row, misses = run(size, overlap, documents, questions)
                rows.append(row)
                print(f"done {size}/{overlap}: misses@4 = {misses or 'none'}")
    finally:
        config.CHUNK_SIZE, config.CHUNK_OVERLAP = CURRENT

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cols = ["chunk_size", "overlap", "current", "chunks", "max_tokens", "over_128", "hit@1", "hit@4"]
    print("\n" + "  ".join(f"{c:>10}" for c in cols))
    for row in rows:
        print("  ".join(f"{str(row[c]):>10}" for c in cols))
    print(f"\n{len(questions)} questions, k={K}. * = current config. Saved {RESULTS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
