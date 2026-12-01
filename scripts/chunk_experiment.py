"""
chunk_experiment.py - Phase D: compare chunking configs on the real corpus.

    python scripts/chunk_experiment.py             # CHUNK_SIZE x CHUNK_OVERLAP -> results/chunking.csv
    python scripts/chunk_experiment.py --headers   # x header style, with and without the university filter
                                                   # -> results/headers.csv
    python scripts/chunk_experiment.py --hybrid    # x BM25 weight 0 / 0.3 / 0.5, with and without the
                                                   # filter -> results/hybrid.csv

For each config it sets the values IN MEMORY (config.py / universities.py are not edited), rebuilds the
index with rag, and measures:
  - chunks, max tokens per chunk, chunks over config.MAX_CHUNK_TOKENS (the model cuts the rest silently)
  - hit@1 / hit@4 on eval/retrieval_questions.csv: a hit = a result whose (file, text) is a valid
    alternative pair and whose chunk text contains that text (whitespace-normalized).
    expected_file and expected_text may list alternatives with "|"; a pair (file, text) is valid when
    the text appears in that file. Every file and every text must be in at least one valid pair.
  - strict_hit@1 / strict_hit@4: the old rule, only the FIRST file and FIRST text count.
  - --headers only: nf_* = the same, searched WITHOUT the university filter (then the header is what
    tells universities apart).
Prints a table. The current config (config.py + universities.HEADER_STYLE) is marked with *.
"""
import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import rag  # noqa: E402
import universities  # noqa: E402

QUESTIONS_FILE = ROOT / "eval" / "retrieval_questions.csv"
RESULTS_FILE = ROOT / "results" / "chunking.csv"
HEADERS_FILE = ROOT / "results" / "headers.csv"
HYBRID_FILE = ROOT / "results" / "hybrid.csv"
CHUNK_SIZES = (30, 50, 80)
OVERLAPS = (0, 10)
BM25_WEIGHTS = (0.0, 0.3, 0.5)
K = 4
CURRENT = (config.CHUNK_SIZE, config.CHUNK_OVERLAP, universities.HEADER_STYLE)
CURRENT_WEIGHT = rag.BM25_WEIGHT


def norm(text):
    return " ".join(text.split())


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    # every alternative must really be in the corpus, or the test set is wrong
    for q in questions:
        files, texts = q["expected_file"].split("|"), [norm(t) for t in q["expected_text"].split("|")]
        bodies = {f: norm(rag.read_file(config.CORPUS_DIR / f)) for f in files}
        q["pairs"] = {(f, t) for f in files for t in texts if t in bodies[f]}
        q["strict"] = (files[0], texts[0])
        for f in files:
            if not any(pf == f for pf, _ in q["pairs"]):
                raise SystemExit(f"{q['question']!r}: no expected_text found in {f}")
        for t in texts:
            if not any(pt == t for _, pt in q["pairs"]):
                raise SystemExit(f"{q['question']!r}: {t!r} not found in any expected_file")
        if q["strict"] not in q["pairs"]:
            raise SystemExit(f"{q['question']!r}: first text not found in first file")
    return questions


def is_hit(hit, q, strict=False):
    pairs = [q["strict"]] if strict else q["pairs"]
    return any(hit["source"] == f and t in norm(hit["text"]) for f, t in pairs)


def score(index, questions, use_filter=True, prefix=""):
    """hit@1, hit@4 and the strict versions over all rows, plus hit@1/hit@4 over the logged agent queries
    only (kind = agent_query), as a dict; plus the rows missed at hit@4."""
    hit1 = hit4 = strict1 = strict4 = agent1 = agent4 = 0
    misses = []
    for q in questions:
        university = (q["university"] or None) if use_filter else None
        hits = rag.search_docs(q["question"], k=K, index=index, university=university)
        first = bool(hits) and is_hit(hits[0], q)
        found = any(is_hit(h, q) for h in hits)
        hit1 += first
        hit4 += found
        strict1 += bool(hits) and is_hit(hits[0], q, strict=True)
        strict4 += any(is_hit(h, q, strict=True) for h in hits)
        if q.get("kind") == "agent_query":
            agent1 += first
            agent4 += found
        if not found:
            misses.append(q["question"])
    n = len(questions)
    agents = sum(q.get("kind") == "agent_query" for q in questions) or 1
    return {f"{prefix}hit@1": f"{hit1 / n:.2f}", f"{prefix}hit@4": f"{hit4 / n:.2f}",
            f"{prefix}strict_hit@1": f"{strict1 / n:.2f}", f"{prefix}strict_hit@4": f"{strict4 / n:.2f}",
            f"{prefix}agent_hit@1": f"{agent1 / agents:.2f}", f"{prefix}agent_hit@4": f"{agent4 / agents:.2f}"}, misses


def build(chunk_size, overlap, header_style, documents):
    config.CHUNK_SIZE, config.CHUNK_OVERLAP = chunk_size, overlap
    universities.HEADER_STYLE = header_style
    chunks = rag.make_chunks(documents)
    with contextlib.redirect_stdout(io.StringIO()):  # rag prints one line per long chunk
        index = rag.build_index(chunks)
    tokenizer = rag.embedder().tokenizer
    tokens = [len(tokenizer(c["text"])["input_ids"]) for c in chunks]
    return index, {"chunks": len(chunks), "max_tokens": max(tokens),
                   "over_128": sum(t > config.MAX_CHUNK_TOKENS for t in tokens)}


def print_table(rows, path, n):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cols = list(rows[0])
    width = max(len(c) for c in cols)
    print("\n" + "  ".join(f"{c:>{width}}" for c in cols))
    for row in rows:
        print("  ".join(f"{str(row[c]):>{width}}" for c in cols))
    print(f"\n{n} questions, k={K}. * = current config. Saved {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Phase D chunking experiment")
    parser.add_argument("--headers", action="store_true",
                        help="also vary the header style and search with and without the university filter")
    parser.add_argument("--hybrid", action="store_true",
                        help="also vary rag.BM25_WEIGHT (0 / 0.3 / 0.5), with and without the university filter")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_questions()
    with contextlib.redirect_stdout(io.StringIO()):
        documents = rag.load_documents()

    styles = universities.HEADER_STYLES if args.headers else (universities.HEADER_STYLE,)
    weights = BM25_WEIGHTS if args.hybrid else (rag.BM25_WEIGHT,)
    both = args.headers or args.hybrid  # also measure without the filter
    rows = []
    try:
        for style in styles:
            for size in CHUNK_SIZES:
                for overlap in OVERLAPS:
                    index, stats = build(size, overlap, style, documents)
                    for weight in weights:  # the weight needs no rebuild
                        rag.BM25_WEIGHT = weight
                        row = {"header": style} if args.headers else {}
                        row.update({"bm25": weight} if args.hybrid else {})
                        now = (size, overlap, style, weight)
                        row.update({"chunk_size": size, "overlap": overlap,
                                    "current": "*" if now == CURRENT + (CURRENT_WEIGHT,) else "", **stats})
                        hits, misses = score(index, questions)
                        row.update(hits)
                        if both:
                            row.update(score(index, questions, use_filter=False, prefix="nf_")[0])
                        rows.append(row)
                        print(f"done {style} {size}/{overlap} bm25={weight}: misses@4 = {misses or 'none'}")
    finally:
        config.CHUNK_SIZE, config.CHUNK_OVERLAP, universities.HEADER_STYLE = CURRENT
        rag.BM25_WEIGHT = CURRENT_WEIGHT

    path = HYBRID_FILE if args.hybrid else HEADERS_FILE if args.headers else RESULTS_FILE
    print_table(rows, path, len(questions))


if __name__ == "__main__":
    main()
