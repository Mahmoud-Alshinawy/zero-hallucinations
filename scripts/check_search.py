"""
check_search.py - checks for the index and the university filter. Plain PASS/FAIL, exit code 1 on any FAIL.

    python scripts/check_search.py

Needs the clean corpus first (python scripts/prepare_corpus.py).
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag  # noqa: E402
import universities  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def show(hits):
    for hit in hits:
        print(f"      {hit['score']:.3f}  {hit['id']:42}  {hit['text'][:90]}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    index = rag.get_index(rebuild=True)
    every = index["collection"].count()

    # 2. the index builds, no chunk is longer than the model reads
    check("2 index builds", every > 0, f"{every} chunks")
    check("2 no chunk over the token limit", not index["over_limit"], f"{len(index['over_limit'])} over")

    # 2b. every evidence quote of the admission rules survives cleaning word for word and sits in ONE chunk
    # (admission_score cites it; a quote cut across two chunks cannot be shown as one source)
    for rules in ("admission_rules.csv", "admission_rules_pending.csv"):
        path = rag.config.ROOT / "data" / rules
        if not path.exists():
            continue
        with open(path, encoding="utf-8", newline="") as f:
            rows = [row for row in csv.DictReader(f) if row.get("evidence", "").strip()]
        missing = []
        for row in rows:
            source = Path(row["source_file"]).stem + ".txt"  # raw name -> corpus name
            quote = " ".join(row["evidence"].split())
            if not any(c["source"] == source and quote in " ".join(c["text"].split()) for c in index["chunks"]):
                missing.append(f"{source}: {quote}")
        check(f"2b {rules}: every evidence quote inside one chunk", not missing,
              f"{len(rows) - len(missing)} of {len(rows)}" + "".join(f"\n        MISSING {m}" for m in missing))

    # The demo exposed fragmented weights even though a different copy survived for the score tool.
    formula = "Admission Criteria 30% high school 30% Qudurat 40% Tahsili"
    question = "What is the weighted score formula at King Saud University?"
    for university in (None, "KSU"):
        hits = rag.search_docs(question, index=index, university=university)
        matching = [hit["id"] for hit in hits if hit["university"] == "KSU" and formula in hit["text"]]
        check(f"2c KSU formula in top 4 ({university or 'all universities'})", bool(matching), matching)

    # 3. the filter: one university + GENERAL, never another university
    query = "admission requirements"
    found = {hit["university"] for hit in rag.search_docs(query, k=every, index=index, university="KSU")}
    check("3 KSU filter -> only KSU + GENERAL", found == {"KSU", universities.GENERAL}, f"got {sorted(found)}")
    found = {hit["university"] for hit in rag.search_docs(query, k=every, index=index)}
    check("3 no filter -> every university", len(found) > 2, f"got {sorted(found)}")
    try:
        rag.search_docs(query, index=index, university="XYZ")
        check("3 unknown 'XYZ' -> ValueError", False, "no error raised")
    except ValueError as error:
        check("3 unknown 'XYZ' -> ValueError", True, str(error))
    found = {hit["university"] for hit in rag.search_docs(query, k=every, index=index, university="KAUST")}
    check("3 KAUST (no docs) -> only GENERAL", found == {universities.GENERAL}, f"got {sorted(found)}")

    # 4. an Arabic query reaches the Arabic KAU guide
    hits = rag.search_docs("شروط القبول", index=index, university="KAU")
    kau = sum(hit["university"] == "KAU" for hit in hits)
    check("4 'شروط القبول' (KAU) -> KAU chunks", kau > 0, f"{kau} of {len(hits)} are KAU")
    show(hits)

    # 5. an English question about the Arabic guide (cross-language)
    hits = rag.search_docs("Does KAU count the STEP test in admission?", index=index, university="KAU")
    step = [hit["id"] for hit in hits if hit["university"] == "KAU" and "STEP" in hit["text"]]
    check("5 STEP question (KAU) -> KAU chunk with STEP in top 4", bool(step), f"{step or 'none'}")
    show(hits)

    # 5b. the university name in the query must not drown the question (live bug: the name matched every
    # KAU header equally, so the STEP chunk ranked 13th). With a filter, names are stripped from the query.
    stripped = rag.strip_university_names("STEP جامعة الملك عبدالعزيز", "KAU")
    check("5b university name stripped from the query", stripped == "STEP", repr(stripped))
    hits = rag.search_docs("هل تحسب درجة اختبار STEP في جامعة الملك عبدالعزيز؟", index=index, university="KAU")
    step = [hit["id"] for hit in hits if hit["university"] == "KAU" and "STEP" in hit["text"]]
    check("5b Arabic STEP question (KAU) -> KAU STEP chunk in top 4", bool(step), f"{step or 'none'}")
    show(hits)
    # Once the name is gone the live query is one word ("STEP"), weak for any embedding model. Keyword
    # scoring fixes it, but rag.BM25_WEIGHT is off by default (it lost on the test set): INFO, both ways.
    current = rag.BM25_WEIGHT
    for weight in (current, 0.3):
        rag.BM25_WEIGHT = weight
        hits = rag.search_docs("STEP جامعة الملك عبدالعزيز", k=20, index=index, university="KAU")
        rank = next((i for i, hit in enumerate(hits, 1) if "STEP" in hit["text"]), None)
        print(f"INFO  5b live query 'STEP جامعة الملك عبدالعزيز' (KAU), BM25_WEIGHT={weight} -> STEP chunk at rank {rank}")
    rag.BM25_WEIGHT = 0.3
    hits = rag.search_docs("admission requirements", k=50, index=index, university="KSU")
    found = {hit["university"] for hit in hits}
    check("5b hybrid search keeps the KSU filter and the vector score",
          found <= {"KSU", universities.GENERAL} and all(-1 <= hit["score"] <= 1 for hit in hits),
          f"got {sorted(found)}")
    rag.BM25_WEIGHT = current

    # 6. three chunks with their header and metadata
    print("\n6 sample chunks")
    for prefix in ("KAU", "KFUPM", universities.GENERAL):
        chunk = next(c for c in index["chunks"] if c["university"] == prefix)
        print(f"  id={chunk['id']} university={chunk['university']} url={chunk['url']}")
        print(f"  {chunk['text']}\n")

    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
