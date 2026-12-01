"""
check_search.py - checks for the index and the university filter. Plain PASS/FAIL, exit code 1 on any FAIL.

    python scripts/check_search.py

Needs the clean corpus first (python scripts/prepare_corpus.py).
"""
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
