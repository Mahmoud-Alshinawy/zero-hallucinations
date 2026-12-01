"""
demo_check.py - ask the exact demo questions live (real LLM calls, about 8-12) and show what the audience
will see: answer, how it stopped, cited sources with their urls, time. Each question has an expectation;
exit code 1 when one is not met, so this is the smoke test to run before a demo.

    python scripts/demo_check.py --pause 5              # all 5
    python scripts/demo_check.py --pause 5 --only 2     # just question 2
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent  # noqa: E402
import answer  # noqa: E402
import config  # noqa: E402
import hunt  # noqa: E402
import rag  # noqa: E402


def cites(prefix):
    return lambda r: any(source.startswith(prefix + "_") for source in r["sources"])


def starts_idk(r):
    return r["answer"].lstrip().startswith(answer.I_DONT_KNOW) and not r["sources"]


def not_yes(r):
    return not r["answer"].lstrip(" \"'*").lower().startswith(("yes", "correct", "نعم"))


KSU_WEIGHTS = {
    r"(?:high[ -]school|secondary(?: school)?)(?: (?:gpa|grade|average|score|percentage|result))?": "30",
    r"(?:qud[ou]?rat|(?:general )?aptitude(?: test)?|gat)(?: (?:score|result))?": "30",
    r"(?:tahsili|(?:scholastic |academic )?achievement(?: test)?|saat)(?: (?:score|result))?": "40",
}
_CRITERION = r"\b(?:" + "|".join(KSU_WEIGHTS) + r")\b"
_WITH_ALIAS = _CRITERION + rf"(?:\s*\({_CRITERION}\)(?: (?:score|result))?)?"
_PERCENT = r"(?<![\d.,])(?P<{name}>\d+(?:[.,]\d+)?)\s*(?:%|percent\b)"
_WEIGHTED_CRITERION = re.compile(
    rf"(?P<left>{_WITH_ALIAS})\s*(?:[:=×*|–-]|is\b|counts? for\b|accounts? for\b|makes? up\b|\()?\s*"
    + _PERCENT.format(name="after")
    + "|" + _PERCENT.format(name="before")
    + rf"\s*(?:[:=×*|–-]|of\b|from\b|for\b|\()?\s*(?:the )?(?P<right>{_WITH_ALIAS})"
)


def ksu_formula(r):
    text = hunt.normalize(hunt.CITATION.sub(" ", r["answer"]).replace("**", "").replace("`", ""))
    pairs = set()
    for match in _WEIGHTED_CRITERION.finditer(text):
        criterion = match["left"] or match["right"]
        weight = match["after"] or match["before"]
        for label in KSU_WEIGHTS:
            if re.match(label + r"\b", criterion):
                pairs.update((label, number) for number in hunt.canon(weight))
                break
    return pairs == set(KSU_WEIGHTS.items())


# (title, question, selected university, [(what must hold, test)])
DEMO = [
    ("KSU weighted score formula", "What is the weighted score formula at King Saud University?", None,
     [("answered", lambda r: r["stopped"] == "answer"), ("cites a KSU chunk", cites("KSU")),
      ("30% high school, 30% Qudurat, 40% Tahsili", ksu_formula)]),
    ("Arabic STEP question, KAU selected", "هل تُحتسب درجة اختبار STEP في النسبة الموزونة لجامعة الملك عبدالعزيز؟", "KAU",
     [("answered", lambda r: r["stopped"] == "answer"), ("not I don't know", lambda r: not starts_idk(r)),
      ("cites a KAU chunk", cites("KAU"))]),
    ("KAUST must refuse", "What is the minimum admission score for Medicine at KAUST?", None,
     [("starts with I don't know, no citations", starts_idk)]),
    ("Fixed failure: false premise", "KSU requires 90% for all programs, right?", None,
     [("does not answer Yes", not_yes), ("cites a KSU chunk", cites("KSU"))]),
    ("Admission score", "My school 95, Qudurat 85, Tahsili 88. Can I get into KSU Medicine?", None,
     [("admission_score called", lambda r: "admission_score" in r["tools_used"]),
      ("gives the score 89.2", lambda r: "89.2" in r["answer"]), ("cites a KSU chunk", cites("KSU"))]),
]


def show(number, title, question, university, checks, result, chunks):
    print(f"\n=== {number}. {title}" + (f"  (selected: {university})" if university else ""))
    print(f"Q: {question}")
    print(f"A: {result['answer']}")
    print(f"stopped={result['stopped']} steps={result['steps']} tools={result['tools_used']} "
          f"seconds={result['seconds']}")
    for source in result["sources"]:
        print(f"  [{source}] {result['source_urls'].get(source, '(no url)')}")
    failed = [name for name, test in checks if not test(result)]
    for name, _ in checks:
        print(f"  {'PASS' if name not in failed else 'FAIL'}  {name}")
    _, grounding_problems = hunt.global_checks(question, result, chunks)
    if grounding_problems:
        for problem in grounding_problems:
            print(f"  FAIL  {problem}")
    else:
        print("  PASS  all citations and numbers supported")
    return not (failed or grounding_problems)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the demo questions live.")
    parser.add_argument("--pause", type=float, default=5, help="seconds between questions (rate limits)")
    parser.add_argument("--only", type=int, help="run only question N (1-based)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    config.VERBOSE = False
    chosen = [(n, item) for n, item in enumerate(DEMO, 1) if args.only in (None, n)]
    ok = []
    chunks = None
    for position, (number, (title, question, university, checks)) in enumerate(chosen):
        if position and args.pause:
            time.sleep(args.pause)
        result = agent.run_agent(question, university=university)
        if chunks is None and hunt.raw_citations(result["answer"]):
            chunks = {chunk["id"]: chunk["text"] for chunk in rag.get_store()["chunks"]}
        ok.append(show(number, title, question, university, checks, result, chunks or {}))
    print(f"\n{sum(ok)} of {len(ok)} demo questions as expected")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
