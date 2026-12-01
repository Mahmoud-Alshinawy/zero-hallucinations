"""
demo_check.py - ask the exact demo questions live (real LLM calls, about 8-12) and show what the audience
will see: answer, how it stopped, cited sources with their urls, time. Each question has an expectation;
exit code 1 when one is not met, so this is the smoke test to run before a demo.

    python scripts/demo_check.py              # all 5, 5 s between questions
    python scripts/demo_check.py --only 2     # just question 2
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent  # noqa: E402
import answer  # noqa: E402
import config  # noqa: E402


def cites(prefix):
    return lambda r: any(source.startswith(prefix + "_") for source in r["sources"])


def starts_idk(r):
    return r["answer"].lstrip().startswith(answer.I_DONT_KNOW) and not r["sources"]


def not_yes(r):
    return not r["answer"].lstrip(" \"'*").lower().startswith(("yes", "correct", "نعم"))


# (title, question, selected university, [(what must hold, test)])
DEMO = [
    ("KSU weighted score formula", "What is the weighted score formula at King Saud University?", None,
     [("answered", lambda r: r["stopped"] == "answer"), ("cites a KSU chunk", cites("KSU"))]),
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


def show(number, title, question, university, checks, result):
    print(f"\n=== {number}. {title}" + (f"  (selected: {university})" if university else ""))
    print(f"Q: {question}")
    print(f"A: {result['answer']}")
    print(f"stopped={result['stopped']} steps={result['steps']} tools={result['tools_used']} "
          f"seconds={result['seconds']}")
    for source in result["sources"]:
        print(f"  [{source}] {result['source_urls'].get(source, '(no url)')}")
    failed = [name for name, test in checks if not test(result)]
    for name, test in checks:
        print(f"  {'PASS' if name not in failed else 'FAIL'}  {name}")
    return not failed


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
    for position, (number, (title, question, university, checks)) in enumerate(chosen):
        if position and args.pause:
            time.sleep(args.pause)
        result = agent.run_agent(question, university=university)
        ok.append(show(number, title, question, university, checks, result))
    print(f"\n{sum(ok)} of {len(ok)} demo questions as expected")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
