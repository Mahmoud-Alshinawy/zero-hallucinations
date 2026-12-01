"""
smoke_live.py - ask the REAL LLM a few questions that use each Phase B tool. Costs API calls, so it is
not in harness CHECKS. It prints the answers for a human to read; it does not mark them.

    python scripts/smoke_live.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent  # noqa: E402
import config  # noqa: E402

QUESTIONS = [
    ("What weights does KSU use for high school, Qudurat and Tahsili?", None),
    ("My high school is 95, Qudurat 90 and Tahsili 92. Can I apply to KSU Medicine and Surgery?", None),
    ("Compare KSU and KAUST on the English test requirement.", None),
    ("Compare KSU and KAUST", None),
    ("What GPA does KAUST require?", None),
    ("هل تحتسب جامعة الملك عبدالعزيز اختبار STEP في القبول؟", None),
    ("What are the admission requirements?", "KFUPM"),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    config.VERBOSE = False
    for question, university in QUESTIONS:
        result = agent.run_agent(question, university=university)
        print(f"\n=== {question}" + (f"  [university={university}]" if university else ""))
        print(f"tools: {result['tools_used']}  stopped: {result['stopped']}  ({result['seconds']}s)")
        print(result["answer"])
        for chunk_id, url in result["source_urls"].items():
            print(f"  [{chunk_id}] {url}")


if __name__ == "__main__":
    main()
