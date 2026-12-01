"""
answer.py - RAG answers you can trust.

    question -> search_docs() -> numbered passages -> prompt -> LLM -> answer with [citations]
                                                                       or "I don't know"

answer() returns {"answer": str, "citations": [{"n", "source", "chunk"}, ...], "passages": [...]}.
mini_test(), hit_at_k() and diagnose() check it against config.EVAL_FILE.
"""
import json
import re
from pathlib import Path

import config
from llm import chat
from rag import search_docs

I_DONT_KNOW = "I don't know based on the documents."


def llm(prompt):
    """Send one prompt to the LLM and return its reply (no RAG: it answers from memory)."""
    return chat([{"role": "user", "content": prompt}])


# ---------------------------------------------------------------- label the passages
def format_passages(passages):
    """number the passages for the prompt, so the LLM can cite them as [1], [2], ...

    passages: the list from search_docs() (dicts with "source", "chunk", "text", ...).
    Returns: ONE str, the blocks joined with a blank line ("\n\n"). Each block is a header line, a new
    line, then the passage text. Numbering starts at 1:
        [1] (source: KSU_admission_criteria.txt, chunk 0)
        The applicant must hold a high school certificate ...

        [2] (source: 32_Transcripts_From_Outside_Dhahran.txt, chunk 1)
        Each transcript costs SAR 11.50 ...
    An empty list gives "".
    """
    blocks = []
    for n, passage in enumerate(passages, start=1):
        blocks.append(f"[{n}] (source: {passage['source']}, chunk {passage['chunk']})\n{passage['text']}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------- prompt + LLM
# The LLM only sees this text: 1 instructions, 2 context (the passages), 3 the question.
# Given complete. Rule 2 makes citations possible; rule 3 is layer 2 of "I don't know" (see answer()).
PROMPT = """Use the passages below to answer the question.

Rules:
- Answer only from the passages, not from memory.
- Cite the passage number, like [2].
- If the passages do not contain the answer, reply exactly: {i_dont_know}

PASSAGES:
{passages}

QUESTION: {question}
ANSWER:"""


def build_prompt(question, passages):
    """Instructions + numbered passages + question, in one text."""
    # .replace() is safer than .format(): passages may contain { } brackets
    return (PROMPT.replace("{i_dont_know}", I_DONT_KNOW)
            .replace("{passages}", format_passages(passages))
            .replace("{question}", question))


def answer_naive(question, k=3):
    """search, then answer from the passages. No checks yet (no score threshold, no citations).

    Returns: the LLM's reply, one str.
    """
    passages = search_docs(question, k)
    return llm(build_prompt(question, passages))


# ---------------------------------------------------------------- citations
def extract_citations(answer_text, passages):
    """find every [n] in the answer and map it back to its passage.

    Returns: a list of dicts, in the order the numbers first appear, each number once:
        "... 20% [1] ... [3] ... [1]"  ->  [{"n": 1, "source": "KSU_admission_criteria.txt", "chunk": 0},
                                           {"n": 3, "source": ..., "chunk": ...}]
    "n" is an int. A number with no passage (0, or bigger than len(passages)) is NOT in the list: print
    the warning below for it instead, because the model made it up.
    """
    numbers = dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", answer_text))
    citations = []
    for n in numbers:
        if not 1 <= n <= len(passages):
            print(f"Warning: the answer cites [{n}], but there are only {len(passages)} passages: "
                  "the model made it up.")
            continue
        passage = passages[n - 1]
        citations.append({"n": n, "source": passage["source"], "chunk": passage["chunk"]})
    return citations


# ---------------------------------------------------------------- the fix: answer() with two layers of honesty
def answer(question, k=None, university=None):
    """search -> filter -> LLM -> cited answer, or "I don't know". Two layers of honesty:
    layer 1 (this code) skips the LLM when no passage is close enough; layer 2 (the prompt's last rule)
    makes the LLM say I_DONT_KNOW when the passages lack the answer.

    k: how many chunks to search for (None = config.TOP_K). university: limit the search (see rag.search_docs).
    Returns: a dict with exactly these keys (mini_test, diagnose and the chat use them):
        {"answer": str, "citations": [ {"n", "source", "chunk"}, ... ], "passages": [the passages used]}
    """
    passages = search_docs(question, k, university=university)
    passages = [p for p in passages if p["score"] >= config.MIN_SCORE]
    if not passages:
        return {"answer": I_DONT_KNOW, "citations": [], "passages": []}
    reply = llm(build_prompt(question, passages))
    return {"answer": reply, "citations": extract_citations(reply, passages), "passages": passages}


# ---------------------------------------------------------------- mini-test: does our assistant pass?
def load_tests():
    """The document questions of the evaluation set: [(question, expected file or None), ...].
    None means the right answer is "I don't know"."""
    with open(config.EVAL_FILE, encoding="utf-8") as f:
        questions = json.load(f)
    return [(q["question"], q["source"]) for q in questions
            if not (q["source"] or "").startswith("tool:")]  # tool questions are for the agent


def same_document(source, expected):
    """'KSU_admission.md' matches 'KSU_admission': the .pdf, .md and .txt copies count as one document.
    expected may name several files, "a|b", when more than one document holds the answer."""
    return any(Path(source).stem == Path(option).stem for option in expected.split("|"))


def passed(result, expected):
    """Pass = the expected file is among the citations, or the assistant says "I don't know"."""
    if expected is None:
        return "i don't know" in result["answer"].lower()
    return any(same_document(citation["source"], expected) for citation in result["citations"])


def mini_test(tests=None):
    """Run every test question through answer() and print pass / FAIL."""
    tests = tests or load_tests()
    score = 0
    for question, expected in tests:
        ok = passed(answer(question), expected)
        score += ok
        print(f"{'pass' if ok else 'FAIL':5} {question}  ->  {expected or 'I dont know'}")
    print(f"{score} of {len(tests)} passed")
    return score


def hit_at_k(question, expected, k=3):
    """Did search even find the right document in its top k?"""
    hits = search_docs(question, k)
    return any(same_document(p["source"], expected) for p in hits)


def diagnose(tests=None, k=None):
    """For every test: pass, or is the failure a retrieval problem or a generation problem?"""
    k = k or config.TOP_K
    for question, expected in tests or load_tests():
        if passed(answer(question, k), expected):
            verdict = "pass"
        elif expected and not hit_at_k(question, expected, k):
            verdict = "retrieval"   # search never found the file: fix chunking, the model or k
        else:
            verdict = "generation"  # the LLM had the right passage and still failed: fix the prompt
        print(f"{verdict:11} {question}")


# ---------------------------------------------------------------- for the harness (tools.py, agent.py)
# The agent cites chunk ids like [KSU_admission_criteria.pdf#3] instead of passage numbers: an id stays
# the same across several searches, a number [2] does not.
def format_sources(hits):
    """Label each chunk with its id for the agent: '[KSU_admission_criteria.pdf#3]\n<text>' ..."""
    return "\n\n".join(f"[{hit['id']}]\n{hit['text']}" for hit in hits)


def cited_sources(reply, known_ids):
    """Which chunks does the reply cite? One bracket may hold several ids separated by commas or
    semicolons ("[a.txt#1, b.txt#0]"). Only ids that really exist count, in order, no repeats.
    (Footnote marks like [4] in the documents are not chunk ids, so they are ignored.)"""
    cited = []
    for group in re.findall(r"\[([^\[\]]+)\]", reply):
        whole = group.strip()
        if whole in known_ids:                 # whole bracket is one real id: keep it as is
            cited.append(whole)
            continue
        for part in re.split(r"[,;]", group):  # otherwise split at commas/semicolons
            part = part.strip()
            if part in known_ids:
                cited.append(part)
    return list(dict.fromkeys(cited))


def answer_question(store, question):
    """answer() in the older format {"answer", "sources": chunk ids, "hits"} (used by harness.ask_rag)."""
    result = answer(question)
    ids = [f"{c['source']}#{c['chunk']}" for c in result["citations"]]
    return {"answer": result["answer"], "sources": ids, "hits": result["passages"]}
