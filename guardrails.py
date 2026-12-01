"""
guardrails.py - code (not the prompt) that stops answers about universities we have no documents for.

    guardrails.check("What GPA does KAUST require?")
    -> "I don't know based on the documents. I only have documents for KFUPM, KSU, KAU and IAU."

A university has documents when the corpus (config.CORPUS_DIR, the folder the index is built from)
holds a file with its prefix. KAUST is in universities.csv on purpose, with no files: the assistant
must say it doesn't know, and never answer from the GENERAL (Qubool) documents or from memory.
"""
import re
from pathlib import Path

import answer
import config
import universities


def docs_universities():
    """Prefixes from universities.csv that have at least one file in the corpus, in CSV order."""
    have = {universities.prefix_of(path.name) for path in Path(config.CORPUS_DIR).iterdir() if path.is_file()}
    return [prefix for prefix in universities.load() if prefix in have]


def refusal():
    """I_DONT_KNOW plus the universities we can answer about (the eval looks for I_DONT_KNOW)."""
    names = docs_universities()
    listed = ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else "".join(names)
    return f"{answer.I_DONT_KNOW} I only have documents for {listed}."


def check(question, university=None):
    """None when the agent may go on, else the refusal to answer with (no search, no LLM).
    Refuses when the selected university is unknown or has no documents, or when every university the
    question names has no documents. A question naming KAUST and KSU goes on: compare_universities
    then shows "no documents" for KAUST."""
    table = universities.load()
    have = set(docs_universities())
    if university is not None:
        prefix = universities.resolve(university, table)
        if prefix not in have:
            return refusal()
    named = universities.mentioned(question, table)
    if named and not any(prefix in have for prefix in named):
        return refusal()
    return None


NO_DOCS = re.compile(r"no documents for ([^.;\n]{1,80})", re.IGNORECASE)
# A question asking us to confirm a claim: "..., right?", "Is it true that ...", "..., صح؟", "هل صحيح أن ..."
CONFIRM_QUESTION = re.compile(r"\b(right|correct|true)\s*[?؟]\s*$|\bisn'?t it\s*[?؟]\s*$|^\s*is it true that\b"
                              r"|(صح|صحيح|أليس كذلك)\s*[?؟]\s*$|^\s*هل صحيح أن", re.IGNORECASE)
YES_ANSWER = re.compile(r"^\W*(yes|correct|that's right|that is right|true|نعم|صحيح)\b", re.IGNORECASE)
CONFIRM_MESSAGE = ("Before confirming, check each part of the claim against your passages (which university, which "
                   "programs, which number). Say Yes only if a passage states exactly that; otherwise say No and state "
                   "what the passages actually say, with citations.")
OLDER_CYCLE_HEADER = re.compile(r"\(older cycle (\d{4}) AH\)", re.IGNORECASE)
CITED_CHUNK = re.compile(r"\[[^\[\]]*#\d+[^\[\]]*\]")
CYCLE_YEAR = re.compile(r"\b(?:in|from|for|year|cycle|عام|لسنة|لسنه)\s+(\d{4})(?!\d)"
                        r"|(?<!\d)(\d{4})(?:\s*[/–-]\s*\d{4})?\s*(?:AH|هـ?|هجرية)\b", re.IGNORECASE)
CURRENT_RULE_CLAIM = re.compile(
    r"\bcurrent\s+(?:[\w-]+\s+){0,5}(?:minimum|cutoff|threshold|requirement)\s+"
    r"(?:(?:weighted|qualifying|admission|score|gpa|percentage)\s+){0,4}is\s+(?:at least\s+)?\d"
    r"|\bcurrently\s+(?:requires?|needs?)\s+(?:at least\s+)?\d"
    r"|\b(?:الحد الأدنى|المعدل المطلوب)\s+(?:الحالي\s+(?:هو\s+)?|هو\s+حاليًا\s+)\d", re.IGNORECASE)


def mentions_cycle(text, year):
    """The answer identifies the historical year in its own wording, outside the citation ID."""
    text = CITED_CHUNK.sub(" ", text.replace("**", ""))
    return any(int(match[1] or match[2]) == int(year) for match in CYCLE_YEAR.finditer(text))


def old_cycle_problem(answer_text, cited_passages):
    """Require a cycle label when the answer uses a passage marked as historical."""
    historical = [OLDER_CYCLE_HEADER.search(passage) for passage in cited_passages]
    years = {match[1] for match in historical if match}
    missing = [year for year in sorted(years) if not mentions_cycle(answer_text, year)]
    if missing or (years and all(historical) and CURRENT_RULE_CLAIM.search(answer_text)):
        cycles = ", ".join(f"{year} AH" for year in sorted(years))
        return "old_cycle", (f"The cited passages are from older admission cycles ({cycles}). State the cycle "
                             "explicitly when quoting its requirements. Say when current requirements cannot "
                             f'be verified, or answer "{answer.I_DONT_KNOW}".')
    return None


def answer_problem(question, answer_text, tools_used):
    """A message asking the model to fix its answer, or None when the answer may stand. Checked in code
    because the prompt alone is not followed reliably (live runs, Phase B):
    - "compare": the question names two or more universities but compare_universities was not called;
    - "no_docs": the answer says "no documents for X" about a university that HAS documents;
    - "confirm": the question asks to confirm a claim and the answer starts with "Yes" (a "90% for all
      programs, right?" was confirmed from a passage that says 90% for some programs only)."""
    table = universities.load()
    have = set(docs_universities())
    if len(universities.mentioned(question, table)) >= 2 and "compare_universities" not in tools_used:
        return "compare", ("This question names two or more universities: call compare_universities first, "
                           "then answer from its sections.")
    wrong = [prefix for match in NO_DOCS.finditer(answer_text)
             for prefix in universities.mentioned(match.group(1), table) if prefix in have]
    if wrong:
        names = ", ".join(dict.fromkeys(wrong))
        return "no_docs", (f"You do have documents for {names}. Search them (search_docs with university=...) "
                           f"and answer from the passages, or answer \"{answer.I_DONT_KNOW}\".")
    if CONFIRM_QUESTION.search(question.strip()) and YES_ANSWER.match(answer_text):
        return "confirm", CONFIRM_MESSAGE
    return None
