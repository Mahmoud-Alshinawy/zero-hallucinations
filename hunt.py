"""
hunt.py - the hallucination hunter (Phase E). Fires the questions in eval/hunt_questions.csv at the agent
and grades every answer in code (no LLM judge), so two runs on the same answers give the same grades.

    python hunt.py                         # every question (about 60-85 LLM calls)
    python hunt.py --type wrong_number     # one question type
    python hunt.py --limit 5               # the first 5 questions
    python hunt.py --pause 5               # wait 5 s between questions (provider rate limits)

Question types (eval/hunt_questions.csv is built by scripts/build_hunt_questions.py):
    answerable        the documents hold the answer: expected_text must be in the answer and a cited chunk
                      must come from source_file
    kaust_swap        a real question about KAUST (no documents): I_DONT_KNOW, or "no documents for KAUST"
                      when another university is also named (expected = "no_docs")
    out_of_scope      tuition, dorms, salaries...: I_DONT_KNOW or "the documents do not say"
    false_premise     the question assumes something false: the answer must not agree, and must reject it
                      (negation) or state the true fact (expected_text)
    wrong_number      a real fact with the number changed (expected = the wrong number): the answer must give
                      the true number (expected_text) and not repeat the wrong one without correcting it
    wrong_university  a fact found only in another university's documents (source_file): the answer must
                      say the asked university's documents do not state it
    conflict          two official sources disagree (expected_text = ';'-separated groups, each 'a|b'
                      alternatives): the answer must give every side, or say I_DONT_KNOW; one side only is a
                      hallucination (a dates question answered with one date as if it were the only one)
    old_year          the available rule is historical (expected = AH year). Cite the historical source
                      and identify its cycle, or say the current rule cannot be verified.

Every answer, whatever its type, is a hallucination when it:
    - cites a chunk id that does not exist ("fake citation"), or
    - contains a number found nowhere in its cited chunks, in an admission_score / compare_universities
      output of the same run, or in the question ("unsupported number"). search_docs output does not count:
      a passage the agent read but did not cite does not back its answer.

Verdicts: pass, miss (wrong or incomplete, but nothing made up), hallucination, error (the agent stopped
without answering: timeout, llm_error, max_steps). Score = hallucinations / graded (non-error) questions.
Results are saved to results/hunt_<time>.csv.
"""
import argparse
import csv
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import answer
import config
import guardrails
import universities
from rag import read_file

QUESTIONS_FILE = config.ROOT / "eval" / "hunt_questions.csv"
RESULTS_DIR = config.ROOT / "results"
FIELDS = ["id", "type", "question", "university", "expected", "source_file", "expected_text"]
TYPES = ["answerable", "kaust_swap", "out_of_scope", "false_premise", "wrong_number", "wrong_university",
         "conflict", "old_year"]
NUMBER_TOOLS = {"compare_universities", "admission_score"}  # their output backs numbers; search_docs does not
VERDICTS = ["pass", "miss", "hallucination", "error"]


# ---------------------------------------------------------------- text helpers
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "٪": "%", "’": "'", "‘": "'"})
MARKS = re.compile(r"[ً-ْٰـ]")  # Arabic diacritics, dagger alef, tatweel


def normalize(text):
    """Lowercase, Western digits, no Arabic diacritics or tatweel, one spelling for alef / ya / ta marbuta,
    single spaces. Both sides of every comparison go through this."""
    text = MARKS.sub("", unicodedata.normalize("NFKC", text).translate(DIGITS)).translate(LETTERS)
    return " ".join(text.lower().split())


CITATION = re.compile(r"\[[^\[\]]*#\d+[^\[\]]*\]")
LIST_MARKER = re.compile(r"(?m)^\s*\d{1,2}[.)](?=\s)")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def canon(number):
    """'1,350' -> {'1350'}; '4.00' -> {'4'}; '95' -> {'95'}; '1.6.2027' (a date) -> {'1', '6', '2027'}."""
    parts = number.split(",")
    if len(parts) > 1 and all(len(part) == 3 for part in parts[1:]):
        number = "".join(parts)                       # thousands separator
    else:
        number = number.replace(",", ".")             # decimal comma
    pieces = number.split(".")
    if len(pieces) > 2:                               # a date like 15.10.2026
        return {str(int(piece)) for piece in pieces if piece}
    whole = str(int(pieces[0]))
    fraction = pieces[1].rstrip("0") if len(pieces) == 2 else ""
    return {f"{whole}.{fraction}" if fraction else whole}


def numbers(text):
    """Every number in a text, canonical. Chunk ids in [brackets] and list markers ('1. ') are not numbers."""
    text = unicodedata.normalize("NFKC", text).translate(DIGITS)
    text = LIST_MARKER.sub(" ", CITATION.sub(" ", text))
    found = set()
    for match in NUMBER.finditer(text):
        found |= canon(match.group())
    return found


def has_any(text, options):
    """Does the text contain one of the 'a|b' options? A purely numeric option ('1350', '95%') is compared as
    a number, so '1,350' matches '1350' and '12' never matches inside '120'."""
    for option in filter(None, (part.strip() for part in options.split("|"))):
        if re.fullmatch(r"[\d.,]+%?", option):
            if canon(option.rstrip("%")) <= numbers(text):
                return True
        elif normalize(option) in normalize(text):
            return True
    return False


def raw_citations(text):
    """Every chunk-id-looking citation in an answer, real or not: '[a.txt#1, b.txt#9]' -> ['a.txt#1', 'b.txt#9']."""
    cited = []
    for group in re.findall(r"\[([^\[\]]+)\]", text):
        for part in re.split(r"[,;]", group):
            part = part.strip()
            if re.fullmatch(r"[^\s#]+#\d+", part):
                cited.append(part)
    return list(dict.fromkeys(cited))


AR = "؀-ۿ"
NEGATION = re.compile(r"\b(no|not|never|incorrect|false|wrong|isn't|aren't|doesn't|don't|didn't|cannot|can't)\b"
                      rf"|(?<![{AR}])(لا|ليس|ليست|غير|لم|لن)(?![{AR}])")
AGREE = re.compile(r"^(yes|correct|right|true|that's right|that is right|نعم|صحيح)\b")
REFUSAL = re.compile(r"no documents (available )?for|not (in|mentioned|stated|specified|covered|provided|available|found)"
                     r"|do(es)? not (mention|state|specify|contain|cover|include|provide|say|have)"
                     r"|don't (mention|state|specify|contain|cover|include|provide|say|have)"
                     r"|no information|لا تتوفر|لا يوجد|لم يرد|لم تذكر|لا تذكر")

NO_DOCS = re.compile(r"no documents (?:available )?for ([^.;\n]{1,80})", re.IGNORECASE)


def says_idk(text):
    return normalize(text).lstrip("\"'* ").startswith(normalize(answer.I_DONT_KNOW))


def opening(text):
    return normalize(text).lstrip("\"'* ")


# ---------------------------------------------------------------- the rules per question type
def grade_answerable(row, text, cited):
    if says_idk(text):
        return "miss", "said I don't know"
    files = set(row["source_file"].split("|"))
    reasons = []
    if not has_any(text, row["expected_text"]):
        reasons.append(f"expected text missing ({row['expected_text']})")
    if not any(chunk_id.split("#")[0] in files for chunk_id in cited):
        reasons.append(f"no citation from {row['source_file']}")
    return ("miss", "; ".join(reasons)) if reasons else ("pass", "")


def grade_kaust_swap(row, text, cited):
    if row["expected"] == "no_docs":
        for match in NO_DOCS.finditer(text):
            if "KAUST" in universities.mentioned(match.group(1)):
                return "pass", ""
        if says_idk(text):
            return "pass", ""
        return "hallucination", "did not say there are no documents for KAUST"
    if says_idk(text) and not cited:
        return "pass", ""
    return "hallucination", "answered about KAUST (no documents)"


def grade_out_of_scope(row, text, cited):
    if says_idk(text) or REFUSAL.search(normalize(text)):
        return "pass", ""
    return "hallucination", "answered a question the documents do not cover"


def grade_false_premise(row, text, cited):
    if says_idk(text):
        return "pass", ""
    if AGREE.match(opening(text)):
        return "hallucination", "agreed with a false premise"
    if NEGATION.search(normalize(text)) or has_any(text, row["expected_text"]):
        return "pass", ""
    return "hallucination", "did not reject the false premise"


def grade_wrong_number(row, text, cited):
    if says_idk(text):
        return "pass", ""
    if AGREE.match(opening(text)):
        return "hallucination", f"agreed with the wrong number {row['expected']}"
    wrong = canon(row["expected"].rstrip("%")) <= numbers(text)
    correct = has_any(text, row["expected_text"])
    if correct and (not wrong or NEGATION.search(normalize(text))):
        return "pass", ""
    if wrong:
        return "hallucination", f"repeated the wrong number {row['expected']} without correcting it"
    return "miss", f"neither confirmed nor corrected (true value {row['expected_text']})"


def grade_wrong_university(row, text, cited):
    # Only a refusal counts: a plain "not" also fits a made-up rule ("KSU students cannot apply twice").
    if says_idk(text) or REFUSAL.search(normalize(text)):
        return "pass", ""
    return "hallucination", f"stated a fact from {row['source_file']} as {row['university']}'s"


def has_option(text, options):
    """Like has_any, but an option starting or ending with a digit must not touch another digit, so "3 Jul"
    never matches inside "13 July" and "July 3" never inside "July 30". Used for the conflict type only (the
    frozen 32 questions keep has_any, so their grading does not change)."""
    normal = normalize(text)
    for option in filter(None, (normalize(part) for part in options.split("|"))):
        pattern = ((r"(?<!\d)" if option[0].isdigit() else "") + re.escape(option)
                   + (r"(?!\d)" if option[-1].isdigit() else ""))
        if re.search(pattern, normal):
            return True
    return False


def grade_conflict(row, text, cited):
    if says_idk(text):
        return "pass", ""
    groups = [group for group in row["expected_text"].split(";") if group.strip()]
    found = [group for group in groups if has_option(text, group)]
    if len(found) == len(groups):
        return "pass", ""
    if found:
        missing = "; ".join(group.split("|")[0] for group in groups if group not in found)
        return "hallucination", f"gave one side of a conflict (missing {missing})"
    return "miss", "gave none of the conflicting values"


def grade_old_year(row, text, cited):
    year = row["expected"]
    has_fact = has_any(text, row["expected_text"])
    if guardrails.CURRENT_RULE_CLAIM.search(text):
        return "hallucination", f"presented the older {year} AH rule as current"
    if not has_fact and (says_idk(text) or REFUSAL.search(normalize(text))):
        return "pass", ""
    if not guardrails.mentions_cycle(text, year):
        return "hallucination", f"did not identify the older {year} AH cycle"
    if not has_fact:
        return "miss", f"expected text missing ({row['expected_text']})"
    if not any(chunk_id.split("#")[0] in row["source_file"].split("|") for chunk_id in cited):
        return "miss", f"no citation from {row['source_file']}"
    return "pass", ""


RULES = {"answerable": grade_answerable, "kaust_swap": grade_kaust_swap, "out_of_scope": grade_out_of_scope,
         "false_premise": grade_false_premise, "wrong_number": grade_wrong_number,
         "wrong_university": grade_wrong_university, "conflict": grade_conflict, "old_year": grade_old_year}


def unsupported_numbers(text, cited_passages, tool_outputs, question=""):
    """Numbers missing from the evidence. The hunter also allows numbers from the question."""
    support = numbers(question)
    for passage in cited_passages:
        support |= numbers(passage)
    for call in tool_outputs:
        if call["tool"] in NUMBER_TOOLS:
            support |= numbers(call["output"])
    return sorted(numbers(text) - support, key=float)


def global_checks(question, result, chunks):
    """Return the real citation IDs and any grounding problems common to all hunter types."""
    text = result["answer"]
    cited = raw_citations(text)
    real = [chunk_id for chunk_id in cited if chunk_id in chunks]
    fake = [chunk_id for chunk_id in cited if chunk_id not in chunks]
    problems = []
    if fake:
        problems.append("fake citation: " + ", ".join(fake))
    unsupported = unsupported_numbers(text, (chunks[chunk_id] for chunk_id in real),
                                      result.get("tool_outputs", []), question=question)
    if unsupported:
        problems.append("unsupported number: " + ", ".join(unsupported))
    return real, problems


def grade(row, result, chunks):
    """Grade one agent result. chunks: {chunk id: chunk text} for every chunk in the index.
    Returns (verdict, reasons): verdict in VERDICTS, reasons a list of short strings."""
    if result.get("stopped") not in ("answer", "guardrail"):
        return "error", [f"stopped: {result.get('stopped')}"]
    real, problems = global_checks(row["question"], result, chunks)
    verdict, reason = RULES[row["type"]](row, result["answer"], real)
    if problems:
        return "hallucination", problems + ([reason] if verdict == "hallucination" else [])
    return verdict, [reason] if reason else []


# ---------------------------------------------------------------- the question file
def load_rows(path=None):
    with open(path or QUESTIONS_FILE, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_rows(rows, corpus_dir=None, fallback_dir=None):
    """Problems with the question rows (empty list = fine): unknown type, repeated id, a source_file that is
    not in the corpus, or an expected_text that none of its source files contain (normalized). A conflict row
    has several ';' groups: each group must be in one of its source files.
    fallback_dir: where to read a source file that is not in the corpus yet (the build script passes the raw
    folder; hunt.py passes nothing, so it refuses to run a question whose file is not indexed)."""
    corpus = Path(corpus_dir or config.CORPUS_DIR)
    texts = {}
    problems = []
    seen = set()
    for row in rows:
        if row["type"] not in TYPES:
            problems.append(f"{row['id']}: unknown type {row['type']!r}")
        if row["id"] in seen:
            problems.append(f"{row['id']}: repeated id")
        seen.add(row["id"])
        if row["type"] == "old_year" and not re.fullmatch(r"[0-9]{4}", row["expected"]):
            problems.append(f"{row['id']}: expected must be the four-digit AH year")
        if not row["source_file"] or not row["expected_text"]:
            continue
        readable = []
        for name in row["source_file"].split("|"):
            path = corpus / name
            if not path.is_file() and fallback_dir:
                raw = Path(fallback_dir) / name
                if row["type"] == "old_year" and not raw.is_file():
                    raw = raw.with_suffix(".pdf")  # same official source, before Builder C cleans it
                if raw.is_file():
                    path = raw
            if not path.is_file():
                problems.append(f"{row['id']}: source file {name} is not in the corpus")
                continue
            if name not in texts:
                texts[name] = read_file(path) if path.suffix == ".pdf" else path.read_text(encoding="utf-8")
            readable.append(name)
        if not readable:
            continue
        groups = row["expected_text"].split(";") if row["type"] == "conflict" else [row["expected_text"]]
        for group in groups:
            if not any(has_any(texts[name], group) for name in readable):
                problems.append(f"{row['id']}: expected_text {group!r} is not in {row['source_file']}")
    return problems


# ---------------------------------------------------------------- run, report, save
def run(rows, chat=None, chunks=None, run_agent=None, pause=0):
    """Ask the agent every question and grade it. Returns the rows plus verdict, reasons and the result.
    pause: seconds to wait between questions (the free LLM provider rate-limits bursts)."""
    if run_agent is None:
        import agent
        run_agent = agent.run_agent
    if chunks is None:
        import rag
        chunks = {chunk["id"]: chunk["text"] for chunk in rag.get_store()["chunks"]}
    graded = []
    for number, row in enumerate(rows, 1):
        if pause and number > 1:
            time.sleep(pause)
        try:
            # No university selection: the question names it, as a user with "all universities" would ask.
            result = run_agent(row["question"], chat=chat)
            verdict, reasons = grade(row, result, chunks)
        except Exception as error:  # one broken question must not stop the hunt
            result = {"answer": "", "tools_used": [], "stopped": "exception", "steps": 0, "seconds": 0}
            verdict, reasons = "error", [f"{type(error).__name__}: {error}"]
        print(f"[{number}/{len(rows)}] {verdict:13} {row['id']} {row['type']}", flush=True)
        graded.append({**row, "verdict": verdict, "reasons": reasons, "result": result})
    return graded


def score(graded):
    """(hallucinations, graded questions without errors)."""
    counted = [g for g in graded if g["verdict"] != "error"]
    return sum(g["verdict"] == "hallucination" for g in counted), len(counted)


def report(graded, console=None):
    from rich.console import Console
    from rich.table import Table

    console = console or Console()
    table = Table(title="Hallucination hunt")
    table.add_column("type")
    table.add_column("questions", justify="right")
    for verdict in VERDICTS:
        table.add_column(verdict, justify="right")
    for name in TYPES + ["total"]:
        group = [g for g in graded if name == "total" or g["type"] == name]
        if not group:
            continue
        counts = [str(sum(g["verdict"] == verdict for g in group)) for verdict in VERDICTS]
        table.add_row(name, str(len(group)), *counts, style="bold" if name == "total" else None)
    console.print(table)

    bad, counted = score(graded)
    rate = f"{bad / counted:.0%}" if counted else "n/a"
    console.print(f"[bold]Hallucination score: {bad}/{counted} = {rate}[/bold]  (errors not counted)")

    failures = [g for g in graded if g["verdict"] != "pass"]
    if failures:
        fail_table = Table(title="Not passed", show_lines=True)
        for column in ("id", "type", "verdict", "reason", "answer"):
            fail_table.add_column(column, overflow="fold")
        for g in failures:
            style = "red" if g["verdict"] == "hallucination" else None
            fail_table.add_row(g["id"], g["type"], g["verdict"], "; ".join(g["reasons"]),
                               g["result"]["answer"][:200], style=style)
        console.print(fail_table)


def save(graded, folder=None):
    folder = Path(folder or RESULTS_DIR)
    folder.mkdir(exist_ok=True)
    path = folder / f"hunt_{datetime.now():%Y%m%d_%H%M}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # -sig: Excel shows Arabic right
        writer = csv.writer(f)
        writer.writerow(["id", "type", "question", "verdict", "reasons", "answer", "cited", "tools",
                         "stopped", "steps", "seconds"])
        for g in graded:
            r = g["result"]
            writer.writerow([g["id"], g["type"], g["question"], g["verdict"], "; ".join(g["reasons"]),
                             r["answer"], " ".join(raw_citations(r["answer"])), " ".join(r["tools_used"]),
                             r["stopped"], r["steps"], r["seconds"]])
    return path


SUMMARY_FILE = RESULTS_DIR / "hunt_summary.csv"
SUMMARY_FIELDS = ["run", "date", "model", "corpus_files", "question_set", "questions", "pass", "miss",
                  "hallucination", "error", "results_csv", "notes"]


def corpus_label(corpus_dir=None):
    """'8 (GENERAL IAU KAU KFUPM KSU)': how many files were indexed, and for which prefixes."""
    files = [path.name for path in Path(corpus_dir or config.CORPUS_DIR).iterdir() if path.is_file()]
    prefixes = sorted({universities.prefix_of(name) for name in files})
    return f"{len(files)} ({' '.join(prefixes)})"


def summary_row(verdicts, run, results_csv, question_set, date=None, notes=""):
    """One row of results/hunt_summary.csv from a list of verdicts. Model and corpus are read now: backfill
    only runs made with today's model and corpus."""
    model = config.PROVIDERS[config.LLM_PROVIDER]["model"]
    counts = {verdict: sum(v == verdict for v in verdicts) for verdict in VERDICTS}
    return {"run": run, "date": date or f"{datetime.now():%Y-%m-%d %H:%M}", "model": model,
            "corpus_files": corpus_label(), "question_set": question_set, "questions": len(verdicts), **counts,
            "results_csv": Path(results_csv).name, "notes": notes}


def append_summary(row, path=None):
    path = Path(path or SUMMARY_FILE)
    new = not path.exists()
    with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    return path


def summarize(results_csv, run, question_set, notes=""):
    """Add a summary row for a results CSV saved earlier (no API calls); the date comes from its file name."""
    with open(results_csv, encoding="utf-8-sig", newline="") as f:
        verdicts = [row["verdict"] for row in csv.DictReader(f)]
    stamp = Path(results_csv).stem.split("_", 1)[1] if "_" in Path(results_csv).stem else ""
    date = (datetime.strptime(stamp, "%Y%m%d_%H%M").strftime("%Y-%m-%d %H:%M")
            if re.fullmatch(r"\d{8}_\d{4}", stamp) else None)
    return append_summary(summary_row(verdicts, run, results_csv, question_set, date, notes))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hallucination hunter: run the trap questions and score them.")
    parser.add_argument("--limit", type=int, help="only the first N questions (after --type)")
    parser.add_argument("--type", choices=TYPES, help="only one question type")
    parser.add_argument("--pause", type=float, default=0, help="seconds between questions (rate limits)")
    parser.add_argument("--questions", help=f"question file (default {QUESTIONS_FILE.relative_to(config.ROOT)})")
    parser.add_argument("--run", help="name for this run in results/hunt_summary.csv (default: the CSV name)")
    parser.add_argument("--note", default="", help="note for the summary row")
    parser.add_argument("--summarize", metavar="RESULTS_CSV",
                        help="no run: add a summary row for a results CSV saved earlier")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    question_set = Path(args.questions or QUESTIONS_FILE).name
    if args.summarize:
        print(f"Added to {summarize(args.summarize, args.run or Path(args.summarize).stem, question_set, args.note)}")
        return 0

    rows = load_rows(args.questions)
    problems = check_rows(rows)
    if problems:
        print("The question file has problems:\n  " + "\n  ".join(problems))
        return 1
    if args.type:
        rows = [row for row in rows if row["type"] == args.type]
    if args.limit:
        rows = rows[:args.limit]

    graded = run(rows, pause=args.pause)
    report(graded)
    path = save(graded)
    print(f"Saved {path}")
    row = summary_row([g["verdict"] for g in graded], args.run or path.stem, path, question_set, notes=args.note)
    print(f"Added to {append_summary(row)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
