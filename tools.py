"""
tools.py - the tool registry.

A tool is a normal Python function that the agent may ask us to run. The LLM cannot run
code; it can only write a request such as

    {"tool": "admission_score", "args": {"university": "KSU", "track": "general",
                                         "high_school": 95, "qudurat": 88, "tahsili": 90}}

The registry (TOOLS) lists every tool with a description, its required "args" and its "optional"
args, so we can
  1. tell the LLM which tools exist        -> describe_tools()
  2. check each request before running it  -> validate_call()
  3. run it                                -> run_tool()

Tools here: search_docs, compare_universities, admission_score and calculator.
The shared conversation loop lives in agent.py and calls the registry helpers defined here.
"""
import ast
import csv
import operator
from pathlib import Path

import answer
import config
import guardrails
import rag
import universities

NUMBER = (int, float)  # an arg kind: any number (bool is rejected separately)
COMPARE_K = 3          # passages per university in compare_universities


# ---------------------------------------------------------------- tool 1: document search
def search_docs(query, university=None, user_question=None):
    """Search the documents (the index in rag.py) and return the best chunks, labelled.
    university: only that university's documents plus the GENERAL (Qubool) ones.
    user_question: the user's own question, added by the agent (never by the model: it is not in the tool's
        args). The model tends to search with short keywords ("STEP"), which can rank the right chunk past the
        top k while the full question ranks it first, so both are searched and their hits interleaved."""
    if university is not None:
        prefix = universities.resolve(university)
        if prefix is None:
            return f"unknown university {university!r}; use one of: {', '.join(universities.load())}"
        if prefix not in guardrails.docs_universities():
            return guardrails.refusal()
        university = prefix
    store = rag.get_store()
    queries = [query]
    if user_question and " ".join(user_question.split()).lower() != " ".join(query.split()).lower():
        queries.append(user_question)
    lists = [[hit for hit in rag.search(store, text, university=university) if hit["score"] >= config.MIN_SCORE]
             for text in queries]
    hits = merge_hits(*lists, k=config.TOP_K)
    if not hits:
        return "No matching documents."
    return answer.format_sources(hits)


def merge_hits(*lists, k):
    """Interleave hit lists (agent query 1, user question 1, agent query 2, ...), skipping chunk ids already
    taken, until k hits. Not sorted by score: on a multi-part question the full question's hits would score
    higher and crowd out the agent's specific query, so each list keeps its seats."""
    merged, seen = [], set()
    for rank in range(max((len(hits) for hits in lists), default=0)):
        for hits in lists:
            if rank < len(hits) and hits[rank]["id"] not in seen:
                seen.add(hits[rank]["id"])
                merged.append(hits[rank])
                if len(merged) == k:
                    return merged
    return merged


# ---------------------------------------------------------------- tool 2: compare universities
def compare(names, topic, k=COMPARE_K):
    """The data behind compare_universities: one section per university, then one GENERAL section.

    Returns: [{"university": prefix or the name as given, "title": str, "hits": [...], "note": str or None}, ...]
    Each university's section uses ONLY its own chunks (never GENERAL). A university with no documents
    gets the note "no documents for <name>" and is not searched. GENERAL is searched once, at the end.
    """
    table = universities.load()
    have = set(guardrails.docs_universities())
    store = rag.get_store()
    sections = []
    for name in dict.fromkeys(names):
        prefix = universities.resolve(name, table)
        if prefix is None:
            sections.append({"university": name, "title": name, "hits": [],
                             "note": f"unknown university {name!r}; known: {', '.join(table)}"})
            continue
        title = f"{prefix}: {table[prefix]['name_en']}"
        if prefix not in have:
            sections.append({"university": prefix, "title": title, "hits": [],
                             "note": f"no documents for {table[prefix]['name_en']}"})
            continue
        hits = [hit for hit in rag.search(store, topic, k, university=prefix, include_general=False)
                if hit["score"] >= config.MIN_SCORE]
        sections.append({"university": prefix, "title": title, "hits": hits,
                         "note": None if hits else "no matching passages"})
    hits = [hit for hit in rag.search(store, topic, k, university=universities.GENERAL)
            if hit["score"] >= config.MIN_SCORE]
    sections.append({"university": universities.GENERAL, "title": "GENERAL (applies to all)", "hits": hits,
                     "note": None if hits else "no matching passages"})
    return sections


def compare_universities(universities, topic):
    """Side-by-side passages about one topic, one section per university, each labelled with chunk ids."""
    if not universities or not all(isinstance(name, str) for name in universities):
        raise ValueError("universities must be a non-empty list of names, e.g. [\"KSU\", \"KFUPM\"]")
    blocks = []
    for section in compare(universities, topic):
        body = section["note"] or answer.format_sources(section["hits"])
        blocks.append(f"== {section['title']} ==\n{body}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------- tool 3: admission score
def load_rules(path=None):
    """The rows of data/admission_rules.csv, numbers converted; the three weights must add up to 100."""
    with open(path or config.ADMISSION_RULES_FILE, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("hs_weight", "qudurat_weight", "tahsili_weight"):
            row[key] = float(row[key])
        row["min_score"] = float(row["min_score"]) if row["min_score"].strip() else None
        total = row["hs_weight"] + row["qudurat_weight"] + row["tahsili_weight"]
        if abs(total - 100) > 1e-9:
            raise ValueError(f"admission_rules.csv: weights for {row['university']}/{row['track']} add up to {total}")
    return rows


def normalize_track(track):
    return track.strip().lower().replace(" ", "_").replace("-", "_")


def program_matches(row, program):
    """A program matches a row when its name appears in the row's program or notes (case-insensitive):
    "Computer Science" matches the KSU "Engineering and Computer Science (academically distinguished)" row,
    whose notes list Computer Science."""
    return program.strip().lower() in f"{row['program']} {row['notes']}".lower()


def find_rules(rules, university, track=None, program=None):
    """Every rule that applies, one per track at most where possible:
    - only this university's rows, and only `track`'s rows when it is given;
    - with a program: in each track, the rows matching that program, else the track's row with no program;
    - without a program: all of them.
    Returns a list (empty when nothing applies)."""
    rows = [row for row in rules if row["university"] == university
            and (track is None or row["track"] == normalize_track(track))]
    if not program:
        return rows
    found = []
    for name in dict.fromkeys(row["track"] for row in rows):
        in_track = [row for row in rows if row["track"] == name]
        specific = [row for row in in_track if row["program"].strip() and program_matches(row, program)]
        found += specific or [row for row in in_track if not row["program"].strip()]
    return found


def evidence_chunk(rule, chunks):
    """The id of the first chunk of the rule's document that contains its evidence phrase, or None.
    "KSU_admission_criteria.pdf" is looked up as the clean corpus file KSU_admission_criteria.txt."""
    stem = Path(rule["source_file"]).stem
    phrase = " ".join(rule["evidence"].split())
    for chunk in chunks:
        if Path(chunk["source"]).stem == stem and phrase in " ".join(chunk["text"].split()):
            return chunk["id"]
    return None


def describe_rule(rule, high_school, qudurat, tahsili, chunks):
    """One rule applied to the scores: label, formula, verdict, source and the chunk id to cite."""
    score = round((rule["hs_weight"] * high_school + rule["qudurat_weight"] * qudurat
                   + rule["tahsili_weight"] * tahsili) / 100, 2)
    formula = (f"{rule['hs_weight']:g}% x {high_school:g} (high school) + {rule['qudurat_weight']:g}% x {qudurat:g} "
               f"(Qudurat) + {rule['tahsili_weight']:g}% x {tahsili:g} (Tahsili)")
    label = f"{rule['university']} {rule['track']}" + (f" ({rule['program']})" if rule["program"] else "")
    if rule["min_score"] is None:
        verdict = "competitive, no stated minimum"
    elif score >= rule["min_score"]:
        verdict = f"min {rule['min_score']:g}% -> PASS"
    else:
        verdict = f"min {rule['min_score']:g}% -> FAIL"
    page = f", page {rule['page']}" if rule["page"] else ""
    chunk_id = evidence_chunk(rule, chunks)
    cite = f"cite as [{chunk_id}]" if chunk_id else "evidence not found in the documents: do not cite"
    lines = [f"{label}: weighted score = {formula} = {score:g}%: {verdict}",
             f"  Source: {rule['source_file']}{page} ({rule['evidence']!r}); {cite}"]
    if rule["notes"]:
        lines.append(f"  Note: {rule['notes']}")
    return "\n".join(lines)


def admission_score(university, high_school, qudurat, tahsili, track=None, program=None):
    """Weighted admission score from the weights in data/admission_rules.csv, checked against each stated
    minimum. Scores are percentages (0-100). Without a track, every rule for the program is applied
    (e.g. KSU Medicine: direct admission AND academic excellence). Never guesses: a missing rule is said plainly."""
    prefix = universities.resolve(university)
    if prefix is None:
        return f"unknown university {university!r}; use one of: {', '.join(universities.load())}"
    for name, value in (("high_school", high_school), ("qudurat", qudurat), ("tahsili", tahsili)):
        if not 0 <= value <= 100:
            return f"{name} must be a percentage between 0 and 100 (got {value})"

    rules = load_rules()
    found = find_rules(rules, prefix, track, program)
    if not found:
        tracks = list(dict.fromkeys(row["track"] for row in rules if row["university"] == prefix))
        if not tracks:
            return f"No weights or minimums on file for {prefix}; quote passages with citations, do not compute."
        known = f"known tracks for {prefix}: {', '.join(tracks)}"
        asked = " ".join(part for part in (f"track {track!r}" if track else "", f"program {program!r}" if program else "") if part)
        return f"no rule found for {prefix} {asked}".rstrip() + f"; {known}. Do not guess the weights."
    chunks = rag.get_store()["chunks"]
    lines = [describe_rule(rule, high_school, qudurat, tahsili, chunks) for rule in found]
    note = unclassified_note(found, prefix, program)
    return "\n".join([note] + lines if note else lines)


def unclassified_note(found, prefix, program):
    """When a program was asked for but no rule names it, and the rules that apply instead set different
    minimums (Taibah: medical 95%, health 85%, other 70%, with no list of which program is which), say so
    instead of letting one minimum stand for the program. None otherwise."""
    if not program or len(found) < 2 or any(row["program"].strip() and program_matches(row, program) for row in found):
        return None
    if len({row["min_score"] for row in found}) < 2:
        return None
    return (f"The {prefix} documents do not say which of these categories {program!r} belongs to: all "
            f"{len(found)} minimums are listed. Tell the user that; do not pick one.")


def tracks_text():
    """'IAU: general; KSU: general, academic_excellence; ...' from admission_rules.csv (for the description)."""
    tracks = {}
    for row in load_rules():
        tracks.setdefault(row["university"], []).append(row["track"])
    return "; ".join(f"{uni}: {', '.join(dict.fromkeys(names))}" for uni, names in tracks.items())


# ---------------------------------------------------------------- tool 4: calculator
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def calculator(expression):
    """Work out an arithmetic expression such as '12 * (3 + 4)'.
    We never use eval(): it would let the LLM run any Python code it likes."""

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError(f"'{ast.unparse(node)}' is not allowed; use numbers and + - * / ** ( )")

    result = evaluate(ast.parse(expression, mode="eval").body)
    return round(result, 6) if isinstance(result, float) else result


# ---------------------------------------------------------------- the registry
TOOLS = {
    "search_docs": {
        "function": search_docs,
        "description": "Search the admission documents. Returns the most relevant passages, each labelled "
                       "with its chunk id. Optional university (e.g. \"KSU\") limits the search to that "
                       "university plus the general Qubool rules.",
        "args": {"query": str},
        "optional": {"university": str},
    },
    "compare_universities": {
        "function": compare_universities,
        "description": "Compare several universities on one topic, side by side (e.g. [\"KSU\", \"KFUPM\"], "
                       "\"English test requirement\"). One section per university plus a GENERAL section.",
        "args": {"universities": list, "topic": str},
    },
    "admission_score": {
        "function": admission_score,
        "description": "Weighted admission score (%) from high school, Qudurat and Tahsili percentages, with "
                       "the university's official weights, checked against its stated minimum. Leave track out "
                       "to get every rule for the program. Tracks: " + tracks_text() + ".",
        "args": {"university": str, "high_school": NUMBER, "qudurat": NUMBER, "tahsili": NUMBER},
        "optional": {"track": str, "program": str},
    },
    "calculator": {
        "function": calculator,
        "description": "Work out an arithmetic expression, e.g. '12 * (3 + 4)'.",
        "args": {"expression": str},
    },
}


def kind_name(kind):
    return "number" if kind == NUMBER else kind.__name__


def describe_registry(registry):
    """Describe any registry with the standard tool metadata shape (optional args end with '?')."""
    lines = []
    for name, tool in registry.items():
        args = [f"{arg}: {kind_name(kind)}" for arg, kind in tool["args"].items()]
        args += [f"{arg}?: {kind_name(kind)}" for arg, kind in tool.get("optional", {}).items()]
        lines.append(f"- {name}({', '.join(args)}): {tool['description']}")
    return "\n".join(lines)


def describe_tools():
    """Describe the Q&A agent's tools for its system prompt."""
    return describe_registry(TOOLS)


def validate_call(call, registry=None):
    """Check a tool call from the LLM before we run it.
    Returns None when it is fine, or an error message the LLM can read and fix."""
    registry = registry or TOOLS
    if not isinstance(call, dict):
        return "a tool call must be a JSON object"

    name = call.get("tool")
    if name not in registry:
        return f"unknown tool {name!r}; use one of: {', '.join(registry)}"

    args = call.get("args", {})
    if not isinstance(args, dict):
        return '"args" must be a JSON object'

    required = registry[name]["args"]
    optional = registry[name].get("optional", {})
    missing = [a for a in required if a not in args]
    extra = [a for a in args if a not in required and a not in optional]
    if missing:
        return f"missing argument(s): {', '.join(missing)}"
    if extra:
        return f"unknown argument(s): {', '.join(extra)}"

    for arg, value in args.items():
        kind = required.get(arg) or optional[arg]
        if value is None and arg in optional:
            continue  # an optional arg sent as null means "not given"
        if isinstance(value, bool) or not isinstance(value, kind):
            return f'"{arg}" must be a {kind_name(kind)}'

    return None


def run_tool(call, registry=None):
    """Run one (already validated) tool call. Errors inside the tool come back as text,
    so the agent can read them instead of crashing."""
    tool = (registry or TOOLS)[call["tool"]]
    args = {key: value for key, value in call.get("args", {}).items() if value is not None}
    try:
        return str(tool["function"](**args))
    except Exception as e:
        return f"Error from {call['tool']}: {e}"
