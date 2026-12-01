"""
harness.py - a coding harness for working on this RAG system.

You ask it for something in plain English; it reads the code, edits it, runs the checks, and
tells you what it did. The model never touches the filesystem itself: it replies with one JSON
object, and this file validates the request, runs it inside the repo, and sends the result back.

    python harness.py "Explain how rag.py builds the index"
    python harness.py --print-prompt        # see exactly what the model is told

    import harness
    result = harness.run_agent("Explain how rag.py builds the index")
    print(result["answer"])

One request per run: each run starts fresh. Every step is printed while it works and logged
to logs/harness.jsonl. Review what it changed with `git diff rag.py`; undo with `git restore rag.py`.
It shares the conversation loop in agent.py with the Q&A agent. This harness
supplies its own coding tools, context limits, and verification policy.

Why this harness is optimized for building RAG:
- the prompt states the RAG target (load -> chunk -> embed -> index -> retrieve ->
  answer with citations -> "I don't know") so the model keeps the goal in view
- the tools are the ones a coding agent needs: list, read, write, edit, run a check
- file reads and command output are capped, so the context stays small
- every tool error comes back as data the model can fix on the next step
- the loop stops on an answer, a step limit, a timeout, or an LLM error
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import agent
import config
import llm
import tools

# ---------------------------------------------------------------- settings
WORKSPACE = config.ROOT.resolve()  # the agent may only touch files inside this folder
MAX_STEPS = 30                     # a coding task needs more room than one Q&A turn
MAX_BLOCKED_ANSWERS = 3            # stop when it tries to finish this often without a passing check
TIMEOUT_SECONDS = 600              # give up on the whole task after this many seconds
MAX_HISTORY_MESSAGES = 10          # earlier messages kept for a follow-up task
MAX_CONTEXT_CHARS = 60_000         # hard cap on the conversation sent to the model
MAX_FILE_CHARS = 20_000            # cap on one read_file result
MAX_OUTPUT_CHARS = 4_000           # cap on one run_command result
COMMAND_TIMEOUT_SECONDS = 120      # cap on one command
# Longest reply the model may write in one step. run_agent() uses it while a task runs,
# then puts config.MAX_OUTPUT_TOKENS back.
# (agent.py uses config.MAX_OUTPUT_TOKENS; coding replies carry whole functions, so this is larger.)
MAX_REPLY_TOKENS = 8_000
VERBOSE = True
LOG_FILE = config.ROOT / "logs" / "harness.jsonl"

# No shell: the model passes argv as a list, and only these programs are allowed.
ALLOWED_COMMANDS = {"python", "python3", "pytest", "git"}
GIT_READ_ONLY = {"status", "diff", "log", "show", "rev-parse"}
# Read-only git only: adding "branch" would let the model create AND delete branches.
# Some options write files even in a read-only subcommand, e.g. `git diff --output=<file>`,
# so run_command() blocks these:
GIT_BLOCKED_OPTIONS = ("--output",)
PYTHON_NAMES = {"python", "python3"}
# "python" runs as sys.executable: the same interpreter and .venv as the harness.
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", ".venv-win"}
BLOCKED_FILES = {".env", ".env.local"}

# RAG-specific policy: the corpus and the evaluation set are read-only. The model may
# read them, but it may not change the data to make a check pass.
READ_ONLY_PATHS = ("data", "eval")

# The checks the model may run. run_check() returns a compact summary, so a failing run
# does not flood the context window. ("python" here becomes sys.executable.)
CHECKS = {
    "eval": ["python", "scripts/check_hunt.py"],
    "search": ["python", "scripts/check_search.py"],
    "agent": ["python", "scripts/check_agent.py"],
}

# A RAG harness should not trust "I changed it, it works". After the last edit, the
# model must run a check and see it pass before it may answer.
REQUIRE_CHECK_AFTER_EDIT = True

# Safety note: the workspace guard and the command allowlist are guard rails,
# not an OS sandbox. `python` can still do anything the current user can do. Run the
# harness on a scratch checkout, and review the changes before you commit them.

SYSTEM_PROMPT = """You are a senior AI engineer working inside this repository:
{root}

Your job is to improve this RAG system (a Saudi university admission assistant). The target:
- load the documents in config.CORPUS_DIR,
- split them into overlapping chunks,
- embed the chunks and build a searchable index,
- retrieve the best chunks for a question,
- answer only from those chunks, with citations like [KSU_admission_criteria.txt#3],
- say "I don't know" when the documents do not contain the answer.

Work like an engineer:
1. Inspect before you edit: list_files, then read_file the files you need.
2. Make one small change at a time: exactly ONE tool call per reply. The harness runs only the first.
   With edit_file, put the whole block you replace in "old", so no old code is left behind.
   Read the function again after editing it.
3. Run the check the request names; otherwise the one that fits ('eval', 'search' or 'agent').
   Read the summary: a FAIL line says what broke.
4. Repeat until the check passes, then stop and summarize.

Rules:
- Never edit data/ or eval/: the harness makes them read-only. Never edit tests to make a check pass.
- Never weaken the citation or "I don't know" rules.
- Keep the code plain Python; do not add a framework.
- Stay inside {root}. Never read or write outside it.
- run_command only accepts these programs: {commands}. Pass argv as a list, never a shell string.
- After your last edit, run a check and see it pass before you answer.
- Follow the docstring and the comments of each function exactly: they are the specification. The harness rejects an answer that comes after an unverified edit.
- Use ask_rag to try the system on a real question when you need to see retrieval and citations.
- Keep the conversation small: do not paste whole files back to me.

Tools:
{tools}

Reply with ONE JSON object and nothing else.
To use a tool: {"tool": "<tool name>", "args": {...}}
To finish:     {"answer": "<what you changed and which checks passed>"}

Examples:
Task: What files are in the repo?
Reply: {"tool": "list_files", "args": {"path": "."}}
Task: Show me rag.py.
Reply: {"tool": "read_file", "args": {"filename": "rag.py"}}
Task: Change search_docs in rag.py.
Reply: {"tool": "read_file", "args": {"filename": "rag.py"}}
Task: The edit is in place. Run the evaluation.
Reply: {"tool": "run_check", "args": {"name": "eval"}}
Task: Did the answer cite a source?
Reply: {"tool": "ask_rag", "args": {"question": "What is the minimum high school GPA for KSU?"}}
Task: Done.
Reply: {"answer": "Changed search_docs in rag.py; the eval check passes."}"""


# ---------------------------------------------------------------- workspace guard
def resolve_path(filename, write=False):
    """Turn a model-supplied path into an absolute path inside WORKSPACE.
    Raises ValueError for anything that escapes the repository, points at secrets, or
    (for writes) tries to change the corpus or the evaluation set."""
    path = Path(filename)
    full = (path if path.is_absolute() else WORKSPACE / path).resolve()
    try:
        relative = full.relative_to(WORKSPACE)
    except ValueError:
        raise ValueError(f"path must stay inside {WORKSPACE}: {filename}") from None
    if any(part in SKIP_DIRS for part in relative.parts):
        raise ValueError(f"path is not part of the project files: {filename}")
    if full.name in BLOCKED_FILES:
        raise ValueError(f"refusing to touch a secrets file: {filename}")
    if write:
        posix = relative.as_posix()
        if any(posix == read_only or posix.startswith(read_only + "/") for read_only in READ_ONLY_PATHS):
            raise ValueError(f"{posix} is read-only: do not change the corpus or the evaluation set")
    return full


# ---------------------------------------------------------------- tools
def list_files(path="."):
    """List the entries in a project directory."""
    folder = resolve_path(path)
    if not folder.is_dir():
        return {"ok": False, "error": f"not a directory: {path}"}
    entries = [
        {"name": entry.name + ("/" if entry.is_dir() else ""),
         "type": "dir" if entry.is_dir() else "file"}
        for entry in sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        if entry.name not in SKIP_DIRS and entry.name not in BLOCKED_FILES
    ]
    return {"ok": True, "path": str(folder.relative_to(WORKSPACE)) or ".", "entries": entries}


def read_file(filename):
    """Read a UTF-8 file inside the project, capped so one file cannot flood the context.
    Returns the raw text, so the model can copy an exact `old` string into edit_file."""
    file = resolve_path(filename)
    if not file.is_file():
        return {"ok": False, "error": f"not a file: {filename}"}
    text = file.read_text(encoding="utf-8", errors="replace")
    return {
        "ok": True,
        "path": str(file.relative_to(WORKSPACE)),
        "lines": len(text.splitlines()),
        "truncated": len(text) > MAX_FILE_CHARS,
        "content": text[:MAX_FILE_CHARS],
    }


def write_file(filename, content):
    """Create or replace a UTF-8 file inside the project. The corpus and the evaluation
    set are read-only."""
    file = resolve_path(filename, write=True)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")
    return {"ok": True, "path": str(file.relative_to(WORKSPACE)),
            "bytes": len(content.encode("utf-8"))}


def edit_file(filename, old, new):
    """Replace exactly one occurrence of `old` with `new`.
    Refusing an ambiguous edit is safer than guessing which one the model meant.
    The corpus and the evaluation set are read-only."""
    file = resolve_path(filename, write=True)
    if not file.is_file():
        return {"ok": False, "error": f"not a file: {filename}"}
    text = file.read_text(encoding="utf-8")
    count = text.count(old)
    if count == 0:
        return {"ok": False, "error": "old text not found; read the file again and copy the exact text"}
    if count > 1:
        return {"ok": False, "error": f"old text appears {count} times; include more surrounding context"}
    file.write_text(text.replace(old, new, 1), encoding="utf-8")
    return {"ok": True, "path": str(file.relative_to(WORKSPACE)),
            "bytes": len(new.encode("utf-8"))}


def run_command(argv, limit=MAX_OUTPUT_CHARS):
    """Run an allowlisted program inside the workspace, without a shell.
    Long output keeps its start and its END: errors and summaries are printed last."""
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) for part in argv):
        return {"ok": False, "error": "argv must be a non-empty list of strings"}
    program = Path(argv[0]).name
    if program not in ALLOWED_COMMANDS:
        return {"ok": False, "error": f"command not allowed: {argv[0]}; allowed: {sorted(ALLOWED_COMMANDS)}"}
    if program == "git" and (len(argv) < 2 or argv[1] not in GIT_READ_ONLY):
        return {"ok": False, "error": f"only read-only git subcommands are allowed: {sorted(GIT_READ_ONLY)}"}
    if program == "git" and any(part.startswith(GIT_BLOCKED_OPTIONS) for part in argv[2:]):
        return {"ok": False, "error": f"git options that write files are not allowed: {', '.join(GIT_BLOCKED_OPTIONS)}"}
    if program in PYTHON_NAMES:
        argv = [sys.executable, *argv[1:]]  # the harness's own Python (see PYTHON_NAMES)
    try:
        completed = subprocess.run(
            argv, cwd=WORKSPACE, capture_output=True, text=True,
            timeout=COMMAND_TIMEOUT_SECONDS, shell=False,
        )
    except FileNotFoundError:
        return {"ok": False, "error": f"command not found: {argv[0]}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"command timed out after {COMMAND_TIMEOUT_SECONDS}s"}
    output = (completed.stdout + completed.stderr).strip()
    if limit and len(output) > limit:
        head = limit // 4
        output = (output[:head] + f"\n... ({len(output) - limit} chars cut from the middle) ...\n"
                  + output[-(limit - head):])
    return {"ok": completed.returncode == 0, "exit_code": completed.returncode,
            "output": output or "(no output)"}


def run_check(name):
    """Run one of the CHECKS and return only the lines that matter.
    This is the RAG-specific part: the harness knows how this repo is verified."""
    if name not in CHECKS:
        return {"ok": False, "error": f"unknown check {name!r}; use one of: {', '.join(CHECKS)}"}
    result = run_command(CHECKS[name], limit=None)  # filter the FULL output: the FAIL line is near the end
    output = result.get("output", "")
    markers = ("PASS", "FAIL", "TODO", "passed", "failed", "Passed", "Error", "error")
    summary = "\n".join(line for line in output.splitlines() if any(marker in line for marker in markers))
    return {
        "ok": result.get("ok", False),
        "check": name,
        "exit_code": result.get("exit_code"),
        "summary": (summary or output)[-3000:],
    }


def ask_rag(question):
    """Ask the RAG system a question and return its answer and cited sources.
    The fastest way to see whether retrieval and citations actually work."""
    try:
        import answer
        import rag
        result = answer.answer_question(rag.get_store(), question)
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    return {"ok": True, "question": question,
            "answer": result.get("answer"), "sources": result.get("sources", [])}


# ---------------------------------------------------------------- registry
TOOLS = {
    "list_files": {
        "function": list_files,
        "description": "List the entries in a project directory. Start with path '.'.",
        "args": {"path": str},
    },
    "read_file": {
        "function": read_file,
        "description": "Read a UTF-8 file inside the project. The content is the raw text for edit_file.",
        "args": {"filename": str},
    },
    "write_file": {
        "function": write_file,
        "description": "Create or replace a UTF-8 file inside the project.",
        "args": {"filename": str, "content": str},
    },
    "edit_file": {
        "function": edit_file,
        "description": "Replace one exact piece of text in an existing file. Prefer this over write_file.",
        "args": {"filename": str, "old": str, "new": str},
    },
    "run_command": {
        "function": run_command,
        "description": "Run an allowlisted program in the project root, e.g. python scripts/check_search.py.",
        "args": {"argv": list},
    },
    "run_check": {
        "function": run_check,
        "description": "Run a check: 'eval' (the hallucination hunter's grader, no API calls), 'search' (index + filter) or 'agent' (tools + guardrail). Run the check the request names, after every edit.",
        "args": {"name": str},
    },
    "ask_rag": {
        "function": ask_rag,
        "description": "Ask the RAG system a question and see its answer and cited sources.",
        "args": {"question": str},
    },
}


def describe_tools():
    """One line per tool, for the system prompt."""
    return tools.describe_registry(TOOLS)


def validate_call(call):
    """Check a tool call before running it. Returns None when it is fine, or a message
    the model can read and fix."""
    if not isinstance(call, dict):
        return "a tool call must be a JSON object"
    name = call.get("tool")
    if name not in TOOLS:
        return f"unknown tool {name!r}; use one of: {', '.join(TOOLS)}"
    args = call.get("args", {})
    if not isinstance(args, dict):
        return '"args" must be a JSON object'
    expected = TOOLS[name]["args"]
    missing = [arg for arg in expected if arg not in args]
    extra = [arg for arg in args if arg not in expected]
    if missing:
        return f"missing argument(s): {', '.join(missing)}"
    if extra:
        return f"unknown argument(s): {', '.join(extra)}"
    for arg, kind in expected.items():
        value = args[arg]
        if kind is list:
            if not isinstance(value, list) or not all(isinstance(part, str) for part in value):
                return f'"{arg}" must be a list of strings'
        elif not isinstance(value, kind):
            return f'"{arg}" must be a {kind.__name__}'
    return None


def run_tool(call):
    """Run one validated tool call. Tool errors come back as JSON data, so the loop
    can send them to the model instead of crashing."""
    try:
        output = TOOLS[call["tool"]]["function"](**call["args"])
    except Exception as error:
        output = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    return json.dumps(output, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- prompt and protocol
def system_prompt():
    return (SYSTEM_PROMPT
            .replace("{root}", str(WORKSPACE))
            .replace("{commands}", ", ".join(sorted(ALLOWED_COMMANDS)))
            .replace("{tools}", describe_tools()))

def parse_reply(text):
    """Read the model's reply as one JSON object. Raises ValueError with a useful
    message when the reply is not one (the loop sends that message back)."""
    start = text.find("{")
    if start == -1:
        raise ValueError("your reply has no JSON object")
    try:
        # raw_decode reads the FIRST object and ignores the rest: a model that writes several
        # tool calls at once gets the first one run, instead of a "broken JSON" error for all.
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as error:
        raise ValueError(f"your JSON is broken ({error.msg})") from None
    if not isinstance(data, dict) or ("answer" not in data and "tool" not in data):
        raise ValueError('your JSON needs an "answer" key or a "tool" key')
    return data


# ---------------------------------------------------------------- observability
def log_event(event, **details):
    """Print one short line and append one JSON line to LOG_FILE."""
    if VERBOSE:
        print(f"  [{event}] " + " | ".join(f"{key}={str(value)[:150]}" for key, value in details.items()))
    LOG_FILE.parent.mkdir(exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), "event": event, **details}
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def trim_messages(messages, pinned=1):
    """Keep the first `pinned` messages and the newest others under MAX_CONTEXT_CHARS.
    run_agent() pins the system prompt, the history and the task, so the model never
    loses its goal. Never start with an orphan tool result: the model needs the request
    that caused it.
    Short Q&A turns need only pinned=1; long coding tasks pin the task too (run_agent() does),
    so the model keeps its goal after old tool output is trimmed away."""
    head, rest = messages[:pinned], messages[pinned:]
    kept, total = [], 0
    for message in reversed(rest):
        size = len(message.get("content", ""))
        if kept and total + size > MAX_CONTEXT_CHARS:
            break
        kept.append(message)
        total += size
    kept.reverse()
    if kept and kept[0]["role"] == "user" and kept[0]["content"].startswith("Tool result:"):
        kept.pop(0)
    return head + kept


# ---------------------------------------------------------------- the loop
def run_agent(task, history=None):
    """Give the model one coding task and run the tool loop until it answers.
    Returns a dict with: question, answer, sources (files changed), steps,
    tools_used, stopped, seconds, history."""
    # llm.chat() reads config.MAX_OUTPUT_TOKENS on every call. Raise it for this task only,
    # and put the Q&A value back afterwards (see MAX_REPLY_TOKENS).
    qa_limit = config.MAX_OUTPUT_TOKENS
    config.MAX_OUTPUT_TOKENS = max(qa_limit, MAX_REPLY_TOKENS)
    try:
        return _run_task(task, history)
    finally:
        config.MAX_OUTPUT_TOKENS = qa_limit


def _run_task(task, history):
    recent_history = (history or [])[-MAX_HISTORY_MESSAGES:]
    log_event("task", task=task, provider=config.LLM_PROVIDER,
              model=config.PROVIDERS[config.LLM_PROVIDER]["model"])

    last_edit_step = 0
    last_check = {"name": None, "ok": False, "step": 0}
    blocked = 0  # answers refused because no check passed after the last edit

    def should_stop(started, result):
        return "timeout" if time.monotonic() - started > TIMEOUT_SECONDS else None

    def answer_guard(action, result, step):
       
        nonlocal blocked
        if not (REQUIRE_CHECK_AFTER_EDIT and last_edit_step
                and not (last_check["ok"] and last_check["step"] > last_edit_step)):
            return None
        log_event("blocked_answer", step=step, last_edit_step=last_edit_step, last_check=last_check)
        blocked += 1
        if blocked >= MAX_BLOCKED_ANSWERS:
            result["stopped"] = "stuck"
            result["answer"] = (f"Stopped: tried to finish {blocked} times, but check "
                                f"{last_check['name']!r} did not pass after the last edit. Run it yourself "
                                f"and read the FAIL line.")
            return None
        return ("Error: you edited the code after your last check. "
                "Run the check for this request and make it pass before you answer.")

    def record_tool_result(action, output, step, result):
        nonlocal last_edit_step, last_check
        try:
            tool_result = json.loads(output)
        except json.JSONDecodeError:
            tool_result = {}
        if action["tool"] in ("write_file", "edit_file") and tool_result.get("ok"):
            result["sources"].append(action["args"].get("filename"))
            last_edit_step = step
        if action["tool"] == "run_check":
            last_check = {"name": action["args"].get("name"), "ok": bool(tool_result.get("ok")), "step": step}

    result = agent.run_conversation(
        task,
        system_prompt=system_prompt(),
        history=recent_history,
        max_steps=MAX_STEPS,
        chat=lambda messages, log: llm.chat_with_retries(messages, log=log),
        parse_reply=parse_reply,
        validate_call=validate_call,
        run_tool=run_tool,
        log_event=log_event,
        should_stop=should_stop,
        answer_guard=answer_guard,
        on_tool=record_tool_result,
        trim_messages=trim_messages,
        pinned_messages=2 + len(recent_history),
        history_for_result=history or [],
        unfinished_answer=lambda stopped: f"Stopped before finishing ({stopped}).",
    )
    result["sources"] = list(dict.fromkeys(source for source in result["sources"] if source))
    return result


# ---------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="A coding harness that builds the RAG system in this repo.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("task", nargs="?", help="the coding task, in plain English")
    parser.add_argument("--print-prompt", action="store_true", help="print the system prompt and exit")
    parser.add_argument("--quiet", action="store_true", help="hide the per-step log lines")
    parser.add_argument("--provider", choices=sorted(config.PROVIDERS),
                        help="LLM provider (default: LLM_PROVIDER in config.py)")
    parser.add_argument("--model", help="model name for the chosen provider")
    args = parser.parse_args(argv)

    if args.provider:
        config.LLM_PROVIDER = args.provider
    if args.model:
        config.PROVIDERS[config.LLM_PROVIDER]["model"] = args.model

    global VERBOSE
    VERBOSE = not args.quiet
    if args.print_prompt:
        print(system_prompt())
        return 0

    task = args.task or input("task> ").strip()
    if not task:
        parser.error("give a task, or run with --print-prompt")
    result = run_agent(task)
    print(f"\n{result['answer']}")
    return 0 if result["stopped"] == "answer" else 1


if __name__ == "__main__":
    sys.exit(main())
