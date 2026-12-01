
import json
import time
from datetime import datetime

import answer
import config
import guardrails
import hunt
import llm
import rag
import tools
import universities

SYSTEM_PROMPT = """You are a Saudi university admission assistant. Use the tools to answer questions.
1. Call search_docs before answering a document question.
2. Cite sources like [KSU_admission_criteria.txt#3].
3. Answer "{i_dont_know}" when the tools cannot help.

{tools}

Rules:
- Use a tool when it helps; otherwise answer directly.
- Every answer based on search_docs, compare_universities or admission_score must include at least one citation like [file.txt#3], unless you answer "{i_dont_know}"
- You only have documents for: {universities}. Answer for universities that have documents; for any university without documents say "no documents for <name>". Never answer about it from memory or from GENERAL.
- Passages labelled "Saudi unified admission (Qubool)" apply to all universities. When your answer rests only on such a passage, say so ("Under the unified Qubool rules, which apply to all universities, ...") and never present it as the named university's own rule.
- A passage marked "(older cycle YYYY AH)" only supports that cycle. State the year explicitly and cite the passage. If current requirements cannot be verified, say so. Never use an older passage to calculate an admission score.
- When the question states a claim ("..., right?", "Is it true that ..."), check its scope against the passages (which university, which programs, which number) before agreeing.
- When a question names two or more universities, call compare_universities first, even if some of them have no documents (it reports those). For a weighted admission score, call admission_score (leave track out unless the user names one) and cite the chunk id it gives after "cite as"; never compute or guess weights yourself.
{selected}
Reply with ONE JSON object and nothing else:
- tool call: {"tool": "<tool name>", "args": {...}}
- answer:    {"answer": "<your answer>"}
"""


def system_prompt(university=None):
    """The prompt for one run. university: the prefix the user selected (None = all)."""
    table = universities.load()
    names = ", ".join(f"{table[p]['name_en']} ({p})" for p in guardrails.docs_universities())
    selected = ""
    if university:
        selected = (f"- The user selected {table[university]['name_en']} ({university}): search_docs only "
                    f"searches its documents and the general Qubool rules.\n")
    # .replace() is safer than .format(): the prompt is full of { } brackets
    return (SYSTEM_PROMPT.replace("{tools}", tools.describe_tools())
            .replace("{universities}", names)
            .replace("{selected}", selected)
            .replace("{i_dont_know}", answer.I_DONT_KNOW))


def parse_reply(text):
    """Read one JSON object from the model's reply."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("your reply has no JSON object")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("your JSON must be an object")
    if "answer" not in data and "tool" not in data:
        raise ValueError('your JSON needs an "answer" key or a "tool" key')
    return data


def log_event(event, **details):
    """Print a short line and keep a log file."""
    if config.VERBOSE:
        print(f"  [{event}] " + " | ".join(f"{key}={str(value)[:150]}" for key, value in details.items()))
    config.LOG_FILE.parent.mkdir(exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), "event": event, **details}
    with open(config.LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_conversation(question, *, system_prompt, history, max_steps, chat, parse_reply,
                     validate_call, run_tool, log_event, should_stop=None,
                     answer_guard=None, on_tool=None, trim_messages=None,
                     pinned_messages=1, unfinished_answer=None, history_for_result=None):
    """Run the shared JSON/tool-call loop with policy supplied by each caller."""
    started = time.monotonic()
    messages = [{"role": "system", "content": system_prompt}]
    messages += history
    messages.append({"role": "user", "content": question})

    result = {"question": question, "answer": None, "sources": [], "steps": 0,
              "tools_used": [], "stopped": None, "seconds": 0, "history": []}

    for step in range(1, max_steps + 1):
        stopped = should_stop(started, result) if should_stop else None
        if stopped:
            result["stopped"] = stopped
            break
        result["steps"] = step
        try:
            reply = chat(messages, log=lambda message: log_event("retry", message=message))
        except Exception as error:
            log_event("llm_error", step=step, error=str(error))
            result["stopped"] = "llm_error"
            break
        messages.append({"role": "assistant", "content": reply})

        try:
            action = parse_reply(reply)
        except ValueError as error:
            log_event("bad_json", step=step, reply=reply, error=str(error))
            messages.append({"role": "user", "content": f"Error: {error}. Reply with ONE JSON object."})
            continue

        if "answer" in action:
            retry_message = answer_guard(action, result, step) if answer_guard else None
            if retry_message:
                if result["stopped"] is not None:
                    break
                messages.append({"role": "user", "content": retry_message})
                continue
            if result["stopped"] is not None:
                break
            result["answer"] = str(action["answer"])
            result["stopped"] = "answer"
            break

        error = validate_call(action)
        if error:
            log_event("bad_tool_call", step=step, call=action, error=error)
            messages.append({"role": "user", "content": f"Error: {error}"})
            continue

        output = run_tool(action)
        result["tools_used"].append(action["tool"])
        if on_tool:
            on_tool(action, output, step, result)
        log_event("tool", step=step, call=action, result=output)
        messages.append({"role": "user", "content": f"Tool result: {output}"})
        if trim_messages:
            messages = trim_messages(messages, pinned_messages)

    if result["stopped"] is None:
        result["stopped"] = "max_steps"
    if result["answer"] is None:
        result["answer"] = (unfinished_answer(result["stopped"]) if unfinished_answer
                            else f"Stopped before finishing ({result['stopped']}).")
    result["seconds"] = round(time.monotonic() - started, 1)
    retained_history = history if history_for_result is None else history_for_result
    result["history"] = retained_history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": json.dumps({"answer": result["answer"]}, ensure_ascii=False)},
    ]
    log_event("finish", stopped=result["stopped"], steps=result["steps"],
              tools=result["tools_used"], seconds=result["seconds"], answer=result["answer"])
    return result


# What the user sees when the loop stops without an answer (never I_DONT_KNOW: that would be a lie).
STOP_MESSAGES = {
    "max_steps": "I needed more steps than allowed to answer this",
    "timeout": "it took too long",
    "llm_error": "the language model could not be reached",
}


def unfinished_answer(stopped):
    reason = STOP_MESSAGES.get(stopped, stopped)
    return f"Sorry, I could not finish this question: {reason}. Please try again, or ask a shorter question."


CITING_TOOLS = {"search_docs", "compare_universities", "admission_score"}  # their results carry chunk ids


def run_agent(question, history=None, university=None, chat=None):
    """Answer one question with the tools. Pass result["history"] to ask a follow-up.

    university: a university the user selected (prefix or name; None = all). search_docs then only
        searches it (plus GENERAL), and the guardrail refuses when it has no documents.
    chat: the LLM, chat(messages, log) -> reply text (None = llm.chat_with_retries). Tests pass a fake.
    Returns a dict with "answer", "sources" (cited chunk ids), "source_urls" ({chunk id: url}),
    "tools_used", "tool_outputs" ([{"tool", "output"}] in call order: the hunter checks numbers against
    them), "steps", "stopped", "seconds", "history".
    """
    history = history or []
    recent_history = history[-2 * config.MAX_HISTORY_TURNS:]

    refusal = guardrails.check(question, university)
    if refusal:
        log_event("guardrail", question=question, university=university, answer=refusal)
        return {"question": question, "answer": refusal, "sources": [], "source_urls": {}, "steps": 0,
                "tools_used": [], "tool_outputs": [], "stopped": "guardrail", "seconds": 0,
                "history": history + [{"role": "user", "content": question},
                                      {"role": "assistant",
                                       "content": json.dumps({"answer": refusal}, ensure_ascii=False)}]}
    prefix = universities.resolve(university) if university else None

    def should_stop(started, result):
        if time.monotonic() - started > config.AGENT_TIMEOUT_SECONDS:
            return "timeout"
        return None

    nudged = set()  # each answer problem is pointed out at most once, so the loop always ends
    tool_outputs = []
    chunks = None

    def citable_chunks(tools_used):
        nonlocal chunks
        if not CITING_TOOLS.intersection(tools_used):
            return {}
        if chunks is None:
            chunks = {chunk["id"]: chunk for chunk in rag.get_store()["chunks"]}
        return chunks

    def answer_guard(action, result, step):
        text = str(action["answer"])
        available = citable_chunks(result["tools_used"])
        cited = answer.cited_sources(text, available)
        passages = [available[chunk_id]["text"] for chunk_id in cited]
        unsupported = hunt.unsupported_numbers(text, passages, tool_outputs)
        if unsupported:
            problem = ("unsupported_number", f"These numbers are unsupported: {', '.join(unsupported)}. "
                       "Check the passages and tool results. Cite passages that support your numbers, or remove "
                       f'those numbers. If you cannot answer from the evidence, say "{answer.I_DONT_KNOW}".')
        else:
            problem = (guardrails.old_cycle_problem(text, passages)
                       or guardrails.answer_problem(question, text, result["tools_used"]))
        if problem:
            kind, message = problem
            if kind in {"unsupported_number", "old_cycle"} and (kind in nudged or step == config.MAX_STEPS):
                log_event("answer_guard", step=step, problem=kind, answer=text, fallback=answer.I_DONT_KNOW)
                action["answer"] = answer.I_DONT_KNOW
            elif kind not in nudged:
                nudged.add(kind)
                log_event("answer_guard", step=step, problem=kind, answer=text)
                return message
        return None

    def execute_tool(action):
        # The user's selection wins over the model's filter in search_docs ONLY: compare_universities and
        # admission_score name their universities on purpose (KSU selected, "compare KSU and KAU" must work).
        if prefix and action["tool"] == "search_docs":
            action = {**action, "args": {**action.get("args", {}), "university": prefix}}
        if action["tool"] == "search_docs":
            # Added after validation, so the model cannot set it: the user's own words also get searched.
            action = {**action, "args": {**action.get("args", {}), "user_question": question}}
        return tools.run_tool(action)

    def record_tool(action, output, step, result):
        tool_outputs.append({"tool": action["tool"], "output": str(output)})

    result = run_conversation(
        question,
        system_prompt=system_prompt(prefix),
        history=recent_history,
        max_steps=config.MAX_STEPS,
        chat=chat or (lambda messages, log: llm.chat_with_retries(messages, log=log)),
        parse_reply=parse_reply,
        validate_call=tools.validate_call,
        run_tool=execute_tool,
        log_event=log_event,
        should_stop=should_stop,
        answer_guard=answer_guard,
        on_tool=record_tool,
        history_for_result=history,
        unfinished_answer=unfinished_answer,
    )
    result["tool_outputs"] = tool_outputs
    chunks = citable_chunks(result["tools_used"])
    result["sources"] = answer.cited_sources(result["answer"], chunks)
    result["source_urls"] = {chunk_id: chunks[chunk_id]["url"] for chunk_id in result["sources"]}
    return result
