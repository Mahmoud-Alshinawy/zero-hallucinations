"""
check_agent.py - checks for the Phase B tools, the guardrail and the agent loop. No API calls: the LLM is
replaced by a scripted fake, so every run gives the same result. Plain PASS/FAIL, exit code 1 on any FAIL.

    python scripts/check_agent.py

For a run against the real LLM, use scripts/smoke_live.py (costs API calls, not in harness CHECKS).
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent  # noqa: E402
import answer  # noqa: E402
import config  # noqa: E402
import guardrails  # noqa: E402
import llm  # noqa: E402
import rag  # noqa: E402
import tools  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def fake_chat(replies):
    """A fake LLM: returns the scripted replies in order. A reply may be a function of the messages."""
    seen = []

    def chat(messages, log=None):
        seen.append(messages[-1]["content"])
        reply = replies[min(len(seen), len(replies)) - 1]
        reply = reply(messages) if callable(reply) else reply
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    chat.seen = seen
    return chat


def no_llm(messages, log=None):
    raise AssertionError("the LLM must not be called")


def readable(text):
    return isinstance(text, str) and text.strip() and "Traceback" not in text


def check_validate_call():
    v = tools.validate_call
    base = {"university": "KSU", "high_school": 90, "qudurat": 80, "tahsili": 85}
    check("validate: required args only", v({"tool": "admission_score", "args": base}) is None)
    check("validate: optional args given", v({"tool": "admission_score",
                                             "args": {**base, "track": "direct_admission", "program": "Nursing"}}) is None)
    check("validate: optional arg null", v({"tool": "search_docs", "args": {"query": "x", "university": None}}) is None)
    check("validate: float accepted for a number", v({"tool": "admission_score", "args": {**base, "qudurat": 80.5}}) is None)
    error = v({"tool": "admission_score", "args": {**base, "qudurat": True}})
    check("validate: bool rejected for a number", error == '"qudurat" must be a number', error)
    error = v({"tool": "admission_score", "args": {**base, "program": 3}})
    check("validate: wrong optional type", error == '"program" must be a str', error)
    error = v({"tool": "search_docs", "args": {"query": "x", "uni": "KSU"}})
    check("validate: unknown arg", error == "unknown argument(s): uni", error)
    error = v({"tool": "compare_universities", "args": {"topic": "x"}})
    check("validate: missing required arg", error == "missing argument(s): universities", error)


def check_admission_score():
    s = tools.admission_score
    cases = [
        (dict(university="IAU", track="general"), (90, 80, 85),
         ["= 85%: competitive, no stated minimum", "IAU_acceptance_procedure.txt", "cite as [IAU_acceptance_procedure.txt#"]),
        (dict(university="KSU", track="direct_admission"), (90, 80, 85),
         ["= 85%: competitive, no stated minimum", "KSU_admission_criteria.pdf, page 6", "cite as [KSU_admission_criteria.txt#"]),
        (dict(university="KSU", track="academic_excellence", program="Medicine and Surgery"), (95, 90, 92),
         ["(Medicine and Surgery)", "= 92.3%: min 95% -> FAIL", "page 7"]),
        (dict(university="KSU", track="academic_excellence", program="Computer Science"), (98, 95, 96),
         ["(Engineering and Computer Science (academically distinguished))", "= 96.3%: min 90% -> PASS",
          "cite as [KSU_bachelor_programs_2026_2027.txt#"]),
        (dict(university="KFUPM", track="primary"), (99, 80, 70), ["= 75%", "uses KFUPM's own Tahsili test", "page 3"]),
        (dict(university="KFUPM", track="Vacancies"), (90, 80, 70), ["= 77%", "national Tahsili"]),
        (dict(university="King Saud University", track="direct admission"), (100, 100, 100), ["KSU direct_admission", "= 100%"]),
    ]
    for kwargs, (hs, q, t), expected in cases:
        out = s(high_school=hs, qudurat=q, tahsili=t, **kwargs)
        missing = [e for e in expected if e not in out]
        check(f"admission_score {kwargs}", not missing, f"missing {missing}" if missing else out.splitlines()[0])

    # no track: every rule for the program
    out = s("KSU", 95, 90, 92, program="Medicine")
    lines = [line for line in out.splitlines() if not line.startswith("  ")]
    check("admission_score KSU Medicine, no track -> 2 rules", len(lines) == 2
          and "KSU direct_admission: " in lines[0] and "competitive, no stated minimum" in lines[0]
          and "(Medicine and Surgery)" in lines[1] and "min 95% -> FAIL" in lines[1], " / ".join(lines))
    out = s("KSU", 90, 80, 85, program="Nursing")
    lines = [line for line in out.splitlines() if not line.startswith("  ")]
    check("admission_score KSU Nursing, no track -> direct admission only",
          len(lines) == 1 and "direct_admission" in lines[0], " / ".join(lines))
    out = s("KSU", 98, 95, 96, program="Software Engineering")
    check("admission_score KSU Software Engineering -> 90% rule too", "min 90% -> PASS" in out
          and "Medicine" not in out, out.splitlines()[-1])

    out = s("KAU", 90, 80, 85)
    check("admission_score KAU -> no weights or minimums on file",
          out == "No weights or minimums on file for KAU; quote passages with citations, do not compute.", out)
    out = s("KFUPM", 90, 80, 85, track="sat")
    check("admission_score KFUPM sat -> no rule + known tracks", "known tracks for KFUPM: primary, vacancies" in out, out)
    out = s("KSU", 90, 80, 85, track="academic_excellence", program="Nursing")
    check("admission_score KSU excellence Nursing -> no rule", out.startswith("no rule found"), out)
    out = s("XYZ", 90, 80, 85)
    check("admission_score unknown university", out.startswith("unknown university"), out)
    out = s("KSU", 120, 80, 85)
    check("admission_score score over 100", "between 0 and 100" in out, out)


def check_evidence():
    """Every rule's evidence phrase must be in a chunk of its own document: that chunk is what gets cited."""
    chunks = rag.get_store()["chunks"]
    for rule in tools.load_rules():
        chunk_id = tools.evidence_chunk(rule, chunks)
        check(f"evidence {rule['university']}/{rule['track']}/{rule['program'] or '-'}", chunk_id is not None,
              chunk_id or f"{rule['evidence']!r} not found in {rule['source_file']}")


def check_search_and_compare():
    store = rag.get_store()
    every = store["collection"].count()
    found = {hit["university"] for hit in rag.search(store, "admission", every, university="KSU", include_general=False)}
    check("rag include_general=False -> only KSU", found == {"KSU"}, sorted(found))
    found = {hit["university"] for hit in rag.search(store, "admission", every, university="GENERAL")}
    check("rag university=GENERAL -> only GENERAL", found == {"GENERAL"}, sorted(found))

    out = tools.search_docs("admission requirements", university="KAUST")
    check("search_docs tool KAUST -> refusal", out.startswith(answer.I_DONT_KNOW), out)

    sections = tools.compare(["KSU", "KAUST", "kfupm"], "English test requirement")
    by_uni = {section["university"]: section for section in sections}
    check("compare: 3 columns + GENERAL", list(by_uni) == ["KSU", "KAUST", "KFUPM", "GENERAL"], list(by_uni))
    check("compare: KSU column only KSU chunks", by_uni["KSU"]["hits"] and
          all(h["university"] == "KSU" for h in by_uni["KSU"]["hits"]))
    check("compare: KFUPM column only KFUPM chunks", by_uni["KFUPM"]["hits"] and
          all(h["university"] == "KFUPM" for h in by_uni["KFUPM"]["hits"]))
    check("compare: KAUST column says no documents, no hits",
          by_uni["KAUST"]["note"] == "no documents for King Abdullah University of Science and Technology"
          and not by_uni["KAUST"]["hits"], by_uni["KAUST"]["note"])
    check("compare: GENERAL section only GENERAL chunks",
          all(h["university"] == "GENERAL" for h in by_uni["GENERAL"]["hits"]))
    text = tools.compare_universities(["KSU", "KAUST"], "English test requirement")
    kaust_block = text.split("== KAUST")[1].split("\n\n== ")[0]
    check("compare_universities: KAUST block has no passages", "[" not in kaust_block, kaust_block.strip())


def check_agent_loop():
    # 1. a forced tool error: the model sees the error and still gives a readable answer
    original = tools.TOOLS["calculator"]["function"]

    def broken(expression):
        raise RuntimeError("forced failure")

    tools.TOOLS["calculator"]["function"] = broken
    try:
        chat = fake_chat([{"tool": "calculator", "args": {"expression": "1 + 1"}},
                          {"answer": "The calculator failed, so I cannot give the number."}])
        result = agent.run_agent("What is 1 + 1?", chat=chat)
        check("forced tool error reaches the model", "Error from calculator: forced failure" in chat.seen[1])
        check("forced tool error -> readable answer", result["stopped"] == "answer" and readable(result["answer"]),
              result["answer"])
        # the same broken tool, and a model that never stops calling it
        result = agent.run_agent("What is 1 + 1?", chat=fake_chat([{"tool": "calculator", "args": {"expression": "1"}}]))
        check("step limit -> readable answer", result["stopped"] == "max_steps" and result["steps"] == config.MAX_STEPS
              and result["answer"].startswith("Sorry, I could not finish this question"), result["answer"])
    finally:
        tools.TOOLS["calculator"]["function"] = original

    # 2. the LLM itself fails
    result = agent.run_agent("Hello?", chat=fake_chat([ConnectionError("offline")]))
    check("LLM error -> readable answer", result["stopped"] == "llm_error" and readable(result["answer"]),
          result["answer"])

    # 3. the guardrail: no LLM call, no search
    for question, university in [("What GPA does KAUST require?", None),
                                 ("ما شروط القبول في جامعة الملك عبدالله للعلوم والتقنية؟", None),
                                 ("What are the admission requirements?", "KAUST"),
                                 ("What are the admission requirements?", "XYZ")]:
        result = agent.run_agent(question, university=university, chat=no_llm)
        ok = (result["answer"].startswith(answer.I_DONT_KNOW) and "I only have documents for" in result["answer"]
              and result["tools_used"] == [] and result["stopped"] == "guardrail")
        check(f"guardrail: {question[:40]!r} university={university}", ok, result["answer"])
    result = agent.run_agent("Compare KSU and KAUST", chat=fake_chat([{"answer": "x"}]))
    check("guardrail lets a KSU + KAUST question through", result["stopped"] == "answer")

    # 4. a selected university wins over the model's own filter; cited sources get urls
    def cite_first(messages):
        first_id = messages[-1]["content"].split("[", 1)[1].split("]", 1)[0]
        return {"answer": f"See [{first_id}]."}

    chat = fake_chat([{"tool": "search_docs", "args": {"query": "admission requirements", "university": "KFUPM"}},
                      cite_first])
    result = agent.run_agent("What are the admission requirements?", university="KSU", chat=chat)
    ids = [part.split("]")[0] for part in chat.seen[1].split("[")[1:]]
    check("selected university overrides the model's filter",
          ids and all(i.startswith(("KSU_", "GENERAL_")) for i in ids), ids)
    # 5. ...but NOT in compare_universities: with KSU selected, "compare KSU and KAU" still shows KAU
    chat = fake_chat([{"tool": "compare_universities", "args": {"universities": ["KSU", "KAU"], "topic": "admission requirements"}},
                      {"answer": "done"}])
    selected = agent.run_agent("Compare KSU and KAU admission requirements", university="KSU", chat=chat)
    kau_block = chat.seen[1].split("== KAU:")[1].split("\n\n== ")[0] if "== KAU:" in chat.seen[1] else ""
    check("selected KSU does not filter compare_universities", "[KAU_" in kau_block, kau_block[:80])

    # 6. the answer guard: a multi-university question must use compare_universities; "no documents for"
    #    is only allowed for universities that really have none. Each problem is pointed out once.
    chat = fake_chat([{"answer": "no documents for KAUST"},
                      {"tool": "compare_universities", "args": {"universities": ["KSU", "KAUST"], "topic": "admission"}},
                      {"answer": "KSU: see the passages; no documents for KAUST."}])
    guarded = agent.run_agent("Compare KSU and KAUST", chat=chat)
    check("answer guard: compare question -> compare_universities called",
          "compare_universities" in chat.seen[1] and guarded["tools_used"] == ["compare_universities"]
          and guarded["stopped"] == "answer", guarded["tools_used"])
    chat = fake_chat([{"answer": "no documents for King Abdulaziz University (KAU)"}, {"answer": answer.I_DONT_KNOW}])
    guarded = agent.run_agent("Does KAU count STEP?", chat=chat)
    check("answer guard: 'no documents for KAU' is sent back", "You do have documents for KAU" in chat.seen[1]
          and guarded["answer"] == answer.I_DONT_KNOW, chat.seen[1][:60])
    chat = fake_chat([{"answer": "no documents for KAU"}])
    guarded = agent.run_agent("Does KAU count STEP?", chat=chat)
    check("answer guard: points a problem out only once", guarded["stopped"] == "answer" and guarded["steps"] == 2,
          f"steps={guarded['steps']}")

    # 7. admission_score's "cite as" id becomes a source with a url
    def cite_score(messages):
        chunk_id = messages[-1]["content"].split("cite as [", 1)[1].split("]", 1)[0]
        return {"answer": f"Your score is 92.3% [{chunk_id}]."}

    scored = agent.run_agent("KSU Medicine with 95/90/92?", chat=fake_chat([
        {"tool": "admission_score", "args": {"university": "KSU", "high_school": 95, "qudurat": 90, "tahsili": 92,
                                             "program": "Medicine"}}, cite_score]))
    check("admission_score citation -> source_urls", scored["steps"] == 2 and len(scored["source_urls"]) == 1
          and list(scored["source_urls"].values())[0].startswith("https://"), scored["source_urls"])

    urls = result["source_urls"]
    check("source_urls has a url for every cited source", result["sources"] and set(urls) == set(result["sources"])
          and all(u.startswith("https://") for u in urls.values()), urls)

    # 8. the confirm guard: "..., right?" answered "Yes" is sent back once; a plain question's "Yes" is not
    chat = fake_chat([{"answer": "Yes, for all programs."}, {"answer": "No, only for some programs."}])
    confirmed = agent.run_agent("KSU requires a 90% weighted score for all programs, right?", chat=chat)
    check("confirm guard: 'right?' + 'Yes' is sent back", "Before confirming" in chat.seen[1]
          and confirmed["answer"].startswith("No"), confirmed["answer"])
    for question in ("هل صحيح أن جامعة الملك سعود تشترط 90%؟", "Is it true that KFUPM's STEP minimum is 70?",
                     "KFUPM needs 65 on STEP, correct?"):
        check(f"confirm guard detects {question[:30]!r}",
              guardrails.answer_problem(question, "Yes.", ["search_docs"]) is not None)
    chat = fake_chat([{"answer": "Yes, KSU offers Midwifery."}])
    plain = agent.run_agent("Does KSU offer Midwifery?", chat=chat)
    check("confirm guard: a plain question's 'Yes' stands", plain["steps"] == 1 and plain["stopped"] == "answer")
    chat = fake_chat([{"answer": "Yes, for all."}])
    stubborn = agent.run_agent("KSU requires 90% for all programs, right?", chat=chat)
    check("confirm guard: points it out only once", stubborn["stopped"] == "answer" and stubborn["steps"] == 2)


def check_number_guard():
    chunks = [
        {"id": "KSU_test.txt#1", "text": "The high school weight is 30%.", "url": "https://example.test/ksu"},
        {"id": "KSU_test.txt#2", "text": "Another program has a 60% weight.", "url": "https://example.test/ksu"},
    ]
    search = {"tool": "search_docs", "args": {"query": "KSU weights"}}
    wrong = {"answer": "The high school weight is 60% [KSU_test.txt#1]."}
    right = {"answer": "The high school weight is 30% [KSU_test.txt#1]."}
    question = "Is 60% the high school weight at KSU?"
    with patch.object(rag, "get_store", return_value={"chunks": chunks}), \
            patch.object(tools, "run_tool", return_value=answer.format_sources(chunks)):
        chat = fake_chat([search, wrong, right])
        fixed = agent.run_agent(question, chat=chat)
        check("number guard: an uncited number is returned for one successful correction",
              "These numbers are unsupported: 60" in chat.seen[2] and fixed["steps"] == 3
              and fixed["answer"] == right["answer"] and fixed["sources"] == ["KSU_test.txt#1"])

        chat = fake_chat([search, wrong, {"answer": "It is 50% [KSU_test.txt#1]."}])
        failed = agent.run_agent(question, chat=chat)
        check("number guard: a second unsupported answer returns uncertainty without citations",
              failed["steps"] == 3 and failed["stopped"] == "answer" and failed["answer"] == answer.I_DONT_KNOW
              and failed["sources"] == [] and failed["source_urls"] == {}
              and json.loads(failed["history"][-1]["content"]) == {"answer": answer.I_DONT_KNOW})

        with patch.object(config, "MAX_STEPS", 2):
            exhausted = agent.run_agent(question, chat=fake_chat([search, wrong]))
        check("number guard: unsupported answer on the last step returns uncertainty",
              exhausted["steps"] == 2 and exhausted["answer"] == answer.I_DONT_KNOW)


def check_old_cycle():
    chunk = {"id": "UT_undergraduate_admission_1446.txt#5",
             "text": "University of Tabuk (UT) (older cycle 1446 AH) admission: Health minimum 85%.",
             "url": "https://example.test/ut"}
    search = {"tool": "search_docs", "args": {"query": "University of Tabuk health track"}}
    question = "What is the current health track admission minimum?"
    present = "The current minimum weighted score is 85%, according to the 1446 AH guide."
    historical = "In 1446 AH, the minimum was 85%. I can’t verify the current minimum."
    citation = f"[{chunk['id']}]"
    wrong = {"answer": f"{present} {citation}"}
    right = {"answer": f"{historical} {citation}"}

    check("old cycle: system prompt explains the header", "(older cycle YYYY AH)" in agent.system_prompt())
    check("old cycle: Arabic digits in the year label are accepted",
          guardrails.old_cycle_problem("كان الحد الأدنى ٨٥٪ في عام ١٤٤٦ هـ.", [chunk["text"]]) is None)
    check("old cycle: a year in the citation filename does not qualify the answer",
          guardrails.old_cycle_problem(f"The minimum is 85% {citation}.", [chunk["text"]]) is not None)
    check("old cycle: current passages need no label", guardrails.old_cycle_problem(wrong["answer"], ["85%."]) is None)
    with patch.object(rag, "get_store", return_value={"chunks": [chunk]}), \
            patch.object(tools, "run_tool", return_value=answer.format_sources([chunk])):
        chat = fake_chat([search, wrong, right])
        fixed = agent.run_agent(question, chat=chat)
        check("old cycle: reject Tabuk's current minimum weighted score claim even with the source year",
              fixed["steps"] == 3 and "1446 AH" in chat.seen[-1]
              and fixed["answer"] == right["answer"] and fixed["sources"] == [chunk["id"]])
        accepted = agent.run_agent(question, chat=fake_chat([search, right]))
        check("old cycle: accept the historical score and uncertainty about the current minimum on the first try",
              accepted["steps"] == 2 and accepted["answer"] == right["answer"])
        failed = agent.run_agent(question, chat=fake_chat([search, wrong]))
        check("old cycle: repeating the current minimum claim returns uncertainty",
              failed["steps"] == 3 and failed["answer"] == answer.I_DONT_KNOW and not failed["sources"])

    for prefix in ("UT", "KFU", "UB"):
        out = tools.admission_score(prefix, 95, 85, 88)
        check(f"admission_score {prefix}: quotes only, no computation",
              out == f"No weights or minimums on file for {prefix}; quote passages with citations, do not compute.", out)


def check_empty_reply():
    """An empty or None LLM reply must end as a readable llm_error, never a TypeError."""
    from types import SimpleNamespace

    class FakeClient:
        def __init__(self, response):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))

    def reply(choices):
        return SimpleNamespace(choices=choices, error=None)

    empty_replies = {"choices None": reply(None), "choices []": reply([]),
                     "content None": reply([SimpleNamespace(message=SimpleNamespace(content=None))]),
                     "content blank": reply([SimpleNamespace(message=SimpleNamespace(content="  "))])}
    original_client, original_sleep, original_retries = llm.get_client, llm.time.sleep, config.LLM_MAX_RETRIES
    llm.time.sleep = lambda seconds: None
    config.LLM_MAX_RETRIES = 1
    try:
        for name, response in empty_replies.items():
            llm.get_client = lambda response=response: FakeClient(response)
            try:
                llm.chat([{"role": "user", "content": "hi"}])
                raised = None
            except Exception as error:
                raised = error
            check(f"empty reply ({name}) -> EmptyReplyError", isinstance(raised, llm.EmptyReplyError), repr(raised))
        retries = []
        try:
            llm.chat_with_retries([{"role": "user", "content": "hi"}], log=retries.append)
        except llm.EmptyReplyError:
            pass
        check("empty reply is retried", len(retries) == 1, retries)
        result = agent.run_agent("Hello?", chat=lambda messages, log: llm.chat_with_retries(messages, log=log))
        check("empty reply -> readable llm_error", result["stopped"] == "llm_error" and readable(result["answer"])
              and result["answer"].startswith("Sorry"), result["answer"])
    finally:
        llm.get_client, llm.time.sleep, config.LLM_MAX_RETRIES = original_client, original_sleep, original_retries


def check_search_merge():
    """search_docs also searches the user's own question and interleaves both hit lists (no API: the
    embeddings are local)."""
    def hits(*ids):
        return [{"id": i, "score": 0.9 - n / 100} for n, i in enumerate(ids)]

    merged = tools.merge_hits(hits("a1", "a2", "a3", "a4"), hits("q1", "a2", "q3", "q4"), k=4)
    check("merge: interleaved agent/question, duplicates skipped", [h["id"] for h in merged] == ["a1", "q1", "a2", "a3"],
          [h["id"] for h in merged])
    strong = [{"id": f"q{n}", "score": 0.99} for n in range(4)]
    merged = tools.merge_hits(hits("a1", "a2"), strong, k=4)
    check("merge: both sides keep seats even when the question scores higher",
          [h["id"] for h in merged] == ["a1", "q0", "a2", "q1"], [h["id"] for h in merged])
    check("merge: one list alone", [h["id"] for h in tools.merge_hits(hits("a1", "a2"), k=4)] == ["a1", "a2"])

    question = "هل تُحتسب درجة اختبار STEP في النسبة الموزونة لجامعة الملك عبدالعزيز؟"
    best = [hit for hit in rag.search(rag.get_store(), question, university="KAU") if hit["score"] >= config.MIN_SCORE]
    output = tools.search_docs("STEP", "KAU", user_question=question)
    check("search_docs: the question's top KAU hit is in a keyword search's output",
          bool(best) and f"[{best[0]['id']}]" in output, best[0]["id"] if best else "no hit for the question")

    chat = fake_chat([{"tool": "search_docs", "args": {"query": "STEP"}}, {"answer": "x"}])
    agent.run_agent(question, university="KAU", chat=chat)
    check("agent: the user's question is searched with the model's keyword", bool(best) and f"[{best[0]['id']}]" in chat.seen[1])
    check("model cannot send user_question itself",
          tools.validate_call({"tool": "search_docs", "args": {"query": "x", "user_question": "y"}}) is not None)


def check_unclassified_program():
    """Taibah sets medical 95% / health 85% / other 70% but never lists which program is which: a program
    query must get all three minimums and a note, never one silent fallback. Uses the pending rules
    (data/admission_rules_pending.csv) until their clean corpus files exist."""
    pending = config.ROOT / "data" / "admission_rules_pending.csv"
    if not pending.exists():
        check("pending rules file exists", False, str(pending))
        return
    rules = tools.load_rules(pending)  # raises if any row's weights do not add up to 100
    check("pending rules load (weights add up to 100)", len(rules) > 0, f"{len(rules)} rows")
    original = config.ADMISSION_RULES_FILE
    config.ADMISSION_RULES_FILE = pending
    try:
        text = tools.admission_score("TAIBAH", 90, 90, 90, program="Medicine")
        check("Taibah program not classified -> all three minimums + note",
              all(f"min {m}%" in text for m in (95, 85, 70)) and "do not say which of these categories" in text, text[:300])
        text = tools.admission_score("TAIBAH", 90, 90, 90)
        check("Taibah without a program -> all three minimums, no program note",
              all(f"min {m}%" in text for m in (95, 85, 70)) and "do not say which" not in text, text[:200])
        text = tools.admission_score("SU", 90, 90, 90, program="Midwifery")
        check("SU named program -> its own minimum only, no note",
              "min 77%" in text and text.count("weighted score") == 1 and "do not say which" not in text, text[:200])
        text = tools.admission_score("UJ", 90, 80, 85)
        check("UJ weights 30/40/30, no stated minimum", "40% x 80 (Qudurat)" in text and "no stated minimum" in text,
              text[:200])
    finally:
        config.ADMISSION_RULES_FILE = original
    text = tools.admission_score("KSU", 95, 90, 92, program="Medicine")
    check("KSU Medicine (one rule names the program) -> no note", "do not say which" not in text, text[:120])


def check_402():
    """OpenRouter 402 "in_flight_budget_exhausted" is retried with a 10-20 s wait; any other 402 is not."""
    import httpx
    from openai import APIStatusError

    def error_402(reason):
        body = {"message": "This request would exceed your available credits...", "code": 402,
                "metadata": {"reason": reason}}
        response = httpx.Response(402, request=httpx.Request("POST", "https://example.test/v1/chat"))
        return APIStatusError(f"Error code: 402 - {body}", response=response, body=body)

    in_flight, no_credits = error_402("in_flight_budget_exhausted"), error_402("insufficient_credits")
    check("402 in_flight_budget_exhausted is retryable", llm.is_retryable(in_flight))
    check("402 other reason is not retryable", not llm.is_retryable(no_credits))
    waits = [llm.retry_wait(in_flight, attempt) for attempt in range(4)]
    check("402 in-flight waits 10-20 s", waits == [10, 15, 20, 20], waits)

    original_chat, original_sleep = llm.chat, llm.time.sleep
    slept = []
    llm.time.sleep = slept.append
    try:
        replies = iter([in_flight, in_flight, '{"answer": "ok"}'])

        def flaky(messages):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        llm.chat = flaky
        check("402 in-flight: retried, then answered", llm.chat_with_retries([], log=lambda m: None) == '{"answer": "ok"}'
              and slept == [10, 15], slept)

        def broke(messages):
            raise no_credits

        llm.chat = broke
        slept.clear()
        result = agent.run_agent("Hello?", chat=lambda messages, log: llm.chat_with_retries(messages, log=log))
        check("402 other: no retry, readable llm_error", slept == [] and result["stopped"] == "llm_error"
              and readable(result["answer"]), f"slept={slept} {result['answer']}")
    finally:
        llm.chat, llm.time.sleep = original_chat, original_sleep


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    config.VERBOSE = False
    check_validate_call()
    check_admission_score()
    check_evidence()
    check_search_and_compare()
    check_agent_loop()
    check_number_guard()
    check_old_cycle()
    check_empty_reply()
    check_402()
    check_unclassified_program()
    check_search_merge()
    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
