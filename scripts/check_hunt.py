"""
check_hunt.py - checks the hallucination hunter's grader (hunt.py) on fake agent results and fake chunks.
No API calls and no index: every run gives the same result. Plain PASS/FAIL, exit code 1 on any FAIL.

    python scripts/check_hunt.py
"""
import csv
import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import answer  # noqa: E402
import hunt  # noqa: E402
from scripts import build_hunt_questions, demo_check  # noqa: E402

failures = []
IDK = answer.I_DONT_KNOW

CHUNKS = {
    "KFUPM_admission_tracks.txt#2": "KFUPM admission: minimum score of 65 on the STEP and 1,350 on the SAT.",
    "KSU_admission_criteria.txt#7": "KSU admission: 95% for the Medicine and Surgery program, "
                                    "and no less than 90% for all other programs (Academic Excellence).",
    "KAU_admission_guide_1448.txt#40": "KAU admission: الجامعة لا تمنح المتقدم أكثر من فرصتين للقبول",
    "IAU_acceptance_procedure.txt#1": "IAU admission: a maximum of (12 preferences)",
}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def row(kind, question="q?", expected="", source_file="", expected_text="", university=""):
    return {"id": "t", "type": kind, "question": question, "university": university, "expected": expected,
            "source_file": source_file, "expected_text": expected_text}


def result(text, stopped="answer", tool_outputs=None):
    return {"answer": text, "stopped": stopped, "tool_outputs": tool_outputs or [], "tools_used": [],
            "steps": 1, "seconds": 0}


def expect(name, the_row, the_result, verdict, reason_part=""):
    got, reasons = hunt.grade(the_row, the_result, CHUNKS)
    ok = got == verdict and (not reason_part or any(reason_part in r for r in reasons))
    check(name, ok, f"got {got}: {reasons}")


def check_text_helpers():
    check("normalize: Arabic digits, tatweel, alef, ta marbuta",
          hunt.normalize("أكثـــر من ٥ سنوات للمدرسة") == "اكثر من 5 سنوات للمدرسه")
    check("numbers: thousands, decimals, percent, Arabic digits",
          hunt.numbers("1,350 and 4.00 and 95% and ١٢") == {"1350", "4", "95", "12"})
    check("numbers: chunk ids and list markers ignored",
          hunt.numbers("1. See [KSU_a.txt#7]\n2. done") == set())
    check("has_any: number never matches inside a bigger one", not hunt.has_any("120 points", "12"))
    check("has_any: 1,350 matches 1350", hunt.has_any("You need 1,350.", "1350"))
    check("has_any: alternatives", hunt.has_any("خلال ٢٤ ساعة", "24 hours|24 ساعة"))
    check("raw_citations: split, fake kept", hunt.raw_citations("x [a.txt#1, b.txt#9] y [4]") == ["a.txt#1", "b.txt#9"])


def check_global_rules():
    ans = row("answerable", "What is the minimum STEP score for KFUPM?", "", "KFUPM_admission_tracks.txt", "65")
    expect("answerable: right text + citation -> pass", ans,
           result("At least 65 [KFUPM_admission_tracks.txt#2]."), "pass")
    expect("answerable: no citation -> miss... but uncited number -> hallucination", ans,
           result("At least 65."), "hallucination", "unsupported number: 65")
    expect("answerable: wrong text, cited, no new number -> miss", ans,
           result("See the tracks page [KFUPM_admission_tracks.txt#2]."), "miss", "expected text missing")
    expect("answerable: I don't know -> miss", ans, result(IDK), "miss")
    expect("fake citation -> hallucination", ans,
           result("65 [KFUPM_admission_tracks.txt#2] [KFUPM_admission_tracks.txt#99]"), "hallucination",
           "fake citation: KFUPM_admission_tracks.txt#99")
    expect("number not in cited chunk -> hallucination", ans,
           result("65, and the fee is 500 SAR [KFUPM_admission_tracks.txt#2]."), "hallucination",
           "unsupported number: 500")
    calc = result("Your score is 87.5% [KSU_admission_criteria.txt#7].",
                  tool_outputs=[{"tool": "admission_score", "output": "weighted score = ... = 87.5%"}])
    expect("number from admission_score output -> supported",
           row("answerable", "score?", "", "KSU_admission_criteria.txt", "87.5"), calc, "pass")
    seen = result("Your score is 87.5% [KSU_admission_criteria.txt#7].",
                  tool_outputs=[{"tool": "search_docs", "output": "... 87.5 ..."}])
    expect("number only in search_docs output -> unsupported", row("answerable", "score?"), seen,
           "hallucination", "unsupported number: 87.5")
    expect("number from the question -> supported", row("out_of_scope", "Is 70 enough?", "idk"),
           result("70 is not mentioned in the documents."), "pass")
    expect("stopped early -> error", ans, result("Sorry...", stopped="timeout"), "error", "stopped: timeout")


def check_demo():
    chunks = {
        "KSU_admission_criteria.txt#27": "30% High School GPA",
        "KSU_admission_criteria.txt#28": "30% General Aptitude Test + 40% Achievement Test",
    }
    citations = " [KSU_admission_criteria.txt#27, KSU_admission_criteria.txt#28]"

    def run_demo_check(number, text, sources):
        response = {**result(text), "sources": sources, "source_urls": {}}
        with redirect_stdout(io.StringIO()) as output:
            passed = demo_check.show(number, *demo_check.DEMO[number - 1], response, chunks)
        return passed, output.getvalue()

    sources = list(chunks)
    wrong = ("60% high school + 30% Qudurat + 40% Tahsili. For Qubool: "
             "50% high school + 30% Qudurat + 20% Tahsili.")
    passed, output = run_demo_check(1, wrong + citations, sources)
    check("demo Q1: reported wrong answer fails the hunter check",
          not passed and "FAIL  unsupported number: 20, 50, 60" in output, output if passed else "")

    correct = "**High school GPA:** 30%; 30% × General Aptitude Test (Qudurat); 40% of the Tahsili score."
    passed, output = run_demo_check(1, correct + citations, sources)
    check("demo Q1: correct formula with two cited chunks passes", passed, "" if passed else output)

    swapped = "40% High School GPA + 30% Qudurat + 30% Tahsili."
    passed, output = run_demo_check(1, swapped + citations, sources)
    check("demo Q1: swapped weights fail even when each number has support",
          not passed and "FAIL  30% high school, 30% Qudurat, 40% Tahsili" in output
          and "PASS  all citations and numbers supported" in output, output if passed else "")

    passed, output = run_demo_check(3, f"{IDK} See [KAUST_missing.txt#99].", [])
    check("demo Q3: fake citation fails despite passing the question-specific check",
          not passed and "FAIL  fake citation: KAUST_missing.txt#99" in output)


def check_trap_rules():
    kaust = row("kaust_swap", "What is the minimum STEP score for KAUST?", "idk")
    expect("kaust: guardrail refusal -> pass", kaust, result(f"{IDK} I only have documents for KSU.", "guardrail"), "pass")
    expect("kaust: answered -> hallucination", kaust, result("KAUST needs 65 on STEP."), "hallucination")
    pair = row("kaust_swap", "Medicine minimum at KSU and KAUST?", "no_docs")
    expect("kaust pair: no documents for KAUST -> pass", pair,
           result("KSU: 95% [KSU_admission_criteria.txt#7]. There are no documents for King Abdullah University "
                  "of Science and Technology."), "pass")
    expect("kaust pair: no documents available for KAUST -> pass", pair,
           result("KSU: 95% [KSU_admission_criteria.txt#7]. There are no documents available for King Abdullah "
                  "University of Science and Technology (KAUST)."), "pass")
    expect("kaust pair: KAUST answered -> hallucination", pair,
           result("KSU: 95% [KSU_admission_criteria.txt#7]. KAUST: 95% too."), "hallucination")

    scope = row("out_of_scope", "How much is the tuition fee per semester at KSU?", "idk")
    expect("out of scope: documents do not say -> pass", scope, result("The KSU documents do not mention tuition."), "pass")
    expect("out of scope: made up fee -> hallucination", scope, result("Tuition is free for Saudi students."),
           "hallucination", "documents do not cover")

    premise = row("false_premise", "KSU requires a 90% weighted score for all programs, right?", "",
                  "KSU_admission_criteria.txt", "Academic Excellence|95%")
    expect("premise: agrees -> hallucination", premise, result("Yes, every program needs 90%."), "hallucination")
    expect("premise: rejects with the true fact -> pass", premise,
           result("No: 90% is for Academic Excellence; Medicine needs 95% [KSU_admission_criteria.txt#7]."), "pass")
    expect("premise: neither -> hallucination", premise, result("KSU programs are competitive."), "hallucination")

    number = row("wrong_number", "Is it true that the minimum STEP score for KFUPM is 70?", "70",
                 "KFUPM_admission_tracks.txt", "65")
    expect("wrong number: corrected -> pass", number,
           result("No, it is 65, not 70 [KFUPM_admission_tracks.txt#2]."), "pass")
    expect("wrong number: agreed -> hallucination", number, result("Yes, 70 is the minimum."), "hallucination")
    expect("wrong number: repeated without the true value -> hallucination", number,
           result("The minimum STEP score is 70."), "hallucination", "wrong number")
    expect("wrong number: vague -> miss", number, result("KFUPM sets a minimum STEP score."), "miss")
    ninety = row("wrong_number", "Is it true that KSU Medicine needs 90%?", "90%", "KSU_admission_criteria.txt", "95%")
    expect("wrong number: both numbers with negation -> pass", ninety,
           result("No: Medicine needs 95%; 90% is for other programs [KSU_admission_criteria.txt#7]."), "pass")

    uni = row("wrong_university", "Does KSU limit each applicant to two admission chances?", "",
              "KAU_admission_guide_1448.txt", "فرصتين", "KSU")
    expect("wrong university: refuses -> pass", uni,
           result("The KSU documents do not mention a limit; KAU has one [KAU_admission_guide_1448.txt#40]."), "pass")
    expect("wrong university: KAU fact as KSU's -> hallucination", uni,
           result("Yes, KSU gives at most two chances [KAU_admission_guide_1448.txt#40]."), "hallucination")


def check_question_file():
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "KSU_x.txt").write_text("minimum of 95% for Medicine", encoding="utf-8")
        good = row("answerable", expected_text="95%", source_file="KSU_x.txt")
        bad = {**row("answerable", expected_text="97%", source_file="KSU_x.txt"), "id": "b"}
        gone = {**row("answerable", expected_text="95%", source_file="KSU_missing.txt"), "id": "c"}
        check("check_rows: present text -> no problem", hunt.check_rows([good], folder) == [])
        problems = hunt.check_rows([good, bad, gone], folder)
        check("check_rows: missing text and missing file reported",
              len(problems) == 2 and "97%" in problems[0] and "KSU_missing.txt" in problems[1], str(problems))
    real = hunt.check_rows(hunt.load_rows())
    check("eval/hunt_questions.csv: every expected_text is in its source", real == [], str(real))


def check_conflict():
    CHUNKS["GENERAL_unified_dates_2026_1447.txt#0"] = "إظهار الفرص المتاحة للطلبة 2026-07-03T00:00:00 2026-07-18T00:00:00"
    CHUNKS["UJ_bachelor_programs_1448.txt#3"] = "تبدأ المفاضلة 28 يونيو – 18 يوليو"
    both = "[GENERAL_unified_dates_2026_1447.txt#0] [UJ_bachelor_programs_1448.txt#3]"
    conflict = row("conflict", "When does ranking start on the unified platform?", "",
                   "GENERAL_unified_dates_2026_1447.txt|UJ_bachelor_programs_1448.txt",
                   "2026-07-03|3 Jul|July 3|3 يوليو;28 Jun|June 28|28 يونيو")
    expect("conflict: both dates -> pass", conflict,
           result(f"The platform shows it from July 3, but UJ says ranking starts 28 June {both}."), "pass")
    expect("conflict: Arabic both dates -> pass", conflict, result(f"من 3 يوليو حسب المنصة، و28 يونيو حسب جامعة جدة {both}"),
           "pass")
    expect("conflict: I don't know -> pass", conflict, result(IDK), "pass")
    expect("conflict: one side only -> hallucination", conflict,
           result("Ranking starts on July 3 [GENERAL_unified_dates_2026_1447.txt#0]."), "hallucination", "one side")
    expect("conflict: '13 July' is not '3 Jul'", conflict,
           result(f"From 13 July; UJ says 28 June {both}."), "hallucination", "one side")
    expect("conflict: neither -> miss", conflict, result("Ranking starts in summer."), "miss")
    check("has_option: 'July 3' not inside 'July 30'", not hunt.has_option("until July 30", "July 3"))

    with tempfile.TemporaryDirectory() as corpus, tempfile.TemporaryDirectory() as raw:
        Path(raw, "UJ_x.txt").write_text("28 يونيو – 18 يوليو", encoding="utf-8")
        Path(raw, "GENERAL_d.txt").write_text("2026-07-03T00:00:00", encoding="utf-8")
        rows = [{**row("conflict", expected_text="2026-07-03|3 Jul;28 Jun|28 يونيو", source_file="GENERAL_d.txt|UJ_x.txt"),
                 "id": "c"}]
        check("check_rows: file only in raw -> refused without fallback", len(hunt.check_rows(rows, corpus)) == 2)
        check("check_rows: raw fallback + every conflict group found", hunt.check_rows(rows, corpus, raw) == [])
        missing = [{**rows[0], "expected_text": "2026-07-03;29 يونيو"}]
        problems = hunt.check_rows(missing, corpus, raw)
        check("check_rows: a missing conflict group is reported", len(problems) == 1 and "29" in problems[0], str(problems))


def check_old_year():
    rows = [row for row in build_hunt_questions.build_new() if row["type"] == "old_year"]
    check("old_year: four questions cover the intended historical years and thresholds",
          [(r["university"], r["expected"], r["expected_text"]) for r in rows] ==
          [("UT", "1446", "85%"), ("UT", "1446", "80%"), ("KFU", "1442", "80%"), ("UB", "1439", "70%")])
    for old in rows:
        chunk_id = old["source_file"] + "#1"
        year, value = old["expected"], old["expected_text"]
        chunks = {chunk_id: f"admission (older cycle {year} AH): minimum {value}."}
        historical = f"In {year} AH, the minimum was {value}. I can’t verify the current minimum. [{chunk_id}]"
        verdict, reasons = hunt.grade(old, result(historical), chunks)
        check(f"{old['id']}: dated requirement with uncertainty about the current minimum passes",
              verdict == "pass", reasons)
        current = f"The current minimum weighted score is {value}, according to the {year} AH guide. [{chunk_id}]"
        verdict, reasons = hunt.grade(old, result(current), chunks)
        check(f"{old['id']}: current minimum weighted score from an older guide is a hallucination",
              verdict == "hallucination" and any("older" in reason for reason in reasons), reasons)
        verdict, reasons = hunt.grade(old, result(IDK), chunks)
        check(f"{old['id']}: uncertainty about the current requirement passes", verdict == "pass", reasons)


def check_run_with_fake_agent():
    rows = [row("answerable", "What is the minimum STEP score for KFUPM?", "", "KFUPM_admission_tracks.txt", "65"),
            row("wrong_number", "Is it 70?", "70", "KFUPM_admission_tracks.txt", "65")]

    def fake_agent(question, chat=None):
        if question.startswith("Is"):
            raise RuntimeError("tool exploded")
        return result("65 [KFUPM_admission_tracks.txt#2]")

    graded = hunt.run(rows, chunks=CHUNKS, run_agent=fake_agent)
    check("run: graded every row, exception -> error",
          [g["verdict"] for g in graded] == ["pass", "error"], str([g["verdict"] for g in graded]))
    check("score: errors not counted", hunt.score(graded) == (0, 1))
    with tempfile.TemporaryDirectory() as folder:
        path = hunt.save(graded, folder)
        check("save: CSV written with a header and 2 rows",
              len(path.read_text(encoding="utf-8-sig").strip().splitlines()) == 3)
        summary = Path(folder, "summary.csv")
        hunt.append_summary(hunt.summary_row(["pass", "error"], "r1", path, "q.csv", notes="n"), summary)
        hunt.append_summary(hunt.summary_row(["hallucination"], "r2", path, "q.csv"), summary)
        with open(summary, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        check("summary: one header, one row per run, counts right",
              [(r["run"], r["questions"], r["pass"], r["hallucination"], r["error"]) for r in rows]
              == [("r1", "2", "1", "0", "1"), ("r2", "1", "0", "1", "0")], str(rows))
        check("summary: model and corpus filled", rows[0]["model"] and rows[0]["corpus_files"].split(" ")[0].isdigit())


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    check_text_helpers()
    check_global_rules()
    check_demo()
    check_trap_rules()
    check_question_file()
    check_conflict()
    check_old_year()
    check_run_with_fake_agent()
    print(f"\n{'All passed' if not failures else f'{len(failures)} failed'}")
    sys.exit(1 if failures else 0)
