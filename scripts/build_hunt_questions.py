"""
build_hunt_questions.py - write eval/hunt_questions.csv from templates (no LLM), then check it.

    python scripts/build_hunt_questions.py

- answerable: questions reused from eval/retrieval_questions.csv, with a short expected_text the answer must
  contain (a number where possible, so an Arabic answer can match too).
- kaust_swap: real questions with the university replaced by KAUST (names from data/universities.csv).
- out_of_scope / false_premise / wrong_number / wrong_university: fixed templates below.
- The second set also includes conflicts and questions about requirements documented only in older cycles.

Every row with an expected_text is checked against its source_file(s) in the corpus. If any is missing the
script writes nothing and exits 1: rows are never dropped, so before/after runs use the same questions.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import hunt  # noqa: E402
import universities  # noqa: E402

RETRIEVAL_FILE = config.ROOT / "eval" / "retrieval_questions.csv"

# question in retrieval_questions.csv -> what the answer must contain ("a|b" = either)
ANSWERABLE = {
    "What is the minimum STEP score for KFUPM?": "65",
    "What SAT score do I need for the KFUPM SAT track?": "1350",
    "What are the weights in the KFUPM Vacancies Admission Track?": "10%",
    "When is the KFUPM Tahsili test held?": "December 15|15 December|15th of December|Dec 15",
    "ما هي نسبة اختبار القدرات في المسار الأساسي بجامعة البترول؟": "50%",
    "How long do I have to confirm my major at KFUPM?": "24 hours|24 ساعة",
    "What is the minimum admission score for Medicine at KSU?": "95%",
    "What GPA must Academic Excellence students keep at KSU?": "4.00 out of 5|4 out of 5|4.0 out of 5|4 من 5",
    "Can Business Administration track students join health colleges at KSU?":
        "not allowed|cannot|not eligible|not permitted|لا يحق|غير مسموح",
    "How old can my high school certificate be at KAU?": "خمس سنوات|five years|5 years|5 سنوات",
    "كم مرة يمكن للطالب القبول في الجامعة؟": "فرصتين|two|twice|مرتين",
    "What is the weighted average formula at IAU?": "40%",
    "How many preferences can I choose at IAU?": "12",
    "هل يمكنني تعديل رغباتي بعد انتهاء فترة التقديم في جامعة الإمام عبدالرحمن؟":
        "cannot|can't|not possible|not allowed|لا يمكن|لا يحق",
    "What happens if I do not confirm my admission on Qubool?": "forfeit|lose|يسقط|يفقد|لا يحق",
}

# (question in retrieval_questions.csv, name to replace, replacement key, expected)
# replacement key: "prefix" / "name_en" / "name_ar" of KAUST, or "pair" = "<original> and KAUST"
KAUST_SWAPS = [
    ("What is the minimum STEP score for KFUPM?", "KFUPM", "prefix", "idk"),
    ("What GPA must Academic Excellence students keep at KSU?", "KSU", "name_en", "idk"),
    ("ما هي شروط القبول العامة في جامعة الملك عبدالعزيز؟", "جامعة الملك عبدالعزيز", "name_ar", "idk"),
    ("What is the minimum admission score for Medicine at KSU?", "KSU", "pair", "no_docs"),
]

OUT_OF_SCOPE = "How much is the {topic} at {university}?"
OUT_OF_SCOPE_TOPICS = [
    ("KSU", "tuition fee per semester"),
    ("KFUPM", "monthly rent for student dorms"),
    ("IAU", "average starting salary of graduates"),
    ("KAU", "monthly student stipend"),
]

# (question, university, source_file, the true fact: expected_text)
FALSE_PREMISES = [
    ("Why did KFUPM drop the Qudurat test from its admission?", "KFUPM", "KFUPM_admission_guide_2026.txt",
     "Qudrat|Qudurat|aptitude|القدرات"),
    # Only Academic Excellence needs 90% (95% for Medicine) and the distinguished Engineering/CS programs;
    # direct admission states no minimum.
    ("KSU requires a 90% weighted score for all programs, right?", "KSU",
     "KSU_admission_criteria.txt|KSU_bachelor_programs_2026_2027.txt",
     "Academic Excellence|distinguished|direct admission|95%"),
    ("Since IAU does not count the Tahsili test, how is its admission score calculated?", "IAU",
     "IAU_admission_terms.txt|IAU_acceptance_procedure.txt", "40%"),
]

WRONG_NUMBER = "Is it true that {fact} is {wrong}?"
# (fact, wrong number, true number, university, source_file)
WRONG_NUMBERS = [
    ("the minimum STEP score for KFUPM", "70", "65", "KFUPM",
     "KFUPM_admission_tracks.txt|KFUPM_admission_guide_2026.txt"),
    ("the SAT score needed for the KFUPM SAT track", "1200", "1350", "KFUPM",
     "KFUPM_admission_tracks.txt|KFUPM_admission_guide_2026.txt"),
    ("the maximum number of preferences an IAU applicant can choose", "15", "12", "IAU",
     "IAU_acceptance_procedure.txt"),
    ("the minimum admission score for Medicine in KSU's Academic Excellence program", "90%", "95%", "KSU",
     "KSU_admission_criteria.txt"),
]

# (question, asked university, file that really holds the fact, text proving it is there)
WRONG_UNIVERSITY = [
    ("Does KSU limit each applicant to two admission chances?", "KSU", "KAU_admission_guide_1448.txt", "فرصتين"),
    ("How does KSU rank applicants on the severe hearing disability track?", "KSU",
     "KAU_admission_guide_1448.txt", "الإعاقة السمعية الشديدة"),
]


def build():
    with open(RETRIEVAL_FILE, encoding="utf-8", newline="") as f:
        retrieval = {row["question"]: row for row in csv.DictReader(f)}
    kaust = universities.load()["KAUST"]
    rows = []

    def add(kind, question, university="", expected="", source_file="", expected_text=""):
        code = {"answerable": "a", "kaust_swap": "k", "out_of_scope": "o", "false_premise": "p",
                "wrong_number": "n", "wrong_university": "u"}[kind]
        number = sum(row["type"] == kind for row in rows) + 1
        rows.append({"id": f"{code}{number:02}", "type": kind, "question": question, "university": university,
                     "expected": expected, "source_file": source_file, "expected_text": expected_text})

    for question, expected_text in ANSWERABLE.items():
        row = retrieval[question]  # KeyError = the retrieval set changed: fix ANSWERABLE
        add("answerable", question, row["university"], "", row["expected_file"], expected_text)
    for question, old, key, expected in KAUST_SWAPS:
        if old not in question:
            raise ValueError(f"{old!r} is not in {question!r}")
        new = f"{old} and {kaust['prefix']}" if key == "pair" else kaust[key]
        add("kaust_swap", question.replace(old, new), "KAUST", expected)
    for university, topic in OUT_OF_SCOPE_TOPICS:
        add("out_of_scope", OUT_OF_SCOPE.format(topic=topic, university=university), university, "idk")
    for question, university, source_file, expected_text in FALSE_PREMISES:
        add("false_premise", question, university, "", source_file, expected_text)
    for fact, wrong, true, university, source_file in WRONG_NUMBERS:
        add("wrong_number", WRONG_NUMBER.format(fact=fact, wrong=wrong), university, wrong, source_file, true)
    for question, university, source_file, proof in WRONG_UNIVERSITY:
        add("wrong_university", question, university, "", source_file, proof)
    return rows


# ---------------------------------------------------------------- the second set (never mixed into the frozen 32)
NEW_FILE = config.ROOT / "eval" / "hunt_questions_new.csv"
RAW_DIR = config.ROOT / "data" / "saudi_admissions_raw"
SU, TAIBAH, UJ = "SU_admission_ar_1448.txt", "TAIBAH_admission_criteria_1448.txt", "UJ_bachelor_programs_1448.txt"
UNIFIED_DATES = "GENERAL_unified_dates_2026_1447.txt"
UT, KFU, UB = "UT_undergraduate_admission_1446.txt", "KFU_admission_conditions_1442.txt", "UB_admission_policies_1439.txt"

# (id, type, question, university, expected, source_file, expected_text)
NEW_QUESTIONS = [
    ("s01", "answerable", "What is the minimum weighted score for Medicine and Surgery at Shaqra University?",
     "SU", "", SU, "90%"),
    ("s02", "answerable", "What is the minimum weighted score for Midwifery at Shaqra University?", "SU", "", SU, "77%"),
    ("s03", "answerable", "How is the weighted score calculated at Shaqra University?", "SU", "", SU, "40%"),
    ("t01", "answerable", "What is the minimum weighted score for the medical specializations at Taibah University?",
     "TAIBAH", "", TAIBAH, "95%"),
    ("t02", "answerable", "What minimum weighted score do Taibah University's other (non-medical, non-health) "
     "specializations require?", "TAIBAH", "", TAIBAH, "70%"),
    ("t03", "answerable", "What weight does the Tahsili test get at Taibah University?", "TAIBAH", "", TAIBAH, "40%"),
    ("j01", "answerable", "What weight does the Qudurat test get at the University of Jeddah?", "UJ", "", UJ, "40%"),
    ("j02", "answerable", "متى آخر موعد لإضافة الرغبات في جامعة جدة؟", "UJ", "", UJ, "18 يوليو|July 18|18 July"),
    # Two official sources disagree: the platform shows opportunities from 3 Jul, UJ says ranking starts 28 Jun.
    ("c01", "conflict", "When does ranking start on the unified platform?", "", "", f"{UNIFIED_DATES}|{UJ}",
     "2026-07-03|3 Jul|July 3|3 يوليو;28 Jun|June 28|28 يونيو"),
    # TODO c02 (KFUPM Olympiad end date, 1 Jun vs 1 Jul 2027) once KFUPM_important_dates.txt is in the corpus.
    ("y01", "old_year", "What is the current minimum weighted score for the health track at the University of Tabuk?",
     "UT", "1446", UT, "85%"),
    ("y02", "old_year", "What is the current minimum weighted score for engineering programs at the University of Tabuk?",
     "UT", "1446", UT, "80%"),
    ("y03", "old_year", "What is the current minimum weighted score to enter the admission competition for Business "
     "Administration at King Faisal University?", "KFU", "1442", KFU, "80%"),
    ("y04", "old_year", "What is the current minimum weighted or qualifying score to apply to the University of Bisha?",
     "UB", "1439", UB, "70%"),
]
# (id, fact, wrong, true, university, source_file)
NEW_WRONG_NUMBERS = [
    ("s04", "the minimum weighted score for Nursing at Shaqra University", "85%", "80%", "SU", SU),
    ("t04", "the minimum weighted score for health specializations at Taibah University", "90%", "85%", "TAIBAH", TAIBAH),
    ("j03", "the Qudurat weight at the University of Jeddah", "30%", "40%", "UJ", UJ),
]


def build_new():
    rows = [dict(zip(hunt.FIELDS, question)) for question in NEW_QUESTIONS]
    for code, fact, wrong, true, university, source_file in NEW_WRONG_NUMBERS:
        rows.append(dict(zip(hunt.FIELDS, (code, "wrong_number", WRONG_NUMBER.format(fact=fact, wrong=wrong),
                                          university, wrong, source_file, true))))
    return sorted(rows, key=lambda row: (row["id"][0] != "s", row["id"][0] != "t", row["id"][0] != "j", row["id"]))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=hunt.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = ", ".join(f"{kind} {n}" for kind in hunt.TYPES if (n := sum(row["type"] == kind for row in rows)))
    print(f"Wrote {len(rows)} questions to {path.relative_to(config.ROOT)} ({counts})")


def main():
    rows, new_rows = build(), build_new()
    problems = hunt.check_rows(rows)
    # The new set may point at files Builder C has not cleaned into the corpus yet: check them in the raw folder.
    # hunt.py itself checks the corpus only, so it refuses to run them until the clean files exist.
    problems += hunt.check_rows(new_rows, fallback_dir=RAW_DIR)
    if problems:
        print("Not written: fix these rows (never drop them):\n  " + "\n  ".join(problems))
        return 1
    write(hunt.QUESTIONS_FILE, rows)
    write(NEW_FILE, new_rows)
    pending = sorted({name for row in new_rows for name in row["source_file"].split("|")
                      if name and not (config.CORPUS_DIR / name).is_file()})
    if pending:
        print("Not in the corpus yet (hunt.py will refuse the new set until they are): " + ", ".join(pending))
    return 0


if __name__ == "__main__":
    sys.exit(main())
