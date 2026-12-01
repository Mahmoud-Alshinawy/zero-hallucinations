"""
prepare_corpus.py - turn the raw downloads into the clean corpus that gets indexed.

    python scripts/prepare_corpus.py            # writes data/saudi_admissions/*.txt (skips existing files)
    python scripts/prepare_corpus.py --force    # overwrites them

Raw files: data/saudi_admissions_raw/ (never indexed). One .txt per raw file goes to config.CORPUS_DIR.
The first line of every output is "Source: <url>", with the url taken from data/sources.csv.
Cleaning: drop Arabic tatweel and diacritics (letters are NOT folded), space between Arabic and
Latin letters or digits, U+FFFD -> apostrophe, collapse runs of spaces (line breaks are kept).
Layout junk removed: lines of 4+ words repeated on at least half of a PDF's pages (page headers/footers),
bare 1-2 digit lines (page numbers, list markers; "530" or "4.0" stay), lines of only "?"/"؟", and kerning
splits after T/V/W/Y ("Y our" -> "Your", "To p" -> "Top").
Arabic PDF lines (bidi: pypdf can give runs in visual order): item numbers ".4" -> "4.", "%10" -> "10%",
and BIDI_REWRITES, a hand-checked table of scrambled lines. Mixed Arabic + Latin/digit lines are counted in
the report so a new PDF gets checked by hand (--show-mixed lists them).
Empty or "/gid" pages are dropped, as are reviewed pages and lines with unreadable tables or digits.
Arabic presentation forms are normalized before cleaning.
"""
import argparse
import csv
import logging
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import universities  # noqa: E402

RAW_DIR = config.ROOT / "data" / "saudi_admissions_raw"

ARABIC = "؀-ۿ"
PRESENTATION_FORMS = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFC]")
HARAKAT = re.compile(r"[ـً-ْ]")           # tatweel + diacritics (fathatan .. sukun)
ARABIC_THEN_OTHER = re.compile(rf"([{ARABIC}])([A-Za-z0-9])")
OTHER_THEN_ARABIC = re.compile(rf"([A-Za-z0-9])([{ARABIC}])")
SPACES = re.compile(r"[ \t ]+")
CHECK_MARKS = "✓✔✗✘"
LOW_LETTERS = 0.5        # warn when letters are under half of a page's non-space characters
SHORT_LINE_WORDS = 3     # a "very short" line has this many words or fewer
SHORT_LINES_WARN = 0.75  # warn (never flag) when more than this share of lines are very short
REPEAT_SHARE = 0.5       # a line on at least this share of pages is a page header/footer...
REPEAT_MIN_WORDS = 4     # ...if it has this many words (so "30%" or "Qudurat" are never dropped)
REPEAT_MIN_PAGES = 4     # only for documents with this many pages
PAGE_NUMBER = re.compile(r"\d{1,2}")
ONLY_QUESTION_MARKS = re.compile(r"[?؟]+")
# kerning splits happen after T, V, W, Y (wide letters), so "grade B and" never becomes "Band"
KERNING_ONE = re.compile(r"\b([TVWY]) ([a-z]+)\b")             # "Y our" -> "Your"
KERNING_TWO = re.compile(r"\b([TVWY][a-z]) ([b-z])(?=\s|$)")   # "To p" -> "Top" (never "Or b-")
ARABIC_LETTER = re.compile(rf"[{ARABIC}]")
MIXED_RUN = re.compile(r"[A-Za-z0-9%]")
ITEM_NUMBER = re.compile(r"^\.(\d{1,2})\.?\s*")      # ".4 text" / ".6.text" -> "4. text"
PERCENT_FIRST = re.compile(r"%(\d+(?:\.\d+)?)")       # "%10" -> "10%"

# Arabic PDF lines whose runs came out in visual order (checked by hand against the PDF).
# Exact cleaned line -> fixed line. Applied before the item-number and percent rules.
# A rule for every mixed line is NOT safe: KAU's "الإصدار الثاني July 2026" is mixed but correct.
#   (raw file, extracted line, fixed line)
BIDI_REWRITES = [
    ("KAU_admission_guide_1448.pdf",
     ".4 من الدرجة %10 ) ضمن معايير المفاضلة بنسبة STEP( تحسب درجة اختبار كفايات اللغة الإنجليزية",
     ".4 تحسب درجة اختبار كفايات اللغة الإنجليزية (STEP) ضمن معايير المفاضلة بنسبة (%10) من الدرجة"),
    ("KAU_admission_guide_1448.pdf",
     "ألف كتاب بمختلف 800 للباحثين والطلبة، حيث تحوي على أكثر من",
     "للباحثين والطلبة، حيث تحوي على أكثر من 800 ألف كتاب بمختلف"),
    ("PNU_admission_guide_1448.pdf",
     ") بعد إتمام 5 من 4.5( يكون القبول مشروطاا بحصول الطالبة على معدل تراكمي لا يقل عن",
     "يكون القبول مشروطا بحصول الطالبة على معدل تراكمي لا يقل عن (4.5 من 5) بعد إتمام"),
]


# Raw files that are NOT turned into corpus files (so never indexed), with the reason.
NOT_INDEXED = {
    "TAIBAH_admission_guide_1448.pdf": "pypdf garbles its weight/minimum digits (sources.csv notes); "
                                       "TAIBAH_admission_criteria_1448.txt carries the same rules readably",
    "SU_admission_1448.txt": "not requested yet: English twin of SU_admission_ar_1448.txt (reviewer decision)",
    "KKU_admission_guide_1448.pdf": "image-only program guide (42 pages); use KKU_admission_weights_1448.txt",
    "UHB_admission_guide_1445.pdf": "image-only guide (23 pages); use UHB_admission_criteria_1445.txt",
}

# PDF page numbers (one-based). These pages have no reliable table or readable passage to index.
SKIP_PAGES = {
    "IMAMU_admission_guide_1448.pdf": {*range(8, 14), *range(15, 25)},
    "IU_admission_guide_1448.pdf": {1, 3},  # cover with only a year, and a flattened weights table
    "NBU_admission_guide_1448.pdf": {5, 6},  # fused Arabic prose and weights; HTML has the readable weights
    "NU_admission_guide_1447.pdf": {2, 8},  # garbled section title, and a chart with missing digits
    "PNU_admission_guide_1448.pdf": {4, 7, 13, 29, 30, 31},  # damaged TOC, weights, minimums and forms
    "PSAU_admission_guide_1447.pdf": {9, 11},  # fused Arabic prose and unreadable percentages
}

# One-based lines in the normalized extraction of these tracked PDF files, before layout cleanup.
# Drop whole rules when part of an eligibility threshold or formula is missing or out of order.
SKIP_LINES = {
    "NBU_admission_guide_1448.pdf": {4: set(range(8, 14))},  # date columns are joined without separators
    "PNU_admission_guide_1448.pdf": {
        1: {3},  # split year on the cover
        5: {*range(7, 10), *range(17, 20)},  # garbled year and BMI; readable in the admissions HTML
        16: {19, 20},
        18: {25, 26},
        19: {8},  # GPA value missing
        20: {19, 20},
        21: {18, 19},
        32: set(range(4, 14)),  # incomplete GPA and admission score in the FAQ
        33: {*range(7, 14), *range(22, 26)},
        37: {10},  # two phone numbers fused into one digit sequence
    },
    "UB_admission_policies_1439.pdf": {1: {8, 9}},  # reordered weighted and qualifying formulas
}


def load_sources(path=None):
    """{file name: url} from data/sources.csv."""
    with open(path or config.SOURCES_FILE, encoding="utf-8", newline="") as f:
        return {row["file"]: row["url"] for row in csv.DictReader(f)}


def extract_pages(path):
    """The text of each page (a .txt file is one page). Returns (pages, old_source_url or None):
    a .txt file's own "Source: <url> ..." first line is taken out and returned separately."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return [page.extract_text() or "" for page in PdfReader(path).pages], None
    lines = path.read_text(encoding="utf-8").splitlines()
    old_url = None
    if lines and lines[0].startswith("Source:"):
        old_url = lines[0].split()[1]
        lines = lines[1:]
    return ["\n".join(lines)], old_url


def qu_program_availability(text):
    """Label the four availability cells in each Qassim University HTML table row."""
    terms = ("الفصل الأول", "الفصل الثاني")
    headers = {
        "اضغط على اسم الكلية لعرض تخصصاتها ✓ متاح — غير متاح",
        "المقر\tالتخصص\tطلاب\tطالبات",
        "الفصل الأول\tالفصل الثاني\tالفصل الأول\tالفصل الثاني",
    }
    lines = []
    for line in text.splitlines():
        if line in headers:
            continue
        cells = line.split("\t")
        if len(cells) != 6 or set(cells[2:]) - {"✓", "—"}:
            lines.append(line)
            continue
        campus, program, *marks = cells
        men = "، ".join(term for term, mark in zip(terms, marks[:2]) if mark == "✓")
        women = "، ".join(term for term, mark in zip(terms, marks[2:]) if mark == "✓")
        lines.append(f"{program}، المقر: {campus}. الطلاب: {men or 'غير متاح'}. الطالبات: {women or 'غير متاح'}.")
    return "\n".join(lines)


def clean(text):
    """Normalize Arabic glyphs and spacing, remove tatweel/diacritics, and replace U+FFFD."""
    text = PRESENTATION_FORMS.sub(lambda match: unicodedata.normalize("NFKC", match[0]), text)
    text = HARAKAT.sub("", text).replace("�", "'")
    text = ARABIC_THEN_OTHER.sub(r"\1 \2", text)
    text = OTHER_THEN_ARABIC.sub(r"\1 \2", text)
    lines = [SPACES.sub(" ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def repeated_lines(pages):
    """Lines that repeat on most pages: page headers and footers."""
    if len(pages) < REPEAT_MIN_PAGES:
        return set()
    seen = {}
    for page in pages:
        for line in {line for line in page.splitlines() if len(line.split()) >= REPEAT_MIN_WORDS}:
            seen[line] = seen.get(line, 0) + 1
    return {line for line, n in seen.items() if n >= REPEAT_SHARE * len(pages)}


def drop_layout_junk(page, repeated):
    """Remove page headers/footers, page numbers, lone question marks; rejoin kerning splits."""
    lines = []
    for line in page.splitlines():
        if line in repeated or PAGE_NUMBER.fullmatch(line) or ONLY_QUESTION_MARKS.fullmatch(line):
            continue
        lines.append(KERNING_TWO.sub(r"\1\2", KERNING_ONE.sub(r"\1\2", line)))
    return "\n".join(lines)


# Hand-checked layout fixes: PDF extraction separated a section from its title. Each entry puts the title
# back as its own line before the first line that starts with `line_start` (then rag.py's heading rule
# picks it up). Every fix must match exactly once, or it is reported and skipped.
#   (raw file, line_start, title line to insert)
LABEL_FIXES = [
    # The four KFUPM track titles are printed together above their texts; the Vacancies text never names
    # its track, and the Tahsili-test box sits between them (hunter case a03).
    ("KFUPM_admission_guide_2026.pdf", "This track is designated for filling the limited remaining vacancies",
     "Vacancies Admission Track"),
    ("KFUPM_admission_guide_2026.pdf", "• The KFUPM’s Tahsili Test is mandatory only for the Primary",
     "KFUPM’s Tahsili Test"),
]


def fix_bidi(name, body):
    """Arabic PDF lines: BIDI_REWRITES, then item numbers and percent signs. Returns (body, notes, mixed)
    where mixed = the Arabic lines that still hold Latin letters or digits (to check by hand)."""
    notes, mixed, used = [], [], set()
    rewrites = {old: new for file, old, new in BIDI_REWRITES if file == name}
    lines = body.split("\n")
    changed = 0
    for i, line in enumerate(lines):
        if not ARABIC_LETTER.search(line):
            continue
        new = rewrites.get(line, line)
        if line in rewrites:
            used.add(line)
        new = PERCENT_FIRST.sub(r"\1%", ITEM_NUMBER.sub(r"\1. ", new))
        if new != line:
            changed += 1
            lines[i] = new
        if MIXED_RUN.search(re.sub(r"^\d{1,2}\. ", "", new)):  # a leading item number is fine
            mixed.append(new)
    for old in set(rewrites) - used:
        notes.append(f"WARNING bidi rewrite not found, skipped: {old[:40]!r}")
    if changed:
        notes.append(f"bidi: {changed} Arabic lines fixed ({len(used)} hand rewrites)")
    if mixed:
        notes.append(f"CHECK {len(mixed)} mixed Arabic/Latin-digit lines (--show-mixed)")
    return "\n".join(lines), notes, mixed


def apply_label_fixes(name, body):
    """Insert the LABEL_FIXES titles for this raw file. Returns (body, notes)."""
    notes = []
    for file, line_start, title in LABEL_FIXES:
        if file != name:
            continue
        lines = body.split("\n")
        found = [i for i, line in enumerate(lines) if line.startswith(line_start)]
        if len(found) != 1:
            notes.append(f"WARNING label fix {title!r} matched {len(found)} lines, skipped")
            continue
        lines.insert(found[0], title)
        body = "\n".join(lines)
        notes.append(f"label fix: inserted {title!r}")
    return body, notes


KSU_FORMULA = "Admission Criteria 30% high school 30% Qudurat 40% Tahsili"


def keep_ksu_formulas_together(body):
    """Rejoin the verified cells. Give the first direct-admission formula its own passage."""
    cells = re.compile(r"^" + "\\n".join(KSU_FORMULA.split()) + r"$", re.MULTILINE)
    body, count = cells.subn(KSU_FORMULA, body)
    if not count:
        return body, ["WARNING KSU weighted score formula cells not found"]
    label = "King Saud University weighted score formula (Direct Admission): "
    # Spell out the test names as the guide does in the Academic Excellence section.
    expanded = ("30% high school GPA + 30% General Aptitude Test (Qudurat) + "
                "40% Achievement Test (Tahsili).")
    passage = f"\n\n{label}{KSU_FORMULA}.\nWith the full test names, this is {expanded}\n\n"
    body = body.replace(KSU_FORMULA, passage, 1)
    gpa_rule = "- Students must achieve a minimum cumulative GPA of 4.00 out of 5.00"
    body = body.replace(gpa_rule, "Academic Excellence GPA: " + gpa_rule, 1)
    return body, [f"joined {count} KSU weighted score formulas"]


def keep_kfupm_vacancies_formula_together(body):
    """Give the verified Vacancies formula its own passage, separate from KFUPM's Tahsili test."""
    intro = "Admission is competitive and\nbased on the following percentages: "
    wrapped = ("50% for the General Aptitude Test (Qudrat), 40%\n"
               "for the General Achievement Test (Tahsili), and 10% for high school performance.")
    original = intro + wrapped + "\n"
    count = body.count(original)
    if count != 1:
        return body, [f"WARNING KFUPM Vacancies formula matched {count} times, skipped"]
    formula = wrapped.replace("\n", " ")
    passage = f"Admission is competitive.\n\n\nKFUPM Vacancies Admission Track weighted score formula: {formula}\n\n\n"
    return body.replace(original, passage, 1), ["joined KFUPM Vacancies weighted score formula"]


def drop_page(text):
    """Only junk extraction ("/gid" glyph codes) and empty pages are dropped."""
    return "/gid" in text or not text.strip()


def letter_share(text):
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def short_line_share(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return sum(len(line.split()) <= SHORT_LINE_WORDS for line in lines) / len(lines) if lines else 0.0


def prepare(path, url, out_dir, force, known, show_mixed=False):
    """Clean one raw file into out_dir. Returns one report line."""
    out = out_dir / (path.stem + ".txt")
    prefix = universities.prefix_of(path.name)
    notes = []
    if prefix != universities.GENERAL and prefix not in known:
        notes.append(f"WARNING prefix {prefix} is not in universities.csv")
    if out.exists() and not force:
        return f"{path.name}: SKIPPED ({out.name} exists; use --force)"

    pages, old_url = extract_pages(path)
    if old_url and old_url != url:
        notes.append(f"WARNING old Source line {old_url} differs from sources.csv (sources.csv wins)")
    kept, dropped = [], []
    skipped_pages = SKIP_PAGES.get(path.name, ())
    skipped_lines = SKIP_LINES.get(path.name, {})
    cleaned = {}
    for number, page in enumerate(pages, start=1):
        if number in skipped_pages or drop_page(page):
            continue
        if path.name == "QU_undergraduate_admission_1448.txt":
            page = qu_program_availability(page)
        page = clean(page)
        if number in skipped_lines:
            excluded = skipped_lines[number]
            page = "\n".join(line for i, line in enumerate(page.splitlines(), start=1) if i not in excluded)
            notes.append(f"page {number}: omitted unreadable lines {sorted(excluded)}")
        if path.name == "PNU_admission_guide_1448.pdf":
            page = page.replace("٧٤٤١ه", "1447 هـ").replace("٨٤٤١ه", "1448 هـ")
        cleaned[number] = page
    repeated = repeated_lines(list(cleaned.values()))
    for line in sorted(repeated):
        notes.append(f"dropped repeated line {line!r}")
    for number, page in enumerate(pages, start=1):
        if number not in cleaned:
            dropped.append(number)
            continue
        page = drop_layout_junk(cleaned[number], repeated)
        if not page.strip():
            dropped.append(number)
            continue
        if letter_share(page) < LOW_LETTERS:
            notes.append(f"WARNING page {number} has few letters ({letter_share(page):.0%})")
        kept.append(page)
    if not kept:
        return f"{path.name}: NOT INDEXED (no readable pages)"
    body = "\n\n".join(kept)
    body, fix_notes = apply_label_fixes(path.name, body)
    notes += fix_notes
    if path.name == "KSU_admission_criteria.pdf":
        body, formula_notes = keep_ksu_formulas_together(body)
        notes += formula_notes
    elif path.name == "KFUPM_admission_guide_2026.pdf":
        body, formula_notes = keep_kfupm_vacancies_formula_together(body)
        notes += formula_notes
    if path.suffix.lower() == ".pdf":
        body, bidi_notes, mixed = fix_bidi(path.name, body)
        notes += bidi_notes
        if show_mixed:
            notes += [f"\n    mixed: {line}" for line in mixed]

    marks = sum(body.count(mark) for mark in CHECK_MARKS)
    if marks:
        notes.append(f"NEEDS HAND REWRITE ({marks} check marks: a flattened table)")
    if short_line_share(body) > SHORT_LINES_WARN:
        notes.append(f"WARNING {short_line_share(body):.0%} very short lines (table-like?)")

    out.write_text(f"Source: {url}\n\n{body}\n", encoding="utf-8")
    return (f"{path.name} -> {out.name}: {len(body.split())} words, "
            f"dropped pages {dropped or 'none'}" + "".join(f"; {note}" for note in notes))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    parser.add_argument("--show-mixed", action="store_true",
                        help="list the Arabic PDF lines that still mix in Latin letters or digits")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # hide "fontTools is required" noise

    sources = load_sources()
    known = universities.load()
    out_dir = Path(config.CORPUS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(p for p in RAW_DIR.iterdir() if p.is_file())
    for path in raw_files:
        if path.name not in sources:
            print(f"{path.name}: ERROR no row in sources.csv, not written")
            continue
        if path.name in NOT_INDEXED:
            print(f"{path.name}: NOT INDEXED ({NOT_INDEXED[path.name]})")
            continue
        print(prepare(path, sources[path.name], out_dir, args.force, known, args.show_mixed))
    for name in sorted(set(sources) - {p.name for p in raw_files}):
        print(f"WARNING {name} is in sources.csv but not in {RAW_DIR.name}/")


if __name__ == "__main__":
    main()
