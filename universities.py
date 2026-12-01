"""
universities.py - the list of universities (data/universities.csv) and the chunk header for each.

    import universities
    universities.load()["KSU"]["name_en"]        # 'King Saud University'
    universities.prefix_of("KSU_admission_criteria.txt")   # 'KSU'
    universities.header("KSU")   # 'King Saud University (KSU) جامعة الملك سعود admission:'

The list is never hard-coded: add a university by adding a row to the CSV.
GENERAL is not a university: it marks documents that apply to all of them (the Qubool rules).
"""
import csv
import re

import config

GENERAL = "GENERAL"
GENERAL_HEADER = "Saudi unified admission (Qubool):"


def load(path=None):
    """{prefix: {"prefix", "name_en", "name_ar", "aliases": [..]}}, in file order."""
    with open(path or config.UNIVERSITIES_FILE, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {row["prefix"]: {**row, "aliases": [a.strip() for a in row["aliases"].split(";") if a.strip()]}
            for row in rows}


def prefix_of(source):
    """'KSU_admission_criteria.txt' -> 'KSU' (the part before the first underscore)."""
    return source.split("_", 1)[0]


HEADER_STYLES = ("full", "short", "none")
HEADER_STYLE = "full"  # chosen by the Phase D header experiment (scripts/chunk_experiment.py --headers)

# Documents whose chunks need a header that says what they are, not just whose they are.
FILE_HEADERS = {
    # a bare table of dates: without this, nothing in its chunk says it is the application schedule
    "GENERAL_unified_dates_2026_1447.txt":
        "Unified admission platform (Qubool) application schedule, cycle 2026/1447 مواعيد القبول الموحد:",
    # Keep the older-cycle label on every passage from these sources.
    "KFU_admission_conditions_1442.txt":
        "King Faisal University (KFU) جامعة الملك فيصل admission (older cycle 1442 AH):",
    "NU_admission_guide_1447.txt":
        "Najran University (NU) جامعة نجران admission (older cycle 1447 AH):",
    "PSAU_admission_criteria_1447.txt":
        "Prince Sattam bin Abdulaziz University (PSAU) جامعة الأمير سطام بن عبدالعزيز admission (older cycle 1447 AH):",
    "PSAU_admission_guide_1447.txt":
        "Prince Sattam bin Abdulaziz University (PSAU) جامعة الأمير سطام بن عبدالعزيز admission (older cycle 1447 AH):",
    "UB_admission_policies_1439.txt":
        "University of Bisha (UB) جامعة بيشة admission (older cycle 1439 AH):",
    "UHB_admission_criteria_1445.txt":
        "University of Hafr Al Batin (UHB) جامعة حفر الباطن admission (older cycle 1445 AH):",
    "UOH_admission_faq_1446.txt":
        "University of Ha'il (UOH) جامعة حائل admission (older cycle 1446 AH):",
    "UT_undergraduate_admission_1446.txt":
        "University of Tabuk (UT) جامعة تبوك admission (older cycle 1446 AH):",
}


def header(prefix, table=None, style=None, source=None):
    """The line put in front of every chunk of this university's documents.

    style (None = HEADER_STYLE):
        "full"  -> 'King Saud University (KSU) جامعة الملك سعود admission:'
        "short" -> 'KSU جامعة الملك سعود:'  (prefix + official Arabic name; aliases can be old names)
        "none"  -> ''
    GENERAL documents get GENERAL_HEADER unless the style is "none".
    source: a corpus file name; one listed in FILE_HEADERS gets its own header (unless the style is "none").
    """
    style = style or HEADER_STYLE
    if style not in HEADER_STYLES:
        raise ValueError(f"unknown header style {style!r}; use one of: {', '.join(HEADER_STYLES)}")
    if style == "none":
        return ""
    if source in FILE_HEADERS:
        return FILE_HEADERS[source]
    if prefix == GENERAL:
        return GENERAL_HEADER
    row = (table or load())[prefix]
    if style == "short":
        return f"{prefix} {row['name_ar']}:"
    return f"{row['name_en']} ({prefix}) {row['name_ar']} admission:"


def _names(row):
    """Every way to name one university: its prefix, English and Arabic names and aliases."""
    return [row["prefix"], row["name_en"], row["name_ar"], *row["aliases"]]


def _pattern(name):
    """Latin names match as whole words ("KAU" never matches inside "KAUST"); Arabic names match
    anywhere, because Arabic glues prefixes like ب and ل to the next word (بجامعة الملك سعود)."""
    escaped = re.escape(name)
    if re.search(r"[A-Za-z]", name):
        return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(escaped)


def mentioned(text, table=None):
    """The prefixes of the universities named in a text, in order of first mention. Longest names are
    matched first and their text is blanked, so a short alias never matches inside a longer name."""
    table = table or load()
    names = sorted(((name, prefix) for prefix, row in table.items() for name in _names(row)),
                   key=lambda pair: -len(pair[0]))
    found = []
    for name, prefix in names:
        for match in _pattern(name).finditer(text):
            found.append((match.start(), prefix))
            text = text[:match.start()] + " " * len(match.group()) + text[match.end():]
    return list(dict.fromkeys(prefix for _, prefix in sorted(found)))


def resolve(name, table=None):
    """A prefix for a university named any way ("ksu", "King Saud University", "جامعة الملك سعود"),
    or None when the name is not in universities.csv."""
    table = table or load()
    if name.strip().upper() in table:
        return name.strip().upper()
    found = mentioned(name, table)
    return found[0] if len(found) == 1 else None
