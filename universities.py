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


def header(prefix, table=None):
    """The line put in front of every chunk of this university's documents."""
    if prefix == GENERAL:
        return GENERAL_HEADER
    row = (table or load())[prefix]
    return f"{row['name_en']} ({prefix}) {row['name_ar']} admission:"
