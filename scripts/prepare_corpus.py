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
Only pages that contain "/gid" or are empty are dropped; the rest are reported, never silently changed.
"""
import argparse
import csv
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import universities  # noqa: E402

RAW_DIR = config.ROOT / "data" / "saudi_admissions_raw"

ARABIC = "؀-ۿ"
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


def clean(text):
    """Remove tatweel/diacritics, U+FFFD -> ', space Arabic from Latin/digits, collapse spaces."""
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


def drop_page(text):
    """Only junk extraction ("/gid" glyph codes) and empty pages are dropped."""
    return "/gid" in text or not text.strip()


def letter_share(text):
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def short_line_share(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return sum(len(line.split()) <= SHORT_LINE_WORDS for line in lines) / len(lines) if lines else 0.0


def prepare(path, url, out_dir, force, known):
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
    cleaned = {number: clean(page) for number, page in enumerate(pages, start=1) if not drop_page(page)}
    repeated = repeated_lines(list(cleaned.values()))
    for line in sorted(repeated):
        notes.append(f"dropped repeated line {line!r}")
    for number, page in enumerate(pages, start=1):
        if number not in cleaned:
            dropped.append(number)
            continue
        page = drop_layout_junk(cleaned[number], repeated)
        if letter_share(page) < LOW_LETTERS:
            notes.append(f"WARNING page {number} has few letters ({letter_share(page):.0%})")
        kept.append(page)
    body = "\n\n".join(kept)
    body, fix_notes = apply_label_fixes(path.name, body)
    notes += fix_notes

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
        print(prepare(path, sources[path.name], out_dir, args.force, known))
    for name in sorted(set(sources) - {p.name for p in raw_files}):
        print(f"WARNING {name} is in sources.csv but not in {RAW_DIR.name}/")


if __name__ == "__main__":
    main()
