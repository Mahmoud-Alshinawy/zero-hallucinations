"""
prepare_corpus.py - turn the raw downloads into the clean corpus that gets indexed.

    python scripts/prepare_corpus.py            # writes data/saudi_admissions/*.txt (skips existing files)
    python scripts/prepare_corpus.py --force    # overwrites them

Raw files: data/saudi_admissions_raw/ (never indexed). One .txt per raw file goes to config.CORPUS_DIR.
The first line of every output is "Source: <url>", with the url taken from data/sources.csv.
Cleaning: drop Arabic tatweel and diacritics (letters are NOT folded), space between Arabic and
Latin letters or digits, U+FFFD -> apostrophe, collapse runs of spaces (line breaks are kept).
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
    for number, page in enumerate(pages, start=1):
        if drop_page(page):
            dropped.append(number)
            continue
        page = clean(page)
        if letter_share(page) < LOW_LETTERS:
            notes.append(f"WARNING page {number} has few letters ({letter_share(page):.0%})")
        kept.append(page)
    body = "\n\n".join(kept)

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
