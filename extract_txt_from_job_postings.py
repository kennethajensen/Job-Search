"""Combine PDF, DOCX, and TXT job postings into one UTF-8 text file.

Install dependencies: python -m pip install pypdf python-docx
Run: python extract_txt_from_job_postings.py
Optional: python extract_txt_from_job_postings.py --folder "path" --output "combined.txt"
PDFs must contain selectable text; scanned pages are flagged for OCR.
"""

import argparse
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


DEFAULT_FOLDER = Path(
    r"C:\Users\kenne\OneDrive\Documents\Job Search\[02] Job Postings"
)
SUPPORTED = {".pdf", ".docx", ".txt"}


def extract_application_date(path):
    """Prefer a valid YYYY.MM.DD / YYYY-MM-DD filename date.

    Creation dates use the computer's local timezone and are a fallback,
    not a verified publication date. Never substitute Unix change time.
    """
    for match in re.finditer(
        r"(?<!\d)(\d{4})([.\-])(\d{1,2})\2(\d{1,2})(?!\d)", path.stem
    ):
        try:
            value = date(int(match[1]), int(match[3]), int(match[4]))
        except ValueError:
            continue
        return value.isoformat(), "Filename"
    try:
        stat = path.stat()
        created = getattr(stat, "st_birthtime", None)
        if created is None and os.name == "nt":
            created = stat.st_ctime  # Creation time on older Windows Python.
        if created is not None:
            return datetime.fromtimestamp(created).date().isoformat(), "File creation date (fallback)"
    except (OSError, ValueError, OverflowError):
        pass
    return "Not identified", "No valid filename date or available creation date"


def extract_metadata(path, text):
    """Use the collection's Company - Title naming convention, then labels.

    Company preserves the listed organization, which may be a recruiter.
    Do not guess a job title from responsibilities or qualifications.
    """
    # Remove trailing filing dates (including observed date typos), not
    # meaningful parentheses such as (SME), (L4), or (12-month Contract).
    stem = re.sub(r"\s*\(\d{4}[.\-/]\d[\d.\-/]*\)(?:pdf)?$", "", path.stem,
                  flags=re.IGNORECASE).strip()
    parts = re.split(r"\s+[-–—]\s+", stem, maxsplit=1)
    company, title = "", ""
    sources = []
    if len(parts) == 2 and all(part.strip() for part in parts):
        company, title = (part.strip() for part in parts)
        sources.append("Company and job title from filename")

    # Only accept explicit metadata labels near the beginning of the posting.
    heading = "\n".join(text.splitlines()[:40])
    for field, pattern in (
        ("company", r"^\s*(?:Company(?: name)?|Employer)\s*:\s*([^\n]+)"),
        ("title", r"^\s*(?:Job title|Position title|Title|Position|Role)\s*:\s*([^\n]+)"),
    ):
        if (field == "company" and company) or (field == "title" and title):
            continue
        match = re.search(pattern, heading, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            value = match.group(1).strip()
            if field == "company":
                company = value
            else:
                title = value
            sources.append(f"{field.capitalize()} from labeled document text")

    # A company-only filename is useful but is explicitly marked as unverified.
    if not company and len(parts) == 1:
        company = stem
        sources.append("Company from filename (unverified)")
    return company or "Not identified", title or "Not identified", "; ".join(sources) or "Not identified"


def word_text(container):
    """Preserve paragraph/table order, including tables inside cells."""
    parts = []
    for block in container.iter_inner_content():
        if isinstance(block, Paragraph):
            parts.append(block.text)
        elif isinstance(block, Table):
            for row in block.rows:
                parts.append(" | ".join(word_text(cell) for cell in row.cells))
    return "\n".join(parts)


def extract_text(path):
    """Return extracted text and any warnings without silently dropping pages."""
    warnings = []
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        pages = []
        for number, page in enumerate(reader.pages, 1):
            content = (page.extract_text() or "").strip()
            if not content:
                warnings.append(f"Page {number} has no extractable text; OCR may be needed.")
                content = "[No extractable text on this page.]"
            pages.append(content)
        text = "\n\n".join(pages)
    elif path.suffix.lower() == ".docx":
        text = word_text(Document(path))
    else:
        raw = path.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = raw.decode("utf-16")
        else:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1252")
                warnings.append("Decoded text using Windows-1252 instead of UTF-8.")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("No text found; an image-only document may require OCR.")
    return text, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--output", type=Path, default=Path("data") / "combined_job_descriptions.txt")
    args = parser.parse_args()
    folder = args.folder.resolve()
    output = args.output.resolve()
    if not folder.is_dir():
        parser.error(f"Source folder does not exist: {folder}")
    if output.suffix.lower() != ".txt":
        parser.error("Output must be a .txt file.")
    files = sorted(
        (p for p in folder.rglob("*") if p.is_file() and p.resolve() != output
         and not p.name.startswith("~$")),
        key=lambda p: p.relative_to(folder).as_posix().casefold(),
    )
    supported = [p for p in files if p.suffix.lower() in SUPPORTED]
    skipped = [p for p in files if p.suffix.lower() not in SUPPORTED]
    if not supported:
        parser.error("No PDF, DOCX, or TXT files found.")

    sections = []
    extracted = failed = warned = 0
    for number, path in enumerate(supported, 1):
        name = path.relative_to(folder).as_posix()
        try:
            text, warnings = extract_text(path)
            extracted += 1
            if warnings:
                warned += 1
                for warning in warnings:
                    print(f"WARNING: {name}: {warning}", file=sys.stderr)
            status = "Extracted" if not warnings else "Extracted with warnings"
        except Exception as exc:
            failed += 1
            status = "EXTRACTION FAILED"
            text = f"[Extraction failed: {exc}]"
            warnings = []
            print(f"ERROR: {name}: {exc}", file=sys.stderr)
        company, title, metadata_source = extract_metadata(path, text)
        application_date, date_source = extract_application_date(path)
        sections.append(
            f"{'=' * 80}\nBEGIN JOB DESCRIPTION {number:04d}\n"
            f"Company: {company}\nJob title: {title}\nMetadata source: {metadata_source}\n"
            f"Application date: {application_date}\nApplication date source: {date_source}\n"
            f"Source file: {name}\nFile type: {path.suffix.lower()}\nStatus: {status}\n"
            + "".join(f"Warning: {warning}\n" for warning in warnings)
            + f"{'-' * 80}\n\n{text}\n\n"
            f"END JOB DESCRIPTION {number:04d}\n{'=' * 80}\n"
        )

    header = (
        f"COMBINED JOB DESCRIPTIONS\nSource folder: {folder}\n"
        f"Files: {len(supported)} | Extracted: {extracted} | Failed: {failed}"
        f" | With warnings: {warned}\n"
    )
    if skipped:
        header += "Unsupported files skipped:\n" + "\n".join(
            str(p.relative_to(folder)) for p in skipped
        ) + "\n"
    output.write_text(header + "\n" + "\n".join(sections), encoding="utf-8")
    print(f"Saved {extracted}/{len(supported)} job descriptions to {output}")
    print(f"Failed: {failed}; files with warnings: {warned}; unsupported: {len(skipped)}")
    # Extraction warnings remain visible but do not block downstream classification.
    # Failed extractions and unsupported files still require attention.
    return 1 if failed or skipped else 0


if __name__ == "__main__":
    sys.exit(main())
