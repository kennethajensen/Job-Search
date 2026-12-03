"""Local parsing and application matching. This module has no API code or imports."""

import csv
import json
import os
import re
import tempfile

FIELDS = [
    "Posting ID",
    "Company",
    "Job title",
    "Application date",
    "Role archetype",
    "Classification evidence",
    "Management evidence status",
    "Management phrases",
    "Explicit IC wording",
    "Title level",
    "Direct reports",
    "Classification rationale",
    "Confidence",
    "Uncertainty",
    "Review method",
    "Model",
    'Initial classification',
    'Initial confidence',
    'Independent review classification',
    'Independent review confidence',
    'Initial model',
    'Review model',
    'Archetype agreement',
    'Management evidence agreement',
    'Adjudication model',
    'Adjudication rationale',
    'Final classification',
    'Final confidence',
]


def parse_source(path):
    """Yield metadata and description text from numbered posting blocks.

    Args:
        path (Path): UTF-8 source file, optionally containing a byte-order mark.

    Yields:
        tuple[dict, str]: Posting metadata (integer ID, company, title, and
        application date) and the stripped description, in source order.

    Raises:
        ValueError: Posting blocks are missing, incomplete, duplicated, or
            lack the 80-hyphen header separator.
        OSError: The source file cannot be read.

    Notes:
        Reading and validation occur when the generator is iterated. Missing
        header fields are returned as empty strings.
    """
    s = path.read_text(encoding="utf-8-sig")
    blocks = re.findall(
        r"^BEGIN JOB DESCRIPTION (\d+)\s*\n(.*?)^END JOB DESCRIPTION \1\s*$",
        s,
        re.M | re.S,
    )
    starts = re.findall(r"^BEGIN JOB DESCRIPTION (\d+)\s*$", s, re.M)
    if (
        not blocks
        or len(blocks) != len(starts)
        or len(set(int(n) for n in starts)) != len(starts)
    ):
        raise ValueError("Missing, incomplete or duplicate posting blocks")
    for n, b in blocks:
        header, sep, body = b.partition("-" * 80)
        if not sep:
            raise ValueError(f"Missing description separator: {n}")

        def meta(k):
            """Read a metadata value from the enclosing posting header.

            Args:
                k (str): Header field name to match literally.

            Returns:
                str: The stripped field value, or an empty string when absent.
            """
            m = re.search(r"^" + re.escape(k) + r":\s*([^\n]*)", header, re.M)
            return m.group(1).strip() if m else ""

        yield {
            "Posting ID": int(n),
            "Company": meta("Company"),
            "Job title": meta("Job title"),
            "Application date": meta("Application date"),
        }, body.strip()


def link_tracker(args, postings, rows):
    """Match classified postings to applications and write an enriched CSV.

    Args:
        args (argparse.Namespace): Paths in source, tracker, aliases, and
            tracker_output. Aliases must be a JSON list of nonempty lists
            containing nonblank company names.
        postings (list[tuple[dict, str]]): Parsed metadata/description pairs
            corresponding to the classification rows.
        rows (list[dict]): Classifications with Posting ID and FIELDS values.

    Returns:
        None.

    Raises:
        ValueError: Alias structure or required tracker headers are invalid,
            or the tracker already contains enrichment columns.
        OSError: An input cannot be read or the output cannot be written.
        json.JSONDecodeError: The aliases file is not valid JSON.
        ImportError: A matching dependency is unavailable.

    Notes:
        Uses company aliases, titles, dates, and corroborating identifiers;
        interview outcomes do not influence matching. Stronger candidates
        are assigned first, near-ties are rejected, and tracker row order
        and values are preserved for rows with nonblank Date, Company, and
        Position Name. Other rows are excluded before matching.
        Atomically replaces tracker_output with a
        UTF-8 CSV containing a byte-order mark, then prints a summary.
        The output directory must already exist. No API requests are made.
    """
    # Keep matching dependencies optional for classification-only runs.
    from rapidfuzz import fuzz
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    import unicodedata
    from datetime import datetime

    def norm(x):
        """Normalize a value into lowercase alphanumeric words.

        Args:
            x (object): Value converted to text before Unicode normalization.

        Returns:
            str: ASCII letter/digit tokens separated by single spaces, with
            ampersands expanded to "and".
        """
        return " ".join(
            re.findall(
                r"[a-z0-9]+",
                unicodedata.normalize("NFKC", str(x)).lower().replace("&", " and "),
            )
        )

    def co(x):
        """Normalize a company name and remove common legal suffix tokens.

        Args:
            x (object): Company name accepted by norm.

        Returns:
            str: Normalized words excluding inc, llc, ltd, corporation, corp,
            company, and plc wherever those tokens occur.
        """
        return " ".join(
            w
            for w in norm(x).split()
            if w not in {"inc", "llc", "ltd", "corporation", "corp", "company", "plc"}
        )

    # Company aliases come exclusively from the JSON file; there is no inline fallback.
    aliases = json.loads(args.aliases.read_text(encoding="utf-8-sig"))
    if not isinstance(aliases, list) or any(
        not isinstance(group, list)
        or not group
        or any(not isinstance(name, str) or not name.strip() for name in group)
        for group in aliases
    ):
        raise ValueError(
            f"{args.aliases}: expected a JSON array of nonempty company-name arrays"
        )
    alias = {co(x): co(group[0]) for group in aliases for x in group}

    def canonical(x):
        """Resolve a company name through the enclosing alias lookup.

        Args:
            x (object): Company name to normalize and resolve.

        Returns:
            str: Normalized first name in the matching JSON alias group, or the
            normalized input when no alias is registered.
        """
        return alias.get(co(x), co(x))

    def company(a, b):
        """Score company-name similarity and identify supporting evidence.

        Args:
            a (str): Company name from the posting.
            b (str): Company name from the application tracker.

        Returns:
            tuple[float, str]: Similarity score on a 0-100 scale and evidence
            label. Empty names score zero; canonical matches score 100;
            shared recruiter/client annotations score 96; remaining names use
            fuzzy character similarity. Scores are not probabilities.
        """
        a0, b0 = canonical(a), canonical(b)
        if not a0 or not b0:
            return 0, ""
        if a0 == b0:
            return 100, "company/alias"
        # Parenthetical recruiter/client annotations are evidence only with corroboration.
        parts = lambda x: [
            canonical(y) for y in re.split(r"\(|\)|\bvia\b", x, flags=re.I) if co(y)
        ]
        if set(parts(a)) & set(parts(b)):
            return 96, "recruiter/client annotation"
        return fuzz.ratio(a0, b0), "company similarity"

    def title(x):
        """Normalize a title and expand known role abbreviations.

        Args:
            x (object): Job title accepted by norm.

        Returns:
            str: Normalized title with recognized tokens such as sr, ds, and ml
            expanded; unrecognized tokens retain their normalized spelling.
        """
        mapping = {
            "sr": "senior",
            "mgr": "manager",
            "dir": "director",
            "ds": "data science",
            "ml": "machine learning",
            "ai": "artificial intelligence",
            "vp": "vice president",
            "genai": "generative artificial intelligence",
            "sci": "science",
            "eng": "engineering",
        }
        return " ".join(mapping.get(w, w) for w in norm(x).split())

    def level(x):
        """Find a seniority marker using the configured precedence order.

        Args:
            x (str): Normalized title, typically returned by title.

        Returns:
            str: First whole-word marker by priority: vice president, director,
            head, manager, principal, staff, lead, then senior. Returns an empty
            string if no marker matches; matching is case-sensitive.
        """
        return next(
            (
                k
                for k in [
                    "vice president",
                    "director",
                    "head",
                    "manager",
                    "principal",
                    "staff",
                    "lead",
                    "senior",
                ]
                if re.search(r"\b" + k + r"\b", x)
            ),
            "",
        )

    def date(x):
        """Parse a source or tracker date using the supported formats.

        Args:
            x (str): Date text, optionally padded with whitespace.

        Returns:
            datetime | None: Naive datetime parsed as YYYY.MM.DD, YYYY-MM-DD,
            or MM/DD/YYYY, or None if none of these formats match.
        """
        for fmt in ("%Y.%m.%d", "%Y-%m-%d", "%m/%d/%Y"):
            try:
                return datetime.strptime(x.strip(), fmt)
            except ValueError:
                pass
        return None

    def filename(x):
        """Normalize a basename from Windows or POSIX path text.

        Args:
            x (str): Path or filename; both slash styles are recognized.

        Returns:
            str: Final path component normalized by norm. No filesystem access
            or path existence check is performed.
        """
        return norm(re.split(r"[/\\]", x)[-1])

    raw = args.source.read_text(encoding="utf-8-sig")
    blocks = {
        int(i): b
        for i, b in re.findall(
            r"^BEGIN JOB DESCRIPTION (\d+)\s*\n(.*?)^END JOB DESCRIPTION \1\s*$",
            raw,
            re.M | re.S,
        )
    }
    with args.tracker.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        tracker = list(reader)
    if not {"Company", "Position Name", "Date", "Job ID", "Job Posting"} <= set(
        headers
    ):
        raise ValueError("Tracker missing required columns")
    # Ignore empty, whitespace-only, or missing required application values.
    # Filter before matching so excluded rows cannot consume a posting match.
    original_tracker_count = len(tracker)
    tracker = [
        row for row in tracker
        if all((row.get(field) or "").strip() for field in ("Date", "Company", "Position Name"))
    ]
    valid = list(range(len(tracker)))
    fields = [
        "Link status",
        "Link method",
        "Link confidence",
        "Link evidence",
        "Link date difference days",
        "Link company similarity",
        "Link title similarity",
        "Link duplicate candidate",
    ] + ["Posting " + k for k in FIELDS]
    if set(fields) & set(headers):
        raise ValueError(
            "Tracker already contains enrichment columns; use original tracker"
        )
    out = [{**row, "Link status": "Unmatched"} for row in tracker]
    # Candidate tuple: tier, score, method, evidence, date gap, company/title scores.
    candidates = {}
    n = len(rows)
    m = len(valid)
    for i, r in enumerate(rows):
        block = blocks[int(r["Posting ID"])]
        src = re.search(r"^Source file: (.*)$", block, re.M)
        src = src.group(1).strip() if src else ""
        a = title(r["Job title"])
        da = date(r["Application date"])
        for k, j in enumerate(valid):
            t = tracker[j]
            b = title(t["Position Name"])
            db = date(t["Date"])
            d = abs((da - db).days) if da and db else None
            c, relationship = company(r["Company"], t["Company"])
            sim = max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b))
            semantic = max(sim, fuzz.token_set_ratio(a, b) * 0.96)
            conflict = bool(level(a) and level(b) and level(a) != level(b))
            jid = t["Job ID"].strip()
            hit = bool(
                len(jid) >= 4
                and re.search(
                    r"(?<![\w-])" + re.escape(jid) + r"(?![\w-])", block, re.I
                )
            )
            fn = bool(src and filename(src) == filename(t["Job Posting"]))
            if hit and (c >= 75 and sim >= 50 or fn):
                score = 99
                method = "Job ID + corroboration"
                tier = 1
            elif fn and (c >= 75 or sim >= 65):
                score = 97
                method = "Exact source filename + corroboration"
                tier = 1 if c >= 75 else 2
            elif c == 100 and sim == 100 and d == 0:
                score = 95
                method = "Exact company/title/date"
                tier = 1
            elif c >= 96 and sim == 100 and d is not None and d <= 7:
                score = 93 - d
                method = "Company/title + nearby date"
                tier = 1
            elif c >= 85 and sim >= 78 and d is not None and d <= 3 and not conflict:
                score = round(80 + (c - 85) * 0.2 + (sim - 78) * 0.3 - d)
                method = "Fuzzy company/title/date"
                tier = 1
            elif (
                c >= 96 and semantic >= 86 and d is not None and d <= 7 and not conflict
            ):
                score = round(82 + (semantic - 86) * 0.4 - d * 0.5)
                method = "Alias/recruiter + semantic title/date"
                tier = 2
            else:
                continue
            evidence = (
                f"{relationship}; title similarity {sim:.1f}; semantic similarity {semantic:.1f}; date difference {d}; "
                + (f"ID {jid}; " if hit else "")
                + (f"filename {src}" if fn else "")
            )
            candidates[i, k] = (tier, min(100, score), method, evidence, d, c, sim)
    used_i = set()
    used_k = set()
    # Assign stronger matches first, reserving each posting and application once.
    # Extra zero-score columns allow postings to remain unmatched.
    for tier in (1, 2):
        matrix = np.zeros((n, m + n))
        for (i, k), v in candidates.items():
            if v[0] == tier and i not in used_i and k not in used_k:
                matrix[i, k] = v[1]
        if not n:
            break
        ii, kk = linear_sum_assignment(matrix, maximize=True)
        for i, k in zip(ii, kk):
            if k >= m or not matrix[i, k]:
                continue
            v = candidates[i, k]
            alternatives = [matrix[i, l] for l in range(m) if l != k] + [
                matrix[h, k] for h in range(n) if h != i
            ]
            # Reject near-ties in either direction rather than choosing an uncertain link.
            if alternatives and max(alternatives) >= v[1] - 2:
                continue
            used_i.add(i)
            used_k.add(k)
            r = out[valid[k]]
            r.update(
                {
                    "Link status": "Matched",
                    "Link method": v[2],
                    "Link confidence": v[1],
                    "Link evidence": v[3],
                    "Link date difference days": v[4],
                    "Link company similarity": round(v[5], 1),
                    "Link title similarity": round(v[6], 1),
                }
            )
            r.update({"Posting " + key: rows[i].get(key, "") for key in FIELDS})
    for k, j in enumerate(valid):
        if k not in used_k and any(l == k for i, l in candidates):
            out[j]["Link status"] = "Ambiguous / competing candidate"
    # Flag duplicate captures without reusing an application outcome.
    bodies = {int(meta["Posting ID"]): body for meta, body in postings}
    for i, r in enumerate(rows):
        if i in used_i:
            continue
        for k in used_k:
            target = out[valid[k]]
            pid = target["Posting Posting ID"]
            other = next(x for x in rows if str(x["Posting ID"]) == str(pid))
            if (
                company(r["Company"], other["Company"])[0] < 96
                or fuzz.token_sort_ratio(
                    title(r["Job title"]), title(other["Job title"])
                )
                < 90
            ):
                continue
            similarity = fuzz.ratio(bodies[int(r["Posting ID"])], bodies[int(pid)])
            if similarity >= 90:
                target["Link duplicate candidate"] = (
                    target.get("Link duplicate candidate", "")
                    + f' {r["Posting ID"]} ({similarity:.1f}% description similarity);'
                ).strip()
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        dir=args.tracker_output.parent,
        delete=False,
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(headers) + fields)
        writer.writeheader()
        writer.writerows(out)
        tmp = f.name
    os.replace(tmp, args.tracker_output)
    print(
        f"Tracker: {len(valid)} applications, {len(used_k)} linked; "
        f"{len(tracker)} rows retained, {original_tracker_count - len(tracker)} rows excluded. "
        f"Output: {args.tracker_output}"
    )
