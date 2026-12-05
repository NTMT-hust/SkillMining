"""Field coverage of saved posting pages: can the saved HTML actually be parsed?

Run during the pilot, before anyone saves hundreds of pages by hand. If a board's
saved pages lack the posting body, the saving method has to change first.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

from .jobposting import MIN_DESCRIPTION_CHARS, extract, visible_chars

# Column key, column header. The first four are required by gate G1.
CHECKS = (
    ("jsonld", "JSON-LD"),
    ("title", "Title"),
    ("description", "Description"),
    ("location", "Location"),
    ("date_posted", "Posted"),
    ("valid_through", "Deadline"),
    ("salary", "Salary"),
    ("skill_tags", "Skill tags"),
)
REQUIRED = ("title", "description", "location")
REQUIRED_SHARE = 0.95  # WP-3.1: at least 95% of postings have these fields
SALARY_SHARE = 0.40  # salary is described only above this coverage


def check_page(page: str) -> dict[str, bool | int]:
    """Which fields one saved page yields, plus the size of its description."""
    posting = extract(page)
    return {
        "jsonld": posting.has_jsonld,
        "title": bool(posting.title),
        "description": len(posting.description_text) >= MIN_DESCRIPTION_CHARS,
        "location": bool(posting.locations),
        "date_posted": bool(posting.date_posted),
        "valid_through": bool(posting.valid_through),
        "salary": posting.salary_min is not None or posting.salary_max is not None,
        "skill_tags": bool(posting.skill_tags),
        "description_chars": len(posting.description_text),
        "visible_chars": visible_chars(page),
    }


def check_rows(data_dir: Path, rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Check every manifest row with status ok. Returns one record per page."""
    records: list[dict[str, object]] = []
    for row in rows:
        if row["status"] != "ok":
            continue
        page = (data_dir / row["file"]).read_bytes().decode("utf-8", errors="replace")
        records.append({"source": row["source"], "file": row["file"], **check_page(page)})
    return records


def report(records: list[dict[str, object]]) -> list[str]:
    """Coverage per source as text lines, with the G1 verdict for each source."""
    by_source: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        by_source[str(record["source"])].append(record)

    header = f"{'Source':<14}{'Pages':>7}" + "".join(f"{label:>12}" for _, label in CHECKS)
    lines = [header + f"{'Descr. chars':>13}{'Page chars':>12}"]
    verdicts = []
    for source in sorted(by_source):
        group = by_source[source]
        share = {key: sum(bool(r[key]) for r in group) / len(group) for key, _ in CHECKS}
        cells = "".join(f"{share[key]:>12.0%}" for key, _ in CHECKS)
        medians = "".join(
            f"{int(statistics.median([int(str(r[key])) for r in group])):>{width},}"
            for key, width in (("description_chars", 13), ("visible_chars", 12))
        )
        lines.append(f"{source:<14}{len(group):>7}{cells}{medians}")

        missing = [label for key, label in CHECKS if key in REQUIRED
                   and share[key] < REQUIRED_SHARE]
        verdict = "PASS" if not missing else "FAIL, missing: " + ", ".join(missing)
        salary = (
            "enough to describe" if share["salary"] >= SALARY_SHARE else "below the 40% threshold"
        )
        verdicts.append(
            f"{source}: title, description, location ≥ 95%: {verdict}. Salary: {salary}."
        )
    return lines + [""] + verdicts
