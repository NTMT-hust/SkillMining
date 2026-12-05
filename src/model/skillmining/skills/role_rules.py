"""Conservatively infer broad IT/BA roles from job titles without an LLM."""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


def normalize_title(value: str) -> str:
    """Case-fold and remove Vietnamese diacritics for rule matching."""
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9+#]+", " ", plain).strip()


def _has(text: str, patterns: tuple[str, ...]) -> list[str]:
    return [pattern for pattern in patterns if re.search(rf"\b{pattern}\b", text)]


BA_PATTERNS = (
    r"business analyst", r"business systems? analyst", r"business analysis",
    r"chuyen vien phan tich nghiep vu", r"phan tich nghiep vu",
    r"chuyen vien phan tich kinh doanh", r"business analyst intern",
    r"ba intern", r"ba fresher", r"ba consultant", r"ba specialist",
)
IT_PATTERNS = (
    r"software engineer", r"software developer", r"developer", r"programmer",
    r"devops", r"sre", r"qa engineer", r"qa tester", r"software tester",
    r"tester", r"quality assurance", r"data engineer", r"data scientist",
    r"database administrator", r"dba", r"system administrator", r"sysadmin",
    r"network engineer", r"security engineer", r"cybersecurity",
    r"frontend", r"front end", r"backend", r"back end", r"full stack",
    r"mobile developer", r"ios developer", r"android developer",
    r"cloud engineer", r"solution architect", r"software architect",
    r"machine learning engineer", r"ai engineer", r"it support engineer",
    r"web developer", r"web engineer", r"lap trinh vien", r"ky su phan mem",
    r"ky su cong nghe thong tin", r"kiem thu vien",
)
BOUNDARY_PATTERNS = (
    r"data analyst", r"product owner", r"project manager",
    r"product manager", r"business analyst.*product owner",
)
OTHER_PATTERNS = (
    r"recruiter", r"human resources", r"\bhr\b", r"sales", r"marketing",
    r"accountant", r"accounting", r"customer support", r"customer service",
    r"administrative assistant", r"office administrator",
)


def classify_title(title: str) -> tuple[str, str]:
    """Return (role, rule cues); ambiguous/boundary titles remain uncertain."""
    text = normalize_title(title)
    ba = _has(text, BA_PATTERNS)
    it = _has(text, IT_PATTERNS)
    boundary = _has(text, BOUNDARY_PATTERNS)
    other = _has(text, OTHER_PATTERNS)

    # A technical role paired with a BA role is the clearest hybrid case.
    if ba and it:
        return "both", "BA=" + "|".join(ba) + ";IT=" + "|".join(it)
    if ba:
        return "BA", "BA=" + "|".join(ba)
    if boundary:
        return "uncertain", "boundary=" + "|".join(boundary)
    if it:
        return "IT", "IT=" + "|".join(it)
    if other:
        return "other", "other=" + "|".join(other)
    return "uncertain", "no_confident_title_rule"


def classify_csv(input_csv: Path, output_csv: Path) -> Counter[str]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with input_csv.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"posting_id", "title"}.issubset(reader.fieldnames):
            raise ValueError("Input CSV must contain posting_id and title columns.")
        with output_csv.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(
                target, fieldnames=("posting_id", "role", "method", "matched_cues")
            )
            writer.writeheader()
            for row in reader:
                posting_id = (row.get("posting_id") or "").strip()
                if not posting_id:
                    continue
                role, cues = classify_title(row.get("title") or "")
                counts[role] += 1
                writer.writerow({
                    "posting_id": posting_id,
                    "role": role,
                    "method": "title_rules_v1",
                    "matched_cues": cues,
                })
    return counts


def add_roles_to_annotations(role_csv: Path, input_jsonl: Path, output_jsonl: Path) -> int:
    """Join rule-based roles onto sentence JSONL without making model calls."""
    with role_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        roles = {
            row["posting_id"]: row["role"]
            for row in csv.DictReader(stream)
            if row.get("posting_id") and row.get("role")
        }
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with input_jsonl.open("r", encoding="utf-8-sig") as source, \
            output_jsonl.open("w", encoding="utf-8", newline="\n") as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            record["role"] = roles.get(str(record.get("posting_id", "")), "uncertain")
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, help="optional BIO JSONL to enrich with these roles")
    parser.add_argument("--annotations-output", type=Path, help="new enriched JSONL path")
    args = parser.parse_args()
    if bool(args.annotations) != bool(args.annotations_output):
        parser.error("Use --annotations and --annotations-output together.")
    counts = classify_csv(args.postings, args.output)
    print(f"Wrote {sum(counts.values()):,} title-based role labels to {args.output}")
    for role in ("IT", "BA", "both", "other", "uncertain"):
        print(f"{role}: {counts[role]:,}")
    if args.annotations:
        sentence_count = add_roles_to_annotations(
            args.output, args.annotations, args.annotations_output
        )
        print(f"Wrote {sentence_count:,} role-enriched annotation sentences.")


if __name__ == "__main__":
    main()
