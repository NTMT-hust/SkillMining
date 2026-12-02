"""Apply M1 dictionary matching or aggregate M2 mentions on a postings CSV.

Produces private mention logs and aggregate prevalence (RQ1), co-occurrence
pairs with Jaccard and lift (RQ2), broad-location prevalence with sample-size
thresholds (RQ3), and group denominators (corpus_profile.csv).
"""

from __future__ import annotations

import argparse
import csv
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .dictionary import SkillMatcher, SkillMention, read_dictionary

_MENTION_FIELDS = (
    "posting_id",
    "source",
    "role",
    "canonical",
    "alias",
    "category",
    "start",
    "end",
)
_PREVALENCE_FIELDS = (
    "group_type",
    "role",
    "source",
    "skill",
    "posting_count",
    "group_postings",
    "share",
)
_PAIR_FIELDS = (
    "group_type",
    "role",
    "source",
    "skill_a",
    "skill_b",
    "posting_count",
    "group_postings",
    "jaccard",
    "lift",
)
_LOCATION_FIELDS = (
    "role",
    "region",
    "skill",
    "posting_count",
    "region_postings",
    "share",
    "eligible_for_comparison",
)
_PROFILE_FIELDS = (
    "group_type",
    "role",
    "source",
    "region",
    "posting_count",
    "eligible_for_comparison",
)

PRIMARY_ROLES = frozenset({"IT", "BA"})
DEFAULT_MIN_LOCATION_POSTINGS = 30

_HANOI_KEYS = frozenset({"ha noi", "hanoi", "tp ha noi", "thanh pho ha noi"})
_HCMC_KEYS = frozenset({
    "ho chi minh",
    "ho chi minh city",
    "tp ho chi minh",
    "thanh pho ho chi minh",
    "hcm",
    "tp hcm",
    "tphcm",
    "saigon",
    "sai gon",
    "thu duc",
})
_DANANG_KEYS = frozenset({"da nang", "danang", "tp da nang", "thanh pho da nang"})
_REMOTE_KEYS = frozenset({"remote", "work from home", "wfh", "lam viec tu xa"})
_UNKNOWN_KEYS = frozenset({"", "unknown", "not available", "n/a", "unspecified"})


def _plain_ascii(value: str) -> str:
    folded = unicodedata.normalize("NFD", value.replace("đ", "d").replace("Đ", "D"))
    stripped = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.lower().replace(".", " ").replace(",", " ").split())


def normalize_region(raw_location: str) -> str:
    """Map raw city/location text to one of the six predeclared RQ3 regions.

    Never infers a region when the posting omits location (returns 'Unknown').
    Multiple distinct cities in one posting map to 'Other/Multiple'.
    """
    cleaned = raw_location.strip()
    if not cleaned:
        return "Unknown"
    parts = [part.strip() for part in cleaned.split(";") if part.strip()]
    buckets: list[str] = []
    for part in parts:
        key = _plain_ascii(part)
        if key in _UNKNOWN_KEYS:
            continue
        if key in _REMOTE_KEYS or "remote" in key:
            bucket = "Remote"
        elif key in _HANOI_KEYS or key.endswith("ha noi") or key == "hanoi":
            bucket = "Hanoi"
        elif key in _HCMC_KEYS or "ho chi minh" in key or key.endswith("thu duc"):
            bucket = "Ho Chi Minh City"
        elif key in _DANANG_KEYS or key.endswith("da nang"):
            bucket = "Da Nang"
        else:
            bucket = "Other/Multiple"
        if bucket not in buckets:
            buckets.append(bucket)

    if not buckets:
        return "Unknown"
    if len(buckets) > 1:
        return "Other/Multiple"
    return buckets[0]


def _read_roles(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or not {"posting_id", "role"}.issubset(rows.fieldnames):
            raise ValueError("Role-label CSV needs columns: posting_id, role.")
        labels: dict[str, str] = {}
        for row in rows:
            posting_id = (row.get("posting_id") or "").strip()
            role = (row.get("role") or "").strip()
            if not posting_id or not role:
                continue
            if posting_id in labels and labels[posting_id] != role:
                raise ValueError(f"Conflicting role labels for posting {posting_id!r}.")
            labels[posting_id] = role
        return labels


def _read_postings(path: Path, roles: dict[str, str]) -> list[dict[str, object]]:
    postings: list[dict[str, object]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or "posting_id" not in rows.fieldnames:
            raise ValueError("Postings CSV needs a posting_id column.")
        if "description" not in rows.fieldnames and "job_text" not in rows.fieldnames:
            raise ValueError("Postings CSV needs a description or job_text column.")
        for row in rows:
            posting_id = (row.get("posting_id") or "").strip()
            if not posting_id:
                continue
            if posting_id in seen:
                raise ValueError(
                    f"Duplicate posting_id {posting_id!r}; deduplicate before analysis."
                )
            seen.add(posting_id)
            text = (row.get("description") or "").strip() or (row.get("job_text") or "").strip()
            raw_loc = (row.get("city") or "").strip() or (row.get("location") or "").strip()
            postings.append({
                "posting_id": posting_id,
                "source": (row.get("source") or "unknown").strip() or "unknown",
                "role": roles.get(posting_id, "unlabeled"),
                "region": normalize_region(raw_loc),
                "text": text,
            })
    return postings


def _read_mentions(path: Path) -> dict[str, list[SkillMention]]:
    by_posting: dict[str, list[SkillMention]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"posting_id", "canonical"}
        if not rows.fieldnames or not required.issubset(rows.fieldnames):
            raise ValueError("Mentions CSV needs at least posting_id and canonical columns.")
        for row in rows:
            pid = (row.get("posting_id") or "").strip()
            canonical = (row.get("canonical") or "").strip()
            if not pid or not canonical:
                continue
            alias = (row.get("alias") or canonical).strip()
            category = (row.get("category") or "").strip()
            start = int(row.get("start") or 0)
            end = int(row.get("end") or 0)
            by_posting[pid].append(SkillMention(canonical, alias, category, start, end))
    return by_posting


def _group_keys(posting: dict[str, object]) -> tuple[tuple[str, str, str], ...]:
    role = str(posting["role"])
    source = str(posting["source"])
    groups = [("all", "all", "all"), ("source", "all", source)]
    if role != "unlabeled":
        groups.extend((("role", role, "all"), ("role_source", role, source)))
    return tuple(groups)


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze(
    postings_csv: Path,
    dictionary_csv: Path | None,
    output_dir: Path,
    roles_csv: Path | None = None,
    *,
    mentions_csv: Path | None = None,
    min_location_postings: int = DEFAULT_MIN_LOCATION_POSTINGS,
) -> tuple[int, int]:
    """Write mention, prevalence, pair, location, and profile CSVs."""
    if dictionary_csv is None and mentions_csv is None:
        raise ValueError("Provide either dictionary_csv (for M1) or mentions_csv (for M2).")

    matcher = (
        SkillMatcher(read_dictionary(dictionary_csv))
        if mentions_csv is None and dictionary_csv is not None
        else None
    )
    preloaded_mentions = _read_mentions(mentions_csv) if mentions_csv is not None else None
    postings = _read_postings(postings_csv, _read_roles(roles_csv))

    mentions: list[dict[str, object]] = []
    group_sizes: Counter[tuple[str, str, str]] = Counter()
    skill_counts: Counter[tuple[tuple[str, str, str], str]] = Counter()
    pair_counts: Counter[tuple[tuple[str, str, str], str, str]] = Counter()
    loc_sizes: Counter[tuple[str, str]] = Counter()
    loc_skill_counts: Counter[tuple[str, str, str]] = Counter()

    for posting in postings:
        pid = str(posting["posting_id"])
        role = str(posting["role"])
        region = str(posting["region"])
        groups = _group_keys(posting)
        group_sizes.update(groups)

        loc_groups = [("all", region)]
        if role in PRIMARY_ROLES:
            loc_groups.append((role, region))
        loc_sizes.update(loc_groups)

        if preloaded_mentions is not None:
            found = preloaded_mentions.get(pid, [])
        else:
            assert matcher is not None
            found = matcher.find(str(posting["text"]))

        skills = sorted({hit.canonical for hit in found})
        for hit in found:
            mentions.append({
                "posting_id": pid,
                "source": posting["source"],
                "role": role,
                "canonical": hit.canonical,
                "alias": hit.alias,
                "category": hit.category,
                "start": hit.start,
                "end": hit.end,
            })
        for group in groups:
            skill_counts.update((group, skill) for skill in skills)
            pair_counts.update((group, left, right) for left, right in combinations(skills, 2))
        for loc_role, loc_region in loc_groups:
            loc_skill_counts.update((loc_role, loc_region, skill) for skill in skills)

    prevalence = [
        {
            "group_type": group[0],
            "role": group[1],
            "source": group[2],
            "skill": skill,
            "posting_count": count,
            "group_postings": group_sizes[group],
            "share": f"{count / group_sizes[group]:.6f}" if group_sizes[group] else "0",
        }
        for (group, skill), count in sorted(
            skill_counts.items(), key=lambda item: (item[0][0], -item[1], item[0][1], item[1])
        )
    ]

    cooccurrence: list[dict[str, object]] = []
    for (group, left, right), count in sorted(
        pair_counts.items(), key=lambda item: (item[0][0], -item[1], item[0][1:])
    ):
        n_group = group_sizes[group]
        n_left = skill_counts[(group, left)]
        n_right = skill_counts[(group, right)]
        union = n_left + n_right - count
        jaccard = (count / union) if union > 0 else 0.0
        lift = ((n_group * count) / (n_left * n_right)) if (n_left > 0 and n_right > 0) else 0.0
        cooccurrence.append({
            "group_type": group[0],
            "role": group[1],
            "source": group[2],
            "skill_a": left,
            "skill_b": right,
            "posting_count": count,
            "group_postings": n_group,
            "jaccard": f"{jaccard:.6f}",
            "lift": f"{lift:.6f}",
        })

    location_rows = [
        {
            "role": loc_role,
            "region": loc_region,
            "skill": skill,
            "posting_count": count,
            "region_postings": loc_sizes[(loc_role, loc_region)],
            "share": (
                f"{count / loc_sizes[(loc_role, loc_region)]:.6f}"
                if loc_sizes[(loc_role, loc_region)]
                else "0"
            ),
            "eligible_for_comparison": (
                "yes"
                if loc_sizes[(loc_role, loc_region)] >= min_location_postings
                else "no"
            ),
        }
        for (loc_role, loc_region, skill), count in sorted(
            loc_skill_counts.items(),
            key=lambda item: (item[0][0], item[0][1], -item[1], item[0][2]),
        )
    ]

    profile_rows: list[dict[str, object]] = [
        {
            "group_type": group[0],
            "role": group[1],
            "source": group[2],
            "region": "all",
            "posting_count": count,
            "eligible_for_comparison": (
                "yes"
                if group[0] != "role" or group[1] in PRIMARY_ROLES
                else "excluded_non_primary_role"
            ),
        }
        for group, count in sorted(group_sizes.items())
    ]
    for (loc_role, loc_region), count in sorted(loc_sizes.items()):
        profile_rows.append({
            "group_type": "location",
            "role": loc_role,
            "source": "all",
            "region": loc_region,
            "posting_count": count,
            "eligible_for_comparison": "yes" if count >= min_location_postings else "no",
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "skill_mentions.csv", _MENTION_FIELDS, mentions)
    _write_csv(output_dir / "skill_prevalence.csv", _PREVALENCE_FIELDS, prevalence)
    _write_csv(output_dir / "skill_pairs.csv", _PAIR_FIELDS, cooccurrence)
    _write_csv(output_dir / "skill_location_prevalence.csv", _LOCATION_FIELDS, location_rows)
    _write_csv(output_dir / "corpus_profile.csv", _PROFILE_FIELDS, profile_rows)
    return len(postings), len(mentions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--postings",
        type=Path,
        required=True,
        help="processed postings CSV from extract_meaningfull.py",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        help="UTF-8 CSV with canonical, aliases, and optional category (required for M1)",
    )
    parser.add_argument(
        "--mentions",
        type=Path,
        help="optional pre-extracted skill_mentions.csv from M2 PhoBERT predict",
    )
    parser.add_argument(
        "--roles",
        type=Path,
        help="optional private CSV with posting_id,role labels",
    )
    parser.add_argument(
        "--min-location-postings",
        type=int,
        default=DEFAULT_MIN_LOCATION_POSTINGS,
        help="minimum eligible postings required to compare a broad location (default: 30)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="private output folder for mention and aggregate CSVs",
    )
    args = parser.parse_args()
    if args.dictionary is None and args.mentions is None:
        parser.error("Provide --dictionary (for M1) or --mentions (for M2).")
    postings, mentions = analyze(
        args.postings,
        args.dictionary,
        args.output_dir,
        args.roles,
        mentions_csv=args.mentions,
        min_location_postings=args.min_location_postings,
    )
    print(f"Read {postings:,} postings and wrote {mentions:,} skill matches.")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
