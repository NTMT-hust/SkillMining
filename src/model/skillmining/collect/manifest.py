"""Build the raw manifest and the collection log from the saved-page store.

The folder tree under data/raw (HTML files plus one _batch.json per batch) is the
source of truth. manifest.csv and collection_log.csv are rebuilt from it on every
run, so the same tree always gives the same two files.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from .batch import FRAME_PREFIX, STRATA, Batch, iter_batches
from .crawl import FETCH_LOG
from .savedpage import inspect
from .sources import clean_url, job_id, source_of

MANIFEST = "manifest.csv"
LOG = "collection_log.csv"
MIN_BYTES = 5_000

MANIFEST_FIELDS = (
    "source", "source_job_id", "wave", "stratum", "batch_id", "file", "sha256", "bytes",
    "url", "saved_at", "saved_at_from", "collector", "method", "query", "frame_size",
    "status", "detail",
)
LOG_FIELDS = (
    "batch_id", "source", "wave", "stratum", "collector", "query", "filters", "sort",
    "frame_size", "target", "interval", "start", "part", "seed", "opened_at", "closed_at",
    "minutes", "skipped", "n_files", "n_ok", "n_duplicate", "n_error", "frame_evidence",
)
_PRIORITY = {name: index for index, name in enumerate(STRATA)}
_REASONS = {
    "too_small": "file is smaller than 5 KB, probably a broken save",
    "blocked_page": "block page or CAPTCHA: stop collecting from this site, tell the coordinator",
    "no_url": "no original URL found in the file; save it again with SingleFile",
    "wrong_source": "URL does not belong to the batch's source",
    "not_a_job_page": "URL is not a posting detail page (listing page or company page?)",
}


@dataclass(frozen=True)
class Problem:
    level: str  # error | warning
    where: str
    message: str


@dataclass
class Result:
    rows: list[dict[str, str]]
    log: list[dict[str, str]]
    problems: list[Problem]

    @property
    def errors(self) -> list[Problem]:
        return [problem for problem in self.problems if problem.level == "error"]

    @property
    def warnings(self) -> list[Problem]:
        return [problem for problem in self.problems if problem.level == "warning"]


def _text(value: object) -> str:
    return "" if value is None else str(value)


def _relative(data_dir: Path, path: Path) -> str:
    return path.relative_to(data_dir).as_posix()


def _is_page(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in (".html", ".htm")
        and not path.name.startswith("_")
    )


def _fetch_log(folder: Path) -> dict[str, dict[str, str]]:
    """Provenance of pages saved by the crawler: file name -> {url, fetched_at}."""
    path = folder / FETCH_LOG
    if not path.is_file():
        return {}
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
            entries[entry["file"]] = entry
        except (ValueError, KeyError, TypeError):
            continue  # a line cut short by an interrupted run
    return entries


def _saved_at_from(saved_at: str | None, fetched: dict[str, str] | None) -> str:
    if not saved_at:
        return "batch"
    if not fetched:
        return "header"
    return "archive" if fetched.get("archived_at") else "fetch_log"


def _row(data_dir: Path, path: Path, batch: Batch,
         fetched: dict[str, str] | None = None) -> dict[str, str]:
    data = path.read_bytes()
    page = inspect(data.decode("utf-8", errors="replace"))
    if fetched:  # the crawler's log is authoritative for the pages it saved
        # For a page read from the Wayback Machine, the time that matters is the capture.
        archived = fetched.get("archived_at")
        page = replace(page, url=fetched.get("url"), method="archive" if archived else "script",
                       saved_at=archived or fetched.get("fetched_at"))
    url = clean_url(page.url) if page.url else ""
    posting_id = ""
    status, detail = "ok", ""
    if len(data) < MIN_BYTES:
        status, detail = "error", "too_small"
    elif page.blocked:
        status, detail = "error", "blocked_page"
    elif not page.url:
        status, detail = "error", "no_url"
    elif source_of(page.url) != batch.source:
        status, detail = "error", "wrong_source"
    else:
        posting_id = job_id(batch.source, page.url) or ""
        if not posting_id:
            status, detail = "error", "not_a_job_page"
    return {
        "source": batch.source,
        "source_job_id": posting_id,
        "wave": batch.wave,
        "stratum": batch.stratum,
        "batch_id": batch.batch_id,
        "file": _relative(data_dir, path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": str(len(data)),
        "url": url,
        # The batch opening time is the fallback: it is stable, file times are not.
        "saved_at": page.saved_at or batch.opened_at,
        "saved_at_from": _saved_at_from(page.saved_at, fetched),
        "collector": batch.collector,
        "method": page.method,
        "query": batch.query,
        "frame_size": _text(batch.frame_size),
        "status": status,
        "detail": detail,
    }


def _mark_duplicates(rows: list[dict[str, str]]) -> None:
    """Keep one row per posting and wave; point the others at the row that was kept."""
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            groups[(row["source"], row["source_job_id"], row["wave"])].append(row)
    for group in groups.values():
        group.sort(key=lambda row: (_PRIORITY[row["stratum"]], row["batch_id"], row["file"]))
        for extra in group[1:]:
            extra["status"], extra["detail"] = "duplicate", group[0]["file"]


def _orphans(data_dir: Path, batch_folders: set[Path]) -> list[Problem]:
    raw = data_dir / "raw"
    found = []
    for path in sorted(raw.rglob("*")):
        if not _is_page(path) or path.parent in batch_folders:
            continue
        # "Save page, complete" puts page resources in <name>_files/; those are not pages.
        if any(part.endswith("_files") for part in path.relative_to(raw).parts[:-1]):
            continue
        found.append(
            Problem("error", _relative(data_dir, path),
                    "file is outside any batch folder; open one with batch-new and move it in")
        )
    return found


def _log_row(folder: Path, batch: Batch, statuses: Counter[str]) -> dict[str, str]:
    evidence = sorted(p.name for p in folder.iterdir() if p.name.startswith(FRAME_PREFIX))
    row = {name: _text(getattr(batch, name, "")) for name in LOG_FIELDS}
    row.update(
        n_files=str(sum(statuses.values())),
        n_ok=str(statuses["ok"]),
        n_duplicate=str(statuses["duplicate"]),
        n_error=str(statuses["error"]),
        frame_evidence=evidence[0] if evidence else "",
    )
    return row


def _batch_warnings(batch: Batch, log_row: dict[str, str]) -> list[Problem]:
    notes = []
    if log_row["n_files"] == "0":
        notes.append("batch has no pages yet")
    if batch.frame_size is None:
        notes.append("frame size not recorded (--frame-size)")
    if not log_row["frame_evidence"]:
        notes.append("no screenshot of the first results page (_frame.png)")
    if not batch.closed_at:
        notes.append("batch not closed (batch-close)")
    return [Problem("warning", batch.batch_id, note) for note in notes]


def build(data_dir: Path) -> Result:
    """Scan data/raw and describe every saved page. Reads files only."""
    rows: list[dict[str, str]] = []
    problems: list[Problem] = []
    batches: list[tuple[Path, Batch]] = []
    batch_folders: set[Path] = set()

    if not (data_dir / "raw").is_dir():
        return Result([], [], [Problem("warning", "raw", "no raw folder yet; open a batch first")])

    for folder, batch, error in iter_batches(data_dir):
        batch_folders.add(folder)
        if batch is None:
            problems.append(Problem("error", _relative(data_dir, folder), error))
            continue
        batches.append((folder, batch))
        fetched = _fetch_log(folder)
        rows.extend(_row(data_dir, path, batch, fetched.get(path.name))
                    for path in sorted(folder.iterdir()) if _is_page(path))

    _mark_duplicates(rows)
    rows.sort(key=lambda r: (r["source"], r["wave"], r["stratum"], r["batch_id"], r["file"]))
    for row in rows:
        if row["status"] == "error":
            problems.append(Problem("error", row["file"], _REASONS[row["detail"]]))
    problems.extend(_orphans(data_dir, batch_folders))

    log = []
    for folder, batch in batches:
        statuses = Counter(row["status"] for row in rows if row["batch_id"] == batch.batch_id)
        log_row = _log_row(folder, batch, statuses)
        log.append(log_row)
        problems.extend(_batch_warnings(batch, log_row))
    return Result(rows, log, problems)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, names: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write(data_dir: Path, result: Result, *, allow_removal: bool = False) -> list[Problem]:
    """Write manifest.csv and collection_log.csv.

    The raw store is append-only: when a page recorded by the previous manifest is
    gone or was edited, nothing is written unless allow_removal is set.
    """
    current = {row["sha256"] for row in result.rows}
    lost: dict[str, str] = {}
    for row in _read_csv(data_dir / MANIFEST):
        if row.get("sha256") and row["sha256"] not in current:
            lost.setdefault(row["sha256"], row.get("file", ""))
    problems = [
        Problem("warning" if allow_removal else "error", name,
                "page was in the previous manifest but is now deleted or its content was edited")
        for name in sorted(lost.values())
    ]
    if lost and not allow_removal:
        return problems
    _write_csv(data_dir / MANIFEST, MANIFEST_FIELDS, result.rows)
    _write_csv(data_dir / LOG, LOG_FIELDS, result.log)
    return problems


def summary(result: Result) -> list[str]:
    """Counts per source, wave and stratum as fixed-width text lines."""
    counts: Counter[tuple[str, str, str, str]] = Counter(
        (row["source"], row["wave"], row["stratum"], row["status"]) for row in result.rows
    )
    lines = [f"{'Source':<14}{'Wave':<9}{'Stratum':<10}{'OK':>8}{'Dup':>8}{'Err':>6}"]
    for source, wave, stratum in sorted({key[:3] for key in counts}):
        ok, duplicate, error = (
            counts[(source, wave, stratum, status)] for status in ("ok", "duplicate", "error")
        )
        lines.append(f"{source:<14}{wave:<9}{stratum:<10}{ok:>8}{duplicate:>8}{error:>6}")
    return lines
