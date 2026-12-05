"""Collection batches: one query session by one collector, kept as a folder with a sidecar.

A batch folder is data/raw/<source>/<wave>/<stratum>/<collector>-<NN>/ and holds the
saved pages plus _batch.json. Batch IDs carry the collector's name, so four people
can copy their folders into one shared drive without overwriting each other.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from .sources import SOURCES

SIDECAR = "_batch.json"
POSITIONS = "_positions.txt"
FRAME_PREFIX = "_frame"
# "archive" holds postings read from the Wayback Machine, not from the board itself.
ARCHIVE_WAVE = "archive"
WAVES = ("pilot", "w1", "w2", ARCHIVE_WAVE)
# Also the priority order when one posting was saved in several strata.
STRATA = ("census", "ba", "boundary", "it", "danang")

_SLUG = re.compile(r"[a-z0-9]+")
_BATCH_ID = re.compile(
    r"(?P<source>[a-z]+)-(?P<wave>[a-z0-9]+)-(?P<stratum>[a-z]+)"
    r"-(?P<collector>[a-z0-9]+)-(?P<seq>\d{2,})"
)
_PART = re.compile(r"(\d+)/(\d+)")


class BatchError(ValueError):
    """A request that breaks the collection protocol. The message is shown to the user."""


@dataclass
class Batch:
    batch_id: str
    source: str
    wave: str
    stratum: str
    collector: str
    seq: int
    query: str = ""
    filters: str = ""
    sort: str = ""
    frame_size: int | None = None
    # Systematic sampling (IT stratum): every `interval`-th posting from `start`.
    target: int | None = None
    seed: int | None = None
    interval: int | None = None
    start: int | None = None
    part: str = ""
    page_size: int | None = None
    opened_at: str = ""
    closed_at: str = ""
    skipped: int | None = None
    minutes: int | None = None
    note: str = ""

    def folder(self, data_dir: Path) -> Path:
        name = f"{self.collector}-{self.seq:02d}"
        return data_dir / "raw" / self.source / self.wave / self.stratum / name


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def default_seed(source: str, wave: str) -> int:
    """One fixed seed per source and wave, so every collector gets the same start."""
    return int(hashlib.sha256(f"{source}-{wave}".encode()).hexdigest()[:8], 16)


def systematic_positions(frame_size: int, target: int, seed: int) -> tuple[int, int, list[int]]:
    """Return (interval, start, positions) for a 1-in-k sample with a random start.

    Uses Random.random(), the one generator method Python guarantees to give the
    same sequence for the same seed on every version.
    """
    interval = max(1, math.ceil(frame_size / target))
    start = int(random.Random(seed).random() * interval) + 1
    return interval, start, list(range(start, frame_size + 1, interval))


def take_part(positions: list[int], part: str) -> list[int]:
    """Return the i-th of n contiguous shares of the positions, for part = "i/n"."""
    match = _PART.fullmatch(part)
    if not match:
        raise BatchError(f"--part must look like i/n, for example 1/4 (got '{part}').")
    index, total = int(match.group(1)), int(match.group(2))
    if not 1 <= index <= total:
        raise BatchError(f"--part {part}: i must be between 1 and n.")
    size = len(positions)
    return positions[(index - 1) * size // total : index * size // total]


def format_positions(batch: Batch, positions: list[int]) -> str:
    lines = [
        f"# Batch {batch.batch_id}",
        f"# Khung {batch.frame_size} tin; lấy mỗi tin thứ {batch.interval}, "
        f"starting at posting {batch.start}; seed {batch.seed}",
        f"# Part {batch.part or '1/1'}: {len(positions)} postings to save",
    ]
    if batch.page_size:
        lines.append("# page | position on the page | position from the top of the list")
        pages: dict[int, list[int]] = {}
        for position in positions:
            pages.setdefault((position - 1) // batch.page_size + 1, []).append(position)
        for page, members in pages.items():
            on_page = ", ".join(str((p - 1) % batch.page_size + 1) for p in members)
            lines.append(f"page {page} | {on_page} | {', '.join(map(str, members))}")
    else:
        lines.append("# position from the top of the list (newest posting is position 1)")
        for offset in range(0, len(positions), 10):
            lines.append(", ".join(map(str, positions[offset : offset + 10])))
    return "\n".join(lines) + "\n"


def save_batch(data_dir: Path, batch: Batch) -> Path:
    path = batch.folder(data_dir) / SIDECAR
    text = json.dumps(asdict(batch), ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def load_batch(sidecar: Path) -> Batch:
    try:
        raw = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        known = {field.name for field in fields(Batch)}
        return Batch(**{key: value for key, value in raw.items() if key in known})
    except (OSError, ValueError, TypeError) as error:
        raise BatchError(f"Cannot read {SIDECAR}: {error}") from error


def _next_seq(parent: Path, collector: str) -> int:
    used = [0]
    if parent.is_dir():
        for child in parent.iterdir():
            match = re.fullmatch(rf"{re.escape(collector)}-(\d+)", child.name)
            if match:
                used.append(int(match.group(1)))
    return max(used) + 1


def new_batch(
    data_dir: Path,
    *,
    source: str,
    wave: str,
    stratum: str,
    collector: str,
    query: str = "",
    filters: str = "",
    sort: str = "",
    frame_size: int | None = None,
    target: int | None = None,
    seed: int | None = None,
    part: str = "",
    page_size: int | None = None,
    note: str = "",
    opened_at: str | None = None,
) -> tuple[Batch, list[int]]:
    """Create the batch folder and sidecar. Returns the batch and its sample positions."""
    if source not in SOURCES:
        raise BatchError(f"Unknown source '{source}'. Choose from: {', '.join(SOURCES)}.")
    if wave not in WAVES:
        raise BatchError(f"Unknown wave '{wave}'. Choose from: {', '.join(WAVES)}.")
    if stratum not in STRATA:
        raise BatchError(f"Unknown stratum '{stratum}'. Choose from: {', '.join(STRATA)}.")
    if not _SLUG.fullmatch(collector):
        raise BatchError("--who may only contain lowercase letters and digits, e.g. tuananh.")
    if not (query.strip() or filters.strip()):
        raise BatchError("--query or --filters is required to say which list the batch is from.")
    if frame_size is not None and frame_size < 0:
        raise BatchError("--frame-size must not be negative.")
    if page_size is not None and page_size < 1:
        raise BatchError("--page-size must be at least 1.")

    interval = start = None
    positions: list[int] = []
    if target is not None:
        if target < 1 or not frame_size:
            raise BatchError("--target must be positive and needs a --frame-size greater than 0.")
        seed = default_seed(source, wave) if seed is None else seed
        interval, start, positions = systematic_positions(frame_size, target, seed)
        if part:
            positions = take_part(positions, part)
    elif part or seed is not None or page_size is not None:
        raise BatchError("--part, --seed and --page-size can only be used together with --target.")

    seq = _next_seq(data_dir / "raw" / source / wave / stratum, collector)
    batch = Batch(
        batch_id=f"{source}-{wave}-{stratum}-{collector}-{seq:02d}",
        source=source,
        wave=wave,
        stratum=stratum,
        collector=collector,
        seq=seq,
        query=query.strip(),
        filters=filters.strip(),
        sort=sort.strip(),
        frame_size=frame_size,
        target=target,
        seed=seed,
        interval=interval,
        start=start,
        part=part,
        page_size=page_size,
        opened_at=opened_at or now_iso(),
        note=note.strip(),
    )
    folder = batch.folder(data_dir)
    folder.mkdir(parents=True)
    save_batch(data_dir, batch)
    if positions:
        (folder / POSITIONS).write_text(format_positions(batch, positions), encoding="utf-8")
    return batch, positions


def find_batch(data_dir: Path, batch_id: str) -> Batch:
    match = _BATCH_ID.fullmatch(batch_id)
    if not match:
        raise BatchError(
            f"Batch ID must look like source-wave-stratum-collector-number: '{batch_id}'."
        )
    folder = (
        data_dir / "raw" / match["source"] / match["wave"] / match["stratum"]
        / f"{match['collector']}-{match['seq']}"
    )
    if not (folder / SIDECAR).is_file():
        raise BatchError(f"Batch '{batch_id}' not found in {folder}.")
    return load_batch(folder / SIDECAR)


def close_batch(
    data_dir: Path,
    batch_id: str,
    *,
    skipped: int,
    minutes: int,
    note: str = "",
    closed_at: str | None = None,
) -> Batch:
    """Record how many results were skipped and how long the session took."""
    if skipped < 0 or minutes < 0:
        raise BatchError("--skipped and --minutes must not be negative.")
    batch = find_batch(data_dir, batch_id)
    batch.skipped = skipped
    batch.minutes = minutes
    batch.closed_at = closed_at or now_iso()
    if note.strip():
        batch.note = f"{batch.note}; {note.strip()}" if batch.note else note.strip()
    save_batch(data_dir, batch)
    return batch


def iter_batches(data_dir: Path) -> Iterator[tuple[Path, Batch | None, str]]:
    """Yield (folder, batch, error) for every sidecar under data/raw, in a stable order."""
    for sidecar in sorted((data_dir / "raw").glob(f"*/*/*/*/{SIDECAR}")):
        folder = sidecar.parent
        try:
            batch = load_batch(sidecar)
        except BatchError as error:
            yield folder, None, str(error)
            continue
        if batch.folder(data_dir) != folder:
            yield folder, None, f"folder does not match batch ID {batch.batch_id} (was it renamed?)"
            continue
        yield folder, batch, ""
