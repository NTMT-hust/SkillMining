"""Postings that left the boards, read from the Wayback Machine (web.archive.org).

A board lists open postings only. The Internet Archive keeps copies of posting pages it
visited, so this module reads its index for a range of years and saves the earliest copy
of every posting that is not in the raw store yet. The requests go to web.archive.org,
never to the board, under the same rules as the crawler: one at a time, MIN_DELAY apart,
and a 403, 429 or server error stops the run.

What the archive holds is whatever it happened to visit, not every posting of a period,
and a copy can be older than the year it was captured in. Use the posting's own date.
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

from .batch import ARCHIVE_WAVE, BatchError, close_batch, new_batch, now_iso, save_batch
from .crawl import (
    DATA_MARKER,
    FETCH_LOG,
    INDEX,
    MIN_DELAY,
    Blocked,
    NetworkTrouble,
    Outcome,
    Refused,
    Response,
    ServerTrouble,
    _agent,
    _ba_title,
    _check_options,
    _Polite,
    _saved_ids,
    http_fetch,
)
from .sources import clean_url, job_id

ARCHIVE = "https://web.archive.org"
INDEX_LIMIT = 150000
ARCHIVE_INDEX_FIELDS = ("job_id", "url", "captured", "wanted")
# The archive drops a connection or goes "temporarily offline" (503) now and then; wait
# and ask again a few times. A 403 or 429 is a refusal and is never asked again.
RETRIES = 3
NETWORK_WAIT = 60.0
SERVER_WAIT = 300.0
# The archive answers 403 for a single copy it does not serve (seen twice on the same copy,
# which answered 302 a week later). One such copy is skipped; this many in a row mean the
# archive refuses the run, which then stops. A 429 always stops it.
REFUSED_LIMIT = 3
_CAPTURE = re.compile(r"/web/(\d{14})(?:[a-z]{2}_)?/(.+)$")


class Shelf:
    """Where the postings of one board sit in the archive, and which ones are wanted."""

    def __init__(self, name: str, prefix: str, describe: str,
                 wanted: Callable[[str], bool]) -> None:
        self.name, self.prefix, self.describe, self.wanted = name, prefix, describe, wanted


SHELVES: dict[str, Shelf] = {
    shelf.name: shelf
    for shelf in (
        Shelf("itviec", "itviec.com/it-jobs/", "every archived posting", lambda url: True),
        # The category of a TopDev posting is not in its address, and most of the board is
        # not IT, so only the Business Analyst titles are taken.
        Shelf("topdev", "topdev.vn/detail-jobs/", "archived postings with a Business Analyst "
              "title", _ba_title),
    )
}


def _slow_fetch(url: str, user_agent: str) -> Response:
    return http_fetch(url, user_agent, timeout=300.0)  # the index of a year takes minutes


def index_url(prefix: str, year: int) -> str:
    return (f"{ARCHIVE}/cdx/search/cdx?url={prefix}&matchType=prefix&from={year}&to={year}"
            f"&filter=statuscode:200&collapse=urlkey&fl=timestamp,original&limit={INDEX_LIMIT}")


def read_index(source: str, text: str, found: dict[str, tuple[str, str]]) -> int:
    """Add the postings of one index answer to `found`, keeping the earliest capture.

    Returns the number of lines read. `found` maps a posting ID to (timestamp, URL).
    """
    lines = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not (parts[0].isdigit() and len(parts[0]) == 14):
            continue
        lines += 1
        posting_id = job_id(source, parts[1])
        if posting_id and (posting_id not in found or parts[0] < found[posting_id][0]):
            found[posting_id] = (parts[0], clean_url(parts[1]))
    return lines


def _iso(timestamp: str) -> str:
    t = timestamp
    return f"{t[:4]}-{t[4:6]}-{t[6:8]}T{t[8:10]}:{t[10:12]}:{t[12:14]}+00:00"


def _get(polite: _Polite, url: str, sleep: Callable[[float], None],
         say: Callable[[str], None]) -> Response:
    for attempt in range(RETRIES + 1):
        try:
            # A copy of a board's block page is not the archive blocking this run.
            return polite.get(url, block_check=False)
        except (NetworkTrouble, ServerTrouble) as error:
            if attempt == RETRIES:
                raise
            wait = SERVER_WAIT if isinstance(error, ServerTrouble) else NETWORK_WAIT
            say(f"the archive is not answering ({str(error).split(' on ')[0]}); "
                f"asking again in {wait:g} s")
            sleep(wait)
    raise AssertionError("unreachable")


def _kept_index(data_dir: Path, source: str, year: int) -> Path | None:
    """The index of a year as an earlier batch saved it, so a rerun need not ask again."""
    kept = sorted((data_dir / "raw" / source / ARCHIVE_WAVE).glob(f"*/*/_frame-index-{year}.txt"))
    kept = [path for path in kept if path.stat().st_size]
    return kept[-1] if kept else None


def archive(
    data_dir: Path,
    *,
    source: str,
    collector: str,
    from_year: int,
    to_year: int,
    limit: int | None = None,
    delay: float = MIN_DELAY,
    contact: str = "",
    fetch: Callable[[str, str], Response] = _slow_fetch,
    sleep: Callable[[float], None] = time.sleep,
    timer: Callable[[], float] = time.monotonic,
    say: Callable[[str], None] = print,
) -> Outcome:
    """Save the archived postings of one board into a new batch of the archive wave.

    Postings already in the raw store, from any wave, are skipped, so an interrupted
    run is continued by running the same command again.
    """
    shelf = SHELVES.get(source)
    if shelf is None:
        raise BatchError(f"No archive reader for '{source}'. Choose from: {', '.join(SHELVES)}.")
    if not 1996 <= from_year <= to_year:
        raise BatchError("--from-year must not be later than --to-year.")
    _check_options(delay, limit)
    polite = _Polite(fetch, sleep, timer, delay, _agent(contact))

    batch, _ = new_batch(
        data_dir, source=source, wave=ARCHIVE_WAVE, stratum="census", collector=collector,
        filters=f"script: Wayback Machine, captures of {from_year}-{to_year}, {shelf.describe}",
        note=f"delay {delay:g}s")
    folder = batch.folder(data_dir)
    outcome = Outcome(batch_id=batch.batch_id, folder=folder)
    already = _saved_ids(data_dir, source)
    started = timer()
    found: dict[str, tuple[str, str]] = {}
    wanted: dict[str, bool] = {}

    try:
        for year in range(from_year, to_year + 1):
            kept = _kept_index(data_dir, source, year)
            if kept:
                body = kept.read_bytes()
            else:
                reply = _get(polite, index_url(shelf.prefix, year), sleep, say)
                if reply.status != 200:
                    raise Blocked(f"HTTP {reply.status} on the archive index of {year}")
                body = reply.body
            lines = read_index(source, body.decode("utf-8", errors="replace"), found)
            if not lines:
                raise Blocked(f"the archive index of {year} came back without addresses")
            (folder / f"_frame-index-{year}.txt").write_bytes(body)
            outcome.listing_pages += 1
            say(f"index of {year}{' (kept from an earlier run)' if kept else ''}: "
                f"{lines} addresses, {len(found)} postings so far")
            if lines >= INDEX_LIMIT:
                outcome.notes.append(f"the index of {year} was cut at {INDEX_LIMIT} addresses")
        wanted = {posting_id: shelf.wanted(url) for posting_id, (_, url) in found.items()}
        batch.frame_size = len(found)
        outcome.listed = len(found)
        outcome.wanted = sum(wanted.values())
        todo = [posting_id for posting_id in found if wanted[posting_id]
                and posting_id not in already]
        outcome.already = outcome.wanted - len(todo)
        # Business Analyst titles first, then the latest captures.
        todo.sort(key=lambda posting_id: found[posting_id][0], reverse=True)
        todo.sort(key=lambda posting_id: not _ba_title(found[posting_id][1]))
        if limit is not None:
            todo = todo[:limit]
        say(f"{len(todo)} postings to fetch, about {len(todo) * delay / 3600:.1f} h")

        refused = 0
        with (folder / FETCH_LOG).open("a", encoding="utf-8") as log:
            for number, posting_id in enumerate(todo, 1):
                timestamp, url = found[posting_id]
                try:
                    reply = _get(polite, f"{ARCHIVE}/web/{timestamp}id_/{url}", sleep, say)
                except Refused as error:
                    refused += 1
                    if error.status != 403 or refused >= REFUSED_LIMIT:
                        raise
                    say(f"the archive does not serve the copy of {url} (HTTP 403); skipped")
                    outcome.gone += 1
                    continue
                refused = 0
                capture = _CAPTURE.search(reply.url)
                if (reply.status != 200 or not capture
                        or job_id(source, capture.group(2)) != posting_id
                        or DATA_MARKER not in reply.body):
                    outcome.gone += 1  # no usable copy: missing, redirected or without job data
                else:
                    name = f"{posting_id}.html"
                    (folder / name).write_bytes(reply.body)
                    log.write(json.dumps(
                        {"file": name, "url": url, "status": reply.status,
                         "fetched_at": now_iso(), "archived_at": _iso(capture.group(1)),
                         "archive_url": reply.url}, ensure_ascii=False) + "\n")
                    log.flush()
                    outcome.saved += 1
                if number % 20 == 0 or number == len(todo):
                    say(f"postings: {number}/{len(todo)} done, {outcome.saved} saved")
    except Blocked as error:
        outcome.stopped = str(error)
    except KeyboardInterrupt:
        outcome.stopped = "interrupted by the user"
    finally:
        with (folder / INDEX).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(ARCHIVE_INDEX_FIELDS)
            writer.writerows((posting_id, url, timestamp, int(wanted.get(posting_id, False)))
                             for posting_id, (timestamp, url) in found.items())
        save_batch(data_dir, batch)
        close_batch(data_dir, batch.batch_id, skipped=outcome.gone,
                    minutes=round((timer() - started) / 60),
                    note=f"stopped: {outcome.stopped}" if outcome.stopped else "")
    return outcome
