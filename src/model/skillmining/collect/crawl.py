"""Path B: a slow, single-threaded crawler for the boards that serve postings as plain HTML.

Rules built into the code, not left to the caller:
- one request at a time, never less than MIN_DELAY seconds apart;
- a user agent that says what this is;
- robots.txt is read first and obeyed;
- public listing and posting pages only, no login, no cookies;
- a 403, a 429, a server error or a block page stops the run at once, and so do
  NO_DATA_LIMIT posting pages in a row without job data.

Saved bytes are exactly what the server sent. Provenance goes to _fetch_log.jsonl in
the batch folder, which the manifest reads.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from .batch import BatchError, close_batch, new_batch, now_iso, save_batch
from .savedpage import inspect
from .sources import clean_url, job_id

USER_AGENT = "SkillMiningBot/0.1 (university course project; single-threaded, 1 request per 5 s)"
MIN_DELAY = 5.0
# A listing page that comes back without postings is read again before giving up:
# boards sometimes serve an empty list for a moment.
EMPTY_RETRIES = 2
EMPTY_WAIT = 30.0
# A posting page without job data is never saved. This many in a row mean the board serves
# something else in place of its postings (a block page under a title this code does not
# know), so the run stops.
NO_DATA_LIMIT = 3
# What a posting page must contain to count as one.
DATA_MARKER = b"JobPosting"
FETCH_LOG = "_fetch_log.jsonl"
INDEX = "_index.csv"
INDEX_FIELDS = ("job_id", "url", "category", "listing_page", "wanted")
# Titles that mark a Business Analyst posting, as they appear in URL slugs.
BA_SLUGS = (
    "business-analyst", "business-systems-analyst", "system-analyst", "systems-analyst",
    "process-analyst", "phan-tich-nghiep-vu", "phan-tich-kinh-doanh", "phan-tich-he-thong",
)


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    url: str


class Blocked(Exception):
    """The site refused us or is in trouble. The run must stop, not retry."""


class NetworkTrouble(Blocked):
    """The request never got an answer."""


class ServerTrouble(Blocked):
    """The server answered with a 5xx error."""


class Refused(Blocked):
    """The server answered 403 or 429."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Listed:
    url: str
    category: str = ""


@dataclass(frozen=True)
class Listing:
    url: Callable[[int], str]
    # Names the listing when a board has several. It becomes the category of the
    # postings first seen there and part of the frame file names.
    label: str = ""


@dataclass(frozen=True)
class Board:
    name: str
    describe: str
    listings: tuple[Listing, ...]
    # Returns the postings on one listing page, the last page number and the total
    # number of postings, the last two only when the page states them.
    parse_listing: Callable[[str], tuple[list[Listed], int | None, int | None]]
    wanted: Callable[[Listed], bool]


_ITVIEC_JOB = re.compile(r'href="(?:https://itviec\.com)?(/it-jobs/[^"?#/]+-\d{4})[?"#]')
_ITVIEC_PAGE = re.compile(r'href="[^"]*/it-jobs\?[^"]*\bpage=(\d+)')
_TOPDEV_JOB = re.compile(r'"detail_url":"(https://topdev\.vn/detail-jobs/[^"?]+)')
_TOPDEV_CATEGORY = re.compile(r'"job_category_id":(\d+)')
_TOPDEV_META = re.compile(r'"total":(\d+),"per_page":\d+,"current_page":\d+,"last_page":(\d+)')
TOPDEV_IT_CATEGORY = "1"


def parse_itviec_listing(page: str) -> tuple[list[Listed], int | None, int | None]:
    paths = dict.fromkeys(_ITVIEC_JOB.findall(page))
    pages = [int(number) for number in _ITVIEC_PAGE.findall(page)]
    last_page = max(pages) if paths and pages else None
    return [Listed(f"https://itviec.com{path}") for path in paths], last_page, None


def parse_topdev_listing(page: str) -> tuple[list[Listed], int | None, int | None]:
    """Each posting object in the page data ends with its category; pair it with its URL."""
    data = page.replace('\\"', '"')
    urls = [(match.start(), match.group(1)) for match in _TOPDEV_JOB.finditer(data)]
    found: dict[str, Listed] = {}
    for match in _TOPDEV_CATEGORY.finditer(data):
        before = [url for position, url in urls if position < match.start()]
        if before:
            found.setdefault(before[-1], Listed(before[-1], match.group(1)))
    meta = _TOPDEV_META.search(data)
    total, last_page = (int(meta.group(1)), int(meta.group(2))) if meta else (None, None)
    return list(found.values()), last_page, total


def _ba_title(url: str) -> bool:
    """Whether the title in the address of a posting is a Business Analyst title."""
    slug = urlsplit(url).path
    return any(key in slug for key in BA_SLUGS)


def _topdev_wanted(listed: Listed) -> bool:
    return listed.category == TOPDEV_IT_CATEGORY or _ba_title(listed.url)


BOARDS: dict[str, Board] = {
    board.name: board
    for board in (
        Board(
            "itviec",
            "every posting of the IT job list",
            (Listing(lambda page: f"https://itviec.com/it-jobs?page={page}"),),
            parse_itviec_listing,
            lambda listed: True,
        ),
        Board(
            "topdev",
            "postings in the IT category, plus Business Analyst titles in any category",
            (Listing(lambda page: f"https://topdev.vn/jobs/search?page={page}"),),
            parse_topdev_listing,
            _topdev_wanted,
        ),
    )
}


def http_fetch(url: str, user_agent: str, timeout: float = 30.0) -> Response:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "vi,en;q=0.8",
            "Accept-Encoding": "gzip",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            body = reply.read()
            if reply.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            return Response(reply.status, body, reply.geturl())
    except urllib.error.HTTPError as error:
        return Response(error.code, b"", url)


@dataclass
class Outcome:
    batch_id: str = ""
    folder: Path | None = None
    listing_pages: int = 0
    listed: int = 0
    wanted: int = 0
    already: int = 0
    saved: int = 0
    gone: int = 0
    stopped: str = ""  # why the run ended early; empty when it finished
    notes: list[str] = field(default_factory=list)


class _Polite:
    """Spaces requests, obeys robots.txt and turns refusals into Blocked."""

    def __init__(self, fetch, sleep, timer, delay: float, user_agent: str) -> None:
        self._fetch, self._sleep, self._timer = fetch, sleep, timer
        self._delay, self._agent = delay, user_agent
        self._last: float | None = None
        self._robots: dict[str, RobotFileParser] = {}

    def _raw(self, url: str) -> Response:
        if self._last is not None:
            wait = self._delay - (self._timer() - self._last)
            if wait > 0:
                self._sleep(wait)
        try:
            return self._fetch(url, self._agent)
        except OSError as error:
            raise NetworkTrouble(f"network error on {url}: {error}") from error
        finally:
            self._last = self._timer()

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        root = f"{parts.scheme}://{parts.netloc}"
        if root not in self._robots:
            rules = RobotFileParser()
            reply = self._raw(root + "/robots.txt")
            if reply.status == 200:
                rules.parse(reply.body.decode("utf-8", errors="replace").splitlines())
            elif reply.status in (401, 403):
                rules.parse(["User-agent: *", "Disallow: /"])
            else:
                rules.parse([])  # no robots.txt: nothing is disallowed
            self._robots[root] = rules
        return self._robots[root].can_fetch(self._agent, url)

    def get(self, url: str, *, block_check: bool = True) -> Response:
        if not self._allowed(url):
            raise Blocked(f"robots.txt does not allow {url}")
        reply = self._raw(url)
        if reply.status >= 500:
            raise ServerTrouble(f"HTTP {reply.status} on {url}")
        if reply.status in (403, 429):
            raise Refused(f"HTTP {reply.status} on {url}", reply.status)
        # Some boards answer 200 with a page that says the visitor is blocked.
        if (block_check and reply.status == 200
                and inspect(reply.body.decode("utf-8", errors="replace")).blocked):
            raise Blocked(f"block page served for {url}")
        return reply


def _saved_ids(data_dir: Path, source: str) -> set[str]:
    """Posting IDs the crawler already saved for this board, in any wave.

    The crawler names a file after its posting ID. Pages saved by hand have other names,
    so a posting saved both ways is fetched and the manifest marks one copy `duplicate`.
    """
    return {path.stem for path in (data_dir / "raw" / source).glob("*/*/*/*.html")
            if not path.name.startswith("_")}


def _check_options(delay: float, limit: int | None) -> None:
    if delay < MIN_DELAY:
        raise BatchError(f"--delay must be at least {MIN_DELAY:g} seconds.")
    if limit is not None and limit < 1:
        raise BatchError("--limit must be at least 1.")


def _agent(contact: str) -> str:
    return f"{USER_AGENT} contact: {contact.strip()}" if contact.strip() else USER_AGENT


def _fetch_postings(polite: _Polite, source: str, folder: Path, queue: list[tuple[str, str]],
                    outcome: Outcome, say: Callable[[str], None]) -> None:
    """Save the queued posting pages. Raises Blocked when the site refuses."""
    marker = DATA_MARKER
    no_data = 0
    with (folder / FETCH_LOG).open("a", encoding="utf-8") as log:
        for number, (posting_id, url) in enumerate(queue, 1):
            reply = polite.get(url)
            if reply.status != 200 or job_id(source, reply.url) != posting_id:
                outcome.gone += 1  # taken down, or redirected away from the posting
                continue
            if marker not in reply.body:
                outcome.gone += 1
                no_data += 1
                if no_data >= NO_DATA_LIMIT:
                    raise Blocked(f"{no_data} posting pages in a row carried no job data "
                                  f"(the last one: {url}); the site may be blocking the run")
                continue
            no_data = 0
            name = f"{posting_id}.html"
            (folder / name).write_bytes(reply.body)
            log.write(json.dumps({"file": name, "url": url, "status": reply.status,
                                  "fetched_at": now_iso()}, ensure_ascii=False) + "\n")
            log.flush()
            outcome.saved += 1
            if number % 20 == 0 or number == len(queue):
                say(f"postings: {number}/{len(queue)} done, {outcome.saved} saved")


def _finish(data_dir: Path, batch, index: dict[str, dict[str, str]], outcome: Outcome,
            minutes: int) -> None:
    """Write the index and close the batch, however the run ended."""
    with (batch.folder(data_dir) / INDEX).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(index.values())
    save_batch(data_dir, batch)
    note = f"stopped: {outcome.stopped}" if outcome.stopped else ""
    close_batch(data_dir, batch.batch_id, skipped=outcome.gone, minutes=minutes, note=note)


def crawl(
    data_dir: Path,
    *,
    source: str,
    wave: str,
    collector: str,
    limit: int | None = None,
    max_pages: int | None = None,
    delay: float = MIN_DELAY,
    contact: str = "",
    fetch: Callable[[str, str], Response] = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
    timer: Callable[[], float] = time.monotonic,
    say: Callable[[str], None] = print,
) -> Outcome:
    """Collect one board into a new batch.

    Postings the crawler already saved, in this or an earlier wave, are skipped. So an
    interrupted run is continued by running the same command again, and a later wave
    brings in only the postings that are new since the previous one.
    """
    board = BOARDS.get(source)
    if board is None:
        raise BatchError(
            f"No crawler for '{source}'. Crawlers exist for: {', '.join(BOARDS)}. "
            "Other boards are saved by hand (see docs/collection_protocol.md)."
        )
    _check_options(delay, limit)
    polite = _Polite(fetch, sleep, timer, delay, _agent(contact))

    batch, _ = new_batch(data_dir, source=source, wave=wave, stratum="census",
                         collector=collector, filters=f"script: {board.describe}",
                         note=f"delay {delay:g}s")
    folder = batch.folder(data_dir)
    outcome = Outcome(batch_id=batch.batch_id, folder=folder)
    already = _saved_ids(data_dir, source)
    started = timer()
    index: dict[str, dict[str, str]] = {}
    queue: list[tuple[str, str]] = []

    try:
        single = len(board.listings) == 1
        finished = True
        for listing in board.listings:
            name = f"{listing.label} listing" if listing.label else "listing"
            prefix = f"{listing.label}-" if listing.label else ""
            page, last_page, total = 1, None, None
            seen: set[str] = set()
            complete = False
            while True:
                for attempt in range(EMPTY_RETRIES + 1):
                    reply = polite.get(listing.url(page))
                    listed, stated_last, stated_total = board.parse_listing(
                        reply.body.decode("utf-8", errors="replace"))
                    # Without a known last page, an empty page after the first is the end.
                    if listed or (last_page is None and page > 1):
                        break
                    if attempt < EMPTY_RETRIES:
                        say(f"{name} page {page} came back without postings; reading it again "
                            f"in {EMPTY_WAIT:g} s")
                        sleep(EMPTY_WAIT)
                else:
                    # Not a refusal: keep what the listings gave so far and fetch those postings.
                    outcome.stopped = (f"{name} page {page} came back without postings "
                                       f"{EMPTY_RETRIES + 1} times; the listing is incomplete")
                    break
                (folder / f"_frame-{prefix}page-{page:03d}.html").write_bytes(reply.body)
                if listed:  # an empty page states no trustworthy totals
                    last_page = max(last_page or 0, stated_last or 0) or None
                    total = stated_total if stated_total is not None else total
                    if single and total is not None:
                        batch.frame_size = total
                outcome.listing_pages += 1
                fresh = 0
                for item in listed:
                    posting_id = job_id(source, item.url)
                    if not posting_id:
                        continue
                    seen.add(posting_id)
                    if posting_id in index:
                        continue
                    fresh += 1
                    wanted = board.wanted(item)
                    index[posting_id] = {"job_id": posting_id, "url": clean_url(item.url),
                                         "category": item.category or listing.label,
                                         "listing_page": str(page), "wanted": str(int(wanted))}
                    if wanted and posting_id in already:
                        outcome.already += 1
                    elif wanted:
                        queue.append((posting_id, clean_url(item.url)))
                say(f"{name} page {page}{f' of {last_page}' if last_page else ''}: "
                    f"{fresh} new postings, {len(queue)} to fetch so far")
                complete = page >= last_page if last_page is not None else not listed
                if (complete or (max_pages is not None and page >= max_pages)
                        or (limit is not None and len(queue) >= limit)):
                    break
                page += 1
            if complete and total and len(seen) < 0.95 * total:
                outcome.notes.append(
                    f"the {name} showed {len(seen)} of {total} postings; run the "
                    "command again later to pick up the rest")
            if not complete:  # stopped, or --limit or --max-pages was reached
                finished = False
                break
        # Several listings overlap, so only the count of distinct postings describes the frame.
        if finished and (not single or batch.frame_size is None):
            batch.frame_size = len(index)

        outcome.listed = len(index)
        outcome.wanted = sum(row["wanted"] == "1" for row in index.values())
        if limit is not None:
            queue = queue[:limit]
        _fetch_postings(polite, source, folder, queue, outcome, say)
    except Blocked as error:
        outcome.stopped = str(error)
    except KeyboardInterrupt:
        outcome.stopped = "interrupted by the user"
    finally:
        _finish(data_dir, batch, index, outcome, round((timer() - started) / 60))
    return outcome
