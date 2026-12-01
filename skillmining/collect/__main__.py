"""Command line for the collection kit: python -m skillmining.collect <command>."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..parse import coverage
from . import archive as archiver
from . import crawl as crawler
from . import manifest
from .batch import (
    ARCHIVE_WAVE,
    POSITIONS,
    STRATA,
    WAVES,
    BatchError,
    close_batch,
    new_batch,
)
from .sources import SOURCES

_MAX_LISTED = 30
_LIVE_WAVES = tuple(wave for wave in WAVES if wave != ARCHIVE_WAVE)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m skillmining.collect",
        description="Collection kit: crawl a board, record hand-saved batches, build the manifest, "
        "check field coverage. Only the crawl command sends requests to a job board; "
        "archive asks web.archive.org.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("SKILLMINING_DATA", "data")),
        help="data directory (default: data, or the SKILLMINING_DATA environment variable)",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    new = commands.add_parser("batch-new", help="open a batch before saving pages")
    new.add_argument("--source", required=True, choices=sorted(SOURCES), help="job board")
    new.add_argument("--wave", required=True, choices=_LIVE_WAVES, help="collection wave")
    new.add_argument("--stratum", required=True, choices=STRATA, help="sampling stratum")
    new.add_argument("--who", required=True,
                     help="collector name, lowercase letters and digits only")
    new.add_argument("--query", default="", help="query typed into the search box")
    new.add_argument("--filters", default="", help="category and filters selected")
    new.add_argument("--sort", default="", help="result ordering, for example: newest first")
    new.add_argument("--frame-size", type=int, help="total number of results the site shows")
    new.add_argument("--target", type=int,
                     help="number of postings wanted by systematic sampling (stratum it)")
    new.add_argument("--part", default="", help="your share of the work as i/n, for example 1/4")
    new.add_argument("--page-size", type=int, help="postings per listing page")
    new.add_argument("--seed", type=int, help="own seed; leave empty to use the shared wave seed")
    new.add_argument("--note", default="", help="free-text note")

    close = commands.add_parser("batch-close", help="close a batch after saving")
    close.add_argument("batch_id", help="batch ID, for example topdev-pilot-ba-tuananh-01")
    close.add_argument("--skipped", type=int, required=True,
                       help="results looked at but not saved (title did not match)")
    close.add_argument("--minutes", type=int, required=True, help="minutes the session took")
    close.add_argument("--note", default="", help="free-text note")

    crawl = commands.add_parser(
        "crawl", help="collect one board with the slow single-threaded crawler")
    crawl.add_argument("--source", required=True, choices=sorted(crawler.BOARDS),
                       help="job board")
    crawl.add_argument("--wave", required=True, choices=_LIVE_WAVES, help="collection wave")
    crawl.add_argument("--who", required=True,
                       help="collector name, lowercase letters and digits only")
    crawl.add_argument("--limit", type=int, help="stop after this many postings (for a trial)")
    crawl.add_argument("--max-pages", type=int, help="read at most this many listing pages")
    crawl.add_argument("--delay", type=float, default=crawler.MIN_DELAY,
                       help="seconds between requests (minimum and default: 5)")
    crawl.add_argument("--contact", default="",
                       help="contact shown to the site in the user agent, e.g. a team email")

    old = commands.add_parser(
        "archive", help="save postings that left a board from the Wayback Machine")
    old.add_argument("--source", required=True, choices=sorted(archiver.SHELVES),
                     help="job board")
    old.add_argument("--who", required=True,
                     help="collector name, lowercase letters and digits only")
    old.add_argument("--from-year", type=int, required=True, help="first year of captures")
    old.add_argument("--to-year", type=int, required=True, help="last year of captures")
    old.add_argument("--limit", type=int, help="stop after this many postings (for a trial)")
    old.add_argument("--delay", type=float, default=crawler.MIN_DELAY,
                     help="seconds between requests (minimum and default: 5)")
    old.add_argument("--contact", default="",
                     help="contact shown to the archive in the user agent")

    build = commands.add_parser("manifest", help="build manifest.csv and collection_log.csv")
    build.add_argument("--allow-removal", action="store_true",
                       help="accept that some saved pages were deleted (e.g. a site asked for it)")

    probe = commands.add_parser("probe", help="check that saved pages yield the expected fields")
    probe.add_argument("--wave", choices=WAVES, help="check one wave only")
    probe.add_argument("--list", action="store_true", help="print the result for every file")
    return parser


def _print_problems(title: str, problems: list[manifest.Problem]) -> None:
    if not problems:
        return
    print(f"\n{title} ({len(problems)}):")
    for problem in problems[:_MAX_LISTED]:
        print(f"  - {problem.where}: {problem.message}")
    if len(problems) > _MAX_LISTED:
        print(f"  ... and {len(problems) - _MAX_LISTED} more")


def _batch_new(args: argparse.Namespace) -> int:
    batch, positions = new_batch(
        args.data_dir, source=args.source, wave=args.wave, stratum=args.stratum,
        collector=args.who, query=args.query, filters=args.filters, sort=args.sort,
        frame_size=args.frame_size, target=args.target, seed=args.seed, part=args.part,
        page_size=args.page_size, note=args.note,
    )
    folder = batch.folder(args.data_dir)
    print(f"Opened batch {batch.batch_id}")
    print(f"Save the posting pages of this batch into:\n  {folder}")
    if positions:
        print(f"Systematic sample: every {batch.interval}th posting, starting at posting "
              f"{batch.start}; your share has {len(positions)} postings.")
        print(f"Positions to open:\n  {folder / POSITIONS}")
    print("Take a screenshot of the first results page (showing the total number of results) "
          "and save it in the folder above as _frame.png")
    print(f"When you are done saving, run:\n  python -m skillmining.collect batch-close "
          f"{batch.batch_id} --skipped <results skipped> --minutes <minutes>")
    return 0


def _crawl(args: argparse.Namespace) -> int:
    print(f"Crawling {args.source}, one request every {args.delay:g} s. Ctrl+C stops safely; "
          "run the same command again to continue.")
    outcome = crawler.crawl(args.data_dir, source=args.source, wave=args.wave,
                            collector=args.who, limit=args.limit, max_pages=args.max_pages,
                            delay=args.delay, contact=args.contact)
    print(f"\nBatch {outcome.batch_id}: read {outcome.listing_pages} listing pages, "
          f"found {outcome.listed} postings, {outcome.wanted} wanted.")
    print(f"Saved {outcome.saved} postings into {outcome.folder}; {outcome.already} were "
          f"already saved earlier; {outcome.gone} had been taken down or carried no job data.")
    for note in outcome.notes:
        print(f"NOTE: {note}")
    if outcome.stopped:
        print(f"STOPPED EARLY: {outcome.stopped}")
        print("If the site refused the request (403, 429, block page), do not retry today.")
        return 3
    print("Next: python -m skillmining.collect manifest, then probe")
    return 0


def _archive(args: argparse.Namespace) -> int:
    print(f"Reading web.archive.org for {args.source}, one request every {args.delay:g} s. "
          "Ctrl+C stops safely; run the same command again to continue.")
    outcome = archiver.archive(args.data_dir, source=args.source, collector=args.who,
                               from_year=args.from_year, to_year=args.to_year,
                               limit=args.limit, delay=args.delay, contact=args.contact)
    print(f"\nBatch {outcome.batch_id}: the archive index lists {outcome.listed} postings, "
          f"{outcome.wanted} wanted.")
    print(f"Saved {outcome.saved} postings into {outcome.folder}; {outcome.already} were "
          f"already saved earlier; {outcome.gone} had no usable copy.")
    for note in outcome.notes:
        print(f"NOTE: {note}")
    if outcome.stopped:
        print(f"STOPPED EARLY: {outcome.stopped}")
        print("Run the same command again later; what was saved stays saved.")
        return 3
    print("Next: python -m skillmining.collect manifest, then probe")
    return 0


def _batch_close(args: argparse.Namespace) -> int:
    batch = close_batch(args.data_dir, args.batch_id, skipped=args.skipped,
                        minutes=args.minutes, note=args.note)
    print(f"Closed batch {batch.batch_id}: {batch.skipped} results skipped, "
          f"{batch.minutes} minutes.")
    print("Next: python -m skillmining.collect manifest")
    return 0


def _manifest(args: argparse.Namespace) -> int:
    result = manifest.build(args.data_dir)
    stale = manifest.write(args.data_dir, result, allow_removal=args.allow_removal)
    errors = result.errors + [p for p in stale if p.level == "error"]
    warnings = result.warnings + [p for p in stale if p.level == "warning"]

    print("\n".join(manifest.summary(result)))
    if any(p.level == "error" for p in stale):
        print("\nManifest NOT written: a page recorded earlier is now missing or was edited.")
        print("Restore the file from the team drive, or rerun with --allow-removal if the "
              "removal is intentional.")
    else:
        print(f"\nWrote {args.data_dir / manifest.MANIFEST} ({len(result.rows)} page(s)) and "
              f"{args.data_dir / manifest.LOG} ({len(result.log)} batches).")
    _print_problems("Errors to fix", errors)
    _print_problems("Warnings", warnings)
    return 1 if errors else 0


def _probe(args: argparse.Namespace) -> int:
    result = manifest.build(args.data_dir)
    rows = [row for row in result.rows if args.wave in (None, row["wave"])]
    records = coverage.check_rows(args.data_dir, rows)
    if not records:
        print("No valid pages to check yet. Run the manifest command to see the errors.")
        return 1
    if args.list:
        keys = [key for key, _ in coverage.CHECKS]
        print("  ".join(keys) + "  file")
        for record in records:
            flags = "  ".join(f"{int(bool(record[key])):>{len(key)}}" for key in keys)
            print(f"{flags}  {record['file']}")
        print()
    print("\n".join(coverage.report(records)))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # keep non-ASCII text intact on a Windows console
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    handlers = {"batch-new": _batch_new, "batch-close": _batch_close, "crawl": _crawl,
                "archive": _archive,
                "manifest": _manifest, "probe": _probe}
    try:
        return handlers[args.command](args)
    except BatchError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
