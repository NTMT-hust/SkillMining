import json
import tempfile
import unittest
from pathlib import Path

from model.skillmining.collect import manifest
from model.skillmining.collect.archive import ARCHIVE, archive, index_url, read_index
from model.skillmining.collect.batch import BatchError
from model.skillmining.collect.crawl import Response

from .helpers import job_posting, plain_page

JOB = "https://itviec.com/it-jobs/business-analyst-example-1234"
OTHER = "https://itviec.com/it-jobs/java-developer-example-5678"


def posting(title="Business Analyst"):
    return plain_page(title=title, jsonld=job_posting(title=title)).encode()


class FakeArchive:
    def __init__(self, index, pages, failures=None):
        self.index, self.pages, self.failures = index, pages, dict(failures or {})
        self.requests = []

    def fetch(self, url, agent):
        self.requests.append(url)
        if url.endswith("/robots.txt"):
            return Response(404, b"", url)
        if self.failures.get(url):
            self.failures[url] -= 1
            raise OSError("connection reset")
        if "/cdx/" in url:
            year = url.split("from=")[1][:4]
            return Response(200, self.index.get(year, "").encode(), url)
        status, body, final = self.pages.get(url, (404, b"", url))
        return Response(status, body, final)


def capture(timestamp, url):
    return f"{ARCHIVE}/web/{timestamp}id_/{url}"


class ReadIndexTest(unittest.TestCase):
    def test_keeps_the_earliest_capture_of_each_posting_and_skips_other_pages(self):
        found = {}
        lines = read_index("itviec", "\n".join([
            f"20260301000000 {JOB}?click_source=x",
            f"20260105000000 {JOB}",
            "20260105000000 https://itviec.com/it-jobs/java",
            "<html>an error page</html>",
        ]), found)
        self.assertEqual(lines, 3)
        self.assertEqual(found, {"business-analyst-example-1234": ("20260105000000", JOB)})


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_archive(self, site, **options):
        return archive(self.data, source="itviec", collector="tester", from_year=2025,
                       to_year=2026, fetch=site.fetch, sleep=lambda s: None,
                       say=lambda text: None, **options)

    def site(self, **changes):
        first, second = capture("20250610120000", JOB), capture("20260105000000", OTHER)
        settings = {
            "index": {"2025": f"20250610120000 {JOB}\n", "2026": f"20260105000000 {OTHER}\n"},
            "pages": {first: (200, posting(), first),
                      second: (200, posting("Java Developer"), second)},
        }
        settings.update(changes)
        return FakeArchive(**settings)

    def test_saves_archived_postings_with_the_capture_time(self):
        site = self.site()
        outcome = self.run_archive(site)
        self.assertEqual((outcome.listed, outcome.saved, outcome.gone, outcome.stopped),
                         (2, 2, 0, ""))
        self.assertTrue(all(url.startswith(ARCHIVE) for url in site.requests))
        self.assertIn(index_url("itviec.com/it-jobs/", 2025), site.requests)
        # Business Analyst titles are fetched first.
        self.assertTrue(site.requests[-2].endswith(JOB))
        entries = [json.loads(line) for line in
                   (outcome.folder / "_fetch_log.jsonl").read_text().splitlines()]
        self.assertEqual(entries[0]["url"], JOB)
        self.assertEqual(entries[0]["archived_at"], "2025-06-10T12:00:00+00:00")
        rows = {row["source_job_id"]: row for row in manifest.build(self.data).rows}
        row = rows["business-analyst-example-1234"]
        self.assertEqual((row["wave"], row["method"], row["status"], row["saved_at"],
                          row["saved_at_from"]),
                         ("archive", "archive", "ok", "2025-06-10T12:00:00+00:00", "archive"))

    def test_second_run_fetches_nothing_new(self):
        self.run_archive(self.site())
        outcome = self.run_archive(self.site())
        self.assertEqual((outcome.already, outcome.saved), (2, 0))

    def test_copy_of_another_page_or_without_job_data_is_not_saved(self):
        first, second = capture("20250610120000", JOB), capture("20260105000000", OTHER)
        site = self.site(pages={
            first: (200, posting(), capture("20240101000000", "https://itviec.com/it-jobs")),
            second: (200, plain_page(title="Expired").encode(), second)})
        outcome = self.run_archive(site)
        self.assertEqual((outcome.saved, outcome.gone, outcome.stopped), (0, 2, ""))

    def test_archive_that_stays_in_trouble_stops_the_run(self):
        first = capture("20250610120000", JOB)
        site = self.site(pages={first: (503, b"", first)})
        outcome = self.run_archive(site)
        self.assertIn("HTTP 503", outcome.stopped)
        self.assertEqual(site.requests.count(first), 4)

    def test_refusal_is_not_asked_again(self):
        first = capture("20250610120000", JOB)
        site = self.site(pages={first: (429, b"", first)})
        outcome = self.run_archive(site)
        self.assertIn("HTTP 429", outcome.stopped)
        self.assertEqual(site.requests.count(first), 1)

    def test_one_copy_refused_is_skipped(self):
        first = capture("20250610120000", JOB)
        site = self.site(pages={**self.site().pages, first: (403, b"", first)})
        outcome = self.run_archive(site)
        self.assertEqual((outcome.saved, outcome.gone, outcome.stopped), (1, 1, ""))

    def test_copies_refused_in_a_row_stop_the_run(self):
        urls = [f"https://itviec.com/it-jobs/developer-example-{n}000" for n in range(1, 5)]
        index = "".join(f"2025061012000{n} {url}\n" for n, url in enumerate(urls))
        pages = {capture(f"2025061012000{n}", url): (403, b"", url) for n, url in enumerate(urls)}
        outcome = self.run_archive(self.site(index={"2025": index, "2026": index},
                                             pages=pages))
        self.assertIn("HTTP 403", outcome.stopped)
        self.assertEqual(outcome.gone, 2)

    def test_rerun_reads_the_index_an_earlier_batch_kept(self):
        self.run_archive(self.site(), limit=1)
        site = self.site()
        self.assertEqual(self.run_archive(site).saved, 1)
        self.assertFalse(any("/cdx/" in url for url in site.requests))

    def test_empty_index_stops_the_run(self):
        outcome = self.run_archive(self.site(index={"2025": "<html>offline</html>"}))
        self.assertIn("without addresses", outcome.stopped)

    def test_dropped_connection_is_asked_again(self):
        site = self.site(failures={capture("20250610120000", JOB): 2})
        self.assertEqual(self.run_archive(site).saved, 2)

    def test_connection_that_stays_down_stops_the_run(self):
        site = self.site(failures={capture("20250610120000", JOB): 9})
        self.assertIn("network error", self.run_archive(site).stopped)

    def test_limit_and_bad_options(self):
        self.assertEqual(self.run_archive(self.site(), limit=1).saved, 1)
        with self.assertRaises(BatchError):
            archive(self.data, source="itviec", collector="tester", from_year=2026,
                    to_year=2025)
        with self.assertRaises(BatchError):
            archive(self.data, source="vietnamworks", collector="tester", from_year=2025,
                    to_year=2026)


if __name__ == "__main__":
    unittest.main()
