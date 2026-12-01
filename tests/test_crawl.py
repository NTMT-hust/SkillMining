import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from skillmining.collect import manifest
from skillmining.collect.batch import BatchError, find_batch
from skillmining.collect.crawl import (
    BOARDS,
    FETCH_LOG,
    INDEX,
    Listing,
    Response,
    crawl,
    parse_itviec_listing,
    parse_topdev_listing,
)

from .helpers import job_posting, plain_page

ITVIEC = "https://itviec.com"
JOBS = [f"{ITVIEC}/it-jobs/dev-{n}-example-000{n}" for n in range(1, 6)]


def itviec_listing(urls, last_page=None):
    links = "".join(f'<a href="{url}?lab_feature=preview_jd_page">job</a>' for url in urls)
    if last_page:
        links += f'<a href="/it-jobs?page={last_page}&amp;query=&amp;source=search_job">last</a>'
    return f'<html><body><a href="{ITVIEC}/it-jobs/business-analyst">BA</a>{links}</body></html>'


def topdev_listing(jobs, page=1, last_page=1):
    """Posting objects as the board embeds them: escaped JSON inside a script string."""
    items = "".join(
        '{"company":{"detail_url":"https://topdev.vn/companies/acme-9"},'
        f'"detail_url":"https://topdev.vn/detail-jobs/{slug}","title":"x","job_category_id":{cat}'
        "},"
        for slug, cat in jobs
    )
    meta = (f'"meta":{{"total":{len(jobs)},"per_page":15,'
            f'"current_page":{page},"last_page":{last_page}}}')
    payload = f'{{"data":[{items}],{meta}}}'.replace('"', '\\"')
    return f'<html><body><script>self.__next_f.push([1,"{payload}"])</script></body></html>'


class FakeSite:
    def __init__(self, pages, robots="User-agent: *\nAllow: /\n"):
        self.pages = dict(pages)
        self.robots = robots
        self.requests, self.agents, self.sleeps = [], [], []

    def fetch(self, url, agent):
        self.requests.append(url)
        self.agents.append(agent)
        if url.endswith("/robots.txt"):
            if self.robots is None:
                return Response(404, b"", url)
            return Response(200, self.robots.encode(), url)
        page = self.pages.get(url, (404, ""))
        if isinstance(page, list):  # a different answer on each request
            page = page.pop(0) if len(page) > 1 else page[0]
        status, body, *final = page
        return Response(status, body.encode("utf-8"), final[0] if final else url)

    def run(self, data, **options):
        options.setdefault("source", "itviec")
        return crawl(data, wave="pilot", collector="tuananh", fetch=self.fetch,
                     sleep=self.sleeps.append, timer=lambda: 0.0, say=lambda text: None,
                     **options)


def itviec_site(**changes):
    pages = {f"{ITVIEC}/it-jobs?page=1": (200, itviec_listing(JOBS[:3])),
             f"{ITVIEC}/it-jobs?page=2": (200, itviec_listing(JOBS[3:])),
             f"{ITVIEC}/it-jobs?page=3": (200, itviec_listing([]))}
    pages.update({url: (200, plain_page(title="Dev", jsonld=job_posting())) for url in JOBS})
    pages.update(changes)
    return FakeSite(pages)


class ListingParserTest(unittest.TestCase):
    def test_itviec_keeps_posting_links_only(self):
        page = itviec_listing(JOBS[:2] + JOBS[:1])
        listed, last_page, total = parse_itviec_listing(page)
        self.assertEqual([item.url for item in listed], JOBS[:2])
        self.assertEqual((last_page, total), (None, None))
        self.assertEqual(parse_itviec_listing(itviec_listing(JOBS[:2], last_page=30))[1], 30)

    def test_topdev_pairs_each_posting_with_its_category(self):
        page = topdev_listing([("java-dev-acme-2000001", 1), ("ke-toan-acme-2000002", 14)],
                              page=2, last_page=336)
        listed, last_page, total = parse_topdev_listing(page)
        self.assertEqual([(item.url.rsplit("/", 1)[1], item.category) for item in listed],
                         [("java-dev-acme-2000001", "1"), ("ke-toan-acme-2000002", "14")])
        self.assertEqual((last_page, total), (336, 2))

    def test_unrecognised_pages_give_nothing(self):
        self.assertEqual(parse_itviec_listing("<html></html>"), ([], None, None))
        self.assertEqual(parse_topdev_listing("<html></html>"), ([], None, None))


class CrawlTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)

    def test_full_run_saves_every_posting_with_provenance(self):
        site = itviec_site()
        outcome = site.run(self.data)
        self.assertEqual((outcome.listed, outcome.wanted, outcome.saved, outcome.gone),
                         (5, 5, 5, 0))
        self.assertEqual(outcome.stopped, "")
        self.assertEqual(outcome.batch_id, "itviec-pilot-census-tuananh-01")

        self.assertEqual(site.requests[0], f"{ITVIEC}/robots.txt")
        self.assertEqual(site.requests.count(f"{ITVIEC}/robots.txt"), 1)
        self.assertEqual(site.requests[1:4], [f"{ITVIEC}/it-jobs?page={n}" for n in (1, 2, 3)])
        self.assertEqual(site.requests[4:], JOBS)
        self.assertEqual(site.sleeps, [5.0] * (len(site.requests) - 1))
        self.assertTrue(all(agent.startswith("SkillMiningBot/") for agent in site.agents))

        folder = outcome.folder
        saved = sorted(path.name for path in folder.glob("dev-*.html"))
        self.assertEqual(saved, [f"dev-{n}-example-000{n}.html" for n in range(1, 6)])
        log = [json.loads(line) for line in (folder / FETCH_LOG).read_text().splitlines()]
        self.assertEqual([entry["url"] for entry in log], JOBS)
        self.assertEqual((folder / INDEX).read_text().count("\n"), 6)

        result = manifest.build(self.data)
        self.assertEqual(result.problems, [])
        self.assertEqual({row["status"] for row in result.rows}, {"ok"})
        row = result.rows[0]
        self.assertEqual((row["method"], row["saved_at_from"], row["stratum"], row["url"]),
                         ("script", "fetch_log", "census", JOBS[0]))
        self.assertEqual(row["source_job_id"], "dev-1-example-0001")
        log_row = result.log[0]
        self.assertEqual((log_row["frame_size"], log_row["n_ok"]), ("5", "5"))
        self.assertTrue(log_row["frame_evidence"].startswith("_frame-page-"))
        self.assertTrue(find_batch(self.data, outcome.batch_id).closed_at)

    def test_second_run_skips_what_is_already_saved(self):
        itviec_site().run(self.data)
        site = itviec_site()
        outcome = site.run(self.data)
        self.assertEqual((outcome.saved, outcome.already), (0, 5))
        self.assertEqual([url for url in site.requests if url in JOBS], [])
        self.assertEqual(outcome.batch_id, "itviec-pilot-census-tuananh-02")

    def test_a_later_wave_fetches_only_new_postings(self):
        itviec_site().run(self.data, limit=3)
        site = itviec_site()
        outcome = crawl(self.data, source="itviec", wave="w1", collector="tuananh",
                        fetch=site.fetch, sleep=site.sleeps.append, timer=lambda: 0.0,
                        say=lambda text: None)
        self.assertEqual((outcome.saved, outcome.already), (2, 3))
        self.assertEqual([url for url in site.requests if url in JOBS], JOBS[3:])
        statuses = [row["status"] for row in manifest.build(self.data).rows]
        self.assertEqual(statuses, ["ok"] * 5)

    def test_limit_stops_discovery_and_fetching_early(self):
        site = itviec_site()
        outcome = site.run(self.data, limit=2)
        self.assertEqual(outcome.saved, 2)
        self.assertEqual(site.requests, [f"{ITVIEC}/robots.txt", f"{ITVIEC}/it-jobs?page=1",
                                         *JOBS[:2]])

    def test_refusal_stops_the_run_and_keeps_what_was_saved(self):
        for status in (403, 429, 503):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                site = itviec_site(**{JOBS[2]: (status, "")})
                outcome = site.run(Path(tmp))
                self.assertIn(f"HTTP {status}", outcome.stopped)
                self.assertEqual(outcome.saved, 2)
                self.assertEqual(site.requests[-1], JOBS[2])
                self.assertIn("stopped", find_batch(Path(tmp), outcome.batch_id).note)

    def test_block_page_stops_the_run(self):
        site = itviec_site(**{JOBS[0]: (200, plain_page(title="Just a moment..."))})
        outcome = site.run(self.data)
        self.assertIn("block page", outcome.stopped)
        self.assertEqual(outcome.saved, 0)

    def test_block_page_in_vietnamese_stops_the_run(self):
        title = "Truy cập bị tạm chặn / Access temporarily blocked"
        site = itviec_site(**{JOBS[1]: (200, plain_page(title=title))})
        outcome = site.run(self.data)
        self.assertIn("block page", outcome.stopped)
        self.assertEqual(outcome.saved, 1)
        self.assertEqual(site.requests[-1], JOBS[1], "nothing is requested after the block")

    def test_block_page_on_a_listing_stops_without_reading_it_again(self):
        site = itviec_site(**{f"{ITVIEC}/it-jobs?page=2":
                              (200, plain_page(title="Access temporarily blocked"))})
        outcome = site.run(self.data)
        self.assertIn("block page", outcome.stopped)
        self.assertEqual(site.requests.count(f"{ITVIEC}/it-jobs?page=2"), 1)
        self.assertEqual(outcome.saved, 0)

    def test_robot_check_under_an_ordinary_title_stops_the_run(self):
        check = plain_page(title="Job board").replace(
            "</body>", "<p>Xác nhận bạn không phải robot</p></body>")
        site = itviec_site(**{JOBS[1]: (200, check)})
        outcome = site.run(self.data)
        self.assertIn("block page", outcome.stopped)
        self.assertEqual(outcome.saved, 1)
        self.assertEqual(site.requests[-1], JOBS[1])

    def test_posting_without_job_data_is_not_saved(self):
        site = itviec_site(**{JOBS[1]: (200, plain_page(title="Something else"))})
        outcome = site.run(self.data)
        self.assertEqual(outcome.stopped, "")
        self.assertEqual((outcome.saved, outcome.gone), (4, 1))
        self.assertFalse((outcome.folder / "dev-2-example-0002.html").exists())

    def test_three_postings_in_a_row_without_job_data_stop_the_run(self):
        unknown = (200, plain_page(title="Please wait"))
        site = itviec_site(**{JOBS[1]: unknown, JOBS[2]: unknown, JOBS[3]: unknown})
        outcome = site.run(self.data)
        self.assertIn("no job data", outcome.stopped)
        self.assertEqual((outcome.saved, outcome.gone), (1, 3))
        self.assertEqual(site.requests[-1], JOBS[3])

    def test_removed_or_redirected_postings_are_counted_not_saved(self):
        site = itviec_site(**{
            JOBS[0]: (404, ""),
            JOBS[1]: (200, plain_page(title="List"), f"{ITVIEC}/it-jobs"),
        })
        outcome = site.run(self.data)
        self.assertEqual((outcome.saved, outcome.gone, outcome.stopped), (3, 2, ""))
        self.assertEqual(find_batch(self.data, outcome.batch_id).skipped, 2)

    def test_known_last_page_ends_the_listing_without_an_extra_request(self):
        site = itviec_site(**{
            f"{ITVIEC}/it-jobs?page=1": (200, itviec_listing(JOBS[:3], last_page=2)),
            f"{ITVIEC}/it-jobs?page=2": (200, itviec_listing(JOBS[3:], last_page=2)),
        })
        outcome = site.run(self.data)
        self.assertEqual((outcome.saved, outcome.listing_pages, outcome.stopped), (5, 2, ""))
        self.assertNotIn(f"{ITVIEC}/it-jobs?page=3", site.requests)

    def test_page_of_repeats_does_not_end_a_listing_with_a_known_last_page(self):
        site = itviec_site(**{
            f"{ITVIEC}/it-jobs?page=1": (200, itviec_listing(JOBS[:3], last_page=3)),
            f"{ITVIEC}/it-jobs?page=2": (200, itviec_listing(JOBS[:3], last_page=3)),
            f"{ITVIEC}/it-jobs?page=3": (200, itviec_listing(JOBS[3:], last_page=3)),
        })
        self.assertEqual(site.run(self.data).saved, 5)

    def test_empty_listing_page_is_read_again(self):
        empty = (200, itviec_listing([]))
        site = itviec_site(**{
            f"{ITVIEC}/it-jobs?page=1": [empty, (200, itviec_listing(JOBS[:3], last_page=2))],
            f"{ITVIEC}/it-jobs?page=2": [empty, empty, (200, itviec_listing(JOBS[3:]))],
        })
        outcome = site.run(self.data)
        self.assertEqual((outcome.saved, outcome.stopped), (5, ""))
        self.assertEqual(site.sleeps.count(30.0), 3)

    def test_listing_that_stays_empty_stops_the_run_loudly(self):
        base = "https://topdev.vn"
        hiccup = topdev_listing([], last_page=0)  # the board says "0 positions"
        site = FakeSite({f"{base}/jobs/search?page=1": (200, hiccup)})
        outcome = site.run(self.data, source="topdev")
        self.assertIn("listing page 1 came back without postings", outcome.stopped)
        self.assertEqual(site.requests.count(f"{base}/jobs/search?page=1"), 3)
        self.assertIsNone(find_batch(self.data, outcome.batch_id).frame_size)

        good = topdev_listing([("java-dev-acme-2000001", 1)], page=1, last_page=2)
        site = FakeSite({f"{base}/jobs/search?page=1": (200, good),
                         f"{base}/jobs/search?page=2": (200, hiccup)})
        outcome = site.run(self.data, source="topdev")
        self.assertIn("listing page 2 came back without postings", outcome.stopped)
        self.assertEqual(outcome.saved, 0)  # no page for the posting on this fake site
        self.assertEqual(outcome.listed, 1, "postings found before the gap are kept")

    def test_short_listing_is_reported(self):
        base = "https://topdev.vn"
        page = topdev_listing([("java-dev-acme-2000001", 1)]).replace(
            '\\"total\\":1', '\\"total\\":40')
        pages = {f"{base}/jobs/search?page=1": (200, page),
                 f"{base}/detail-jobs/java-dev-acme-2000001": (200, plain_page())}
        outcome = FakeSite(pages).run(self.data, source="topdev")
        self.assertEqual(len(outcome.notes), 1)
        self.assertIn("1 of 40", outcome.notes[0])

    def test_robots_txt_is_obeyed(self):
        site = itviec_site()
        site.robots = "User-agent: *\nDisallow: /it-jobs\n"
        outcome = site.run(self.data)
        self.assertIn("robots.txt", outcome.stopped)
        self.assertEqual(site.requests, [f"{ITVIEC}/robots.txt"])

        site = itviec_site()
        site.robots = None  # no robots.txt at all: allowed
        self.assertEqual(site.run(self.data).stopped, "")

    def test_topdev_fetches_it_category_and_ba_titles_only(self):
        base = "https://topdev.vn"
        jobs = [("java-dev-acme-2000001", 1), ("ke-toan-acme-2000002", 14),
                ("business-analyst-banking-acme-2000003", 14)]
        pages = {f"{base}/jobs/search?page=1": (200, topdev_listing(jobs))}
        pages.update({f"{base}/detail-jobs/{slug}": (200, plain_page(jsonld=job_posting()))
                      for slug, _ in jobs})
        site = FakeSite(pages)
        outcome = site.run(self.data, source="topdev")
        self.assertEqual((outcome.listed, outcome.wanted, outcome.saved), (3, 2, 2))
        self.assertEqual(sorted(path.name for path in outcome.folder.glob("2*.html")),
                         ["2000001.html", "2000003.html"])
        self.assertEqual(find_batch(self.data, outcome.batch_id).frame_size, 3)

    def several_listings_site(self, **changes):
        """ITviec's parser on a board that has three overlapping listings."""
        everything, analysts, testers = (f"{ITVIEC}/it-jobs", f"{ITVIEC}/it-jobs/business-analyst",
                                         f"{ITVIEC}/it-jobs/tester")
        board = replace(BOARDS["itviec"], listings=(
            Listing(lambda page: f"{everything}?page={page}", "all"),
            Listing(lambda page: f"{analysts}?page={page}", "ba"),
            Listing(lambda page: f"{testers}?page={page}", "tester"),
        ))
        patcher = mock.patch.dict(BOARDS, {"itviec": board})
        patcher.start()
        self.addCleanup(patcher.stop)
        pages = {
            f"{everything}?page=1": (200, itviec_listing(JOBS[:2], last_page=2)),
            f"{everything}?page=2": (200, itviec_listing(JOBS[2:3], last_page=2)),
            f"{analysts}?page=1": (200, itviec_listing([JOBS[1], JOBS[3]], last_page=1)),
            f"{testers}?page=1": (200, itviec_listing([JOBS[4], JOBS[0]], last_page=1)),
        }
        pages.update({url: (200, plain_page(title="Dev", jsonld=job_posting())) for url in JOBS})
        pages.update(changes)
        return FakeSite(pages)

    def test_board_with_several_listings_reads_each_and_saves_a_posting_once(self):
        site = self.several_listings_site()
        outcome = site.run(self.data)
        self.assertEqual((outcome.listing_pages, outcome.listed, outcome.saved), (4, 5, 5))
        self.assertEqual((outcome.stopped, outcome.notes), ("", []))
        self.assertEqual(len(site.requests), 1 + 4 + 5)  # robots.txt, listings, postings
        self.assertEqual(sorted(path.name for path in outcome.folder.glob("_frame*")), [
            "_frame-all-page-001.html", "_frame-all-page-002.html",
            "_frame-ba-page-001.html", "_frame-tester-page-001.html"])
        index = (outcome.folder / INDEX).read_text(encoding="utf-8").splitlines()
        self.assertIn(f"dev-2-example-0002,{JOBS[1]},all,1,1", index)
        self.assertIn(f"dev-4-example-0004,{JOBS[3]},ba,1,1", index)
        self.assertIn(f"dev-5-example-0005,{JOBS[4]},tester,1,1", index)
        # The listings overlap, so the frame is the number of distinct postings.
        self.assertEqual(find_batch(self.data, outcome.batch_id).frame_size, 5)
        result = manifest.build(self.data)
        self.assertEqual([row["status"] for row in result.rows], ["ok"] * 5)

    def test_empty_listing_among_several_stops_but_keeps_the_earlier_ones(self):
        site = self.several_listings_site(
            **{f"{ITVIEC}/it-jobs/business-analyst?page=1": (200, itviec_listing([]))})
        outcome = site.run(self.data)
        self.assertIn("ba listing page 1 came back without postings", outcome.stopped)
        self.assertEqual(outcome.saved, 3)
        self.assertNotIn(f"{ITVIEC}/it-jobs/tester?page=1", site.requests)
        self.assertIsNone(find_batch(self.data, outcome.batch_id).frame_size)

    def test_short_listing_is_reported_by_name(self):
        base = "https://topdev.vn"
        board = replace(BOARDS["topdev"], listings=(
            Listing(lambda page: f"{base}/jobs/search?page={page}", "all"),
            Listing(lambda page: f"{base}/jobs/search?keyword=analyst&page={page}", "ba-search"),
        ))
        short = topdev_listing([("analyst-acme-2000002", 1)]).replace(
            '\\"total\\":1', '\\"total\\":40')
        pages = {
            f"{base}/jobs/search?page=1": (200, topdev_listing([("java-dev-acme-2000001", 1)])),
            f"{base}/jobs/search?keyword=analyst&page=1": (200, short),
        }
        pages.update({f"{base}/detail-jobs/{slug}": (200, plain_page(jsonld=job_posting()))
                      for slug in ("java-dev-acme-2000001", "analyst-acme-2000002")})
        with mock.patch.dict(BOARDS, {"topdev": board}):
            outcome = FakeSite(pages).run(self.data, source="topdev")
        self.assertEqual(len(outcome.notes), 1)
        self.assertIn("the ba-search listing showed 1 of 40 postings", outcome.notes[0])
        self.assertEqual(outcome.saved, 2)

    def test_contact_is_added_to_the_user_agent(self):
        site = itviec_site()
        site.run(self.data, limit=1, contact="team@example.edu")
        self.assertTrue(all(agent.endswith("contact: team@example.edu") for agent in site.agents))

    def test_requests_outside_the_rules_are_rejected_before_any_request(self):
        for options in ({"source": "vietnamworks"}, {"delay": 1.0}, {"limit": 0}):
            with self.subTest(options=options):
                site = itviec_site()
                with self.assertRaises(BatchError):
                    site.run(self.data, **options)
                self.assertEqual(site.requests, [])
        self.assertFalse((self.data / "raw").exists())


if __name__ == "__main__":
    unittest.main()
