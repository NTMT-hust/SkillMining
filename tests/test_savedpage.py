import unittest

from skillmining.collect.savedpage import inspect, parse_js_date

from .helpers import browser_page, plain_page, singlefile_page

URL = "https://topdev.vn/detail-jobs/business-analyst-vi-du-2141050"


class InspectTest(unittest.TestCase):
    def test_singlefile_header_gives_url_and_time(self):
        page = inspect(singlefile_page(URL + "?src=home"))
        self.assertEqual(page.url, URL + "?src=home")
        self.assertEqual(page.url_from, "singlefile")
        self.assertEqual(page.method, "manual-singlefile")
        self.assertEqual(page.saved_at, "2026-11-18T20:15:02+07:00")
        self.assertFalse(page.blocked)

    def test_browser_save_gives_url_but_no_time(self):
        page = inspect(browser_page(URL))
        self.assertEqual((page.url, page.url_from, page.method), (URL, "browser", "manual-browser"))
        self.assertIsNone(page.saved_at)

    def test_canonical_link_is_preferred_over_og_url(self):
        head = (
            '<meta property="og:url" content="https://topdev.vn/og">'
            f"<link href='{URL}' rel='canonical'>"
        )
        page = inspect(plain_page(head=head))
        self.assertEqual((page.url, page.url_from, page.method), (URL, "canonical", "unknown"))

    def test_og_url_is_the_last_resort(self):
        page = inspect(plain_page(head=f'<meta content="{URL}" property="og:url">'))
        self.assertEqual((page.url, page.url_from), (URL, "og"))

    def test_page_without_any_url(self):
        page = inspect(plain_page())
        self.assertIsNone(page.url)
        self.assertEqual(page.url_from, "")

    def test_block_pages_are_recognised_by_title(self):
        self.assertTrue(inspect(singlefile_page(URL, title="Just a moment...")).blocked)
        self.assertTrue(inspect(singlefile_page(URL, title="Attention Required! | X")).blocked)
        self.assertTrue(inspect(singlefile_page(
            URL, title="Truy cập bị tạm chặn / Access temporarily blocked")).blocked)
        self.assertFalse(inspect(singlefile_page(URL, title="Security Engineer")).blocked)

    def test_robot_check_is_recognised_under_any_title(self):
        page = singlefile_page(URL, title="Job board").replace(
            "</body>", "<p>Xác nhận bạn không phải robot</p></body>")
        self.assertTrue(inspect(page).blocked)
        self.assertFalse(inspect(singlefile_page(URL, title="Blockchain Developer")).blocked)

    def test_garbage_input_does_not_raise(self):
        self.assertIsNone(inspect("").url)
        self.assertIsNone(inspect("<!-- Page saved with SingleFile -->").url)


class JsDateTest(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(
            parse_js_date("Sun Nov 15 2026 09:05:00 GMT-0530 (Somewhere)"),
            "2026-11-15T09:05:00-05:30",
        )
        self.assertEqual(
            parse_js_date("Mon Dec 14 2026 23:59:59 GMT+0000 (Giờ phối hợp quốc tế)"),
            "2026-12-14T23:59:59+00:00",
        )

    def test_unreadable_dates_give_none(self):
        self.assertIsNone(parse_js_date("18/11/2026 20:15"))
        self.assertIsNone(parse_js_date("Wed Foo 18 2026 20:15:02 GMT+0700"))
        self.assertIsNone(parse_js_date("Wed Feb 31 2026 20:15:02 GMT+0700"))


if __name__ == "__main__":
    unittest.main()
