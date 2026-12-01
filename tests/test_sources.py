import unittest

from skillmining.collect.sources import SOURCES, clean_url, job_id, source_of


class JobIdTest(unittest.TestCase):
    def test_posting_urls_give_the_board_id(self):
        cases = [
            ("topdev", "https://topdev.vn/detail-jobs/it-business-analyst-vi-du-2141050"
                       "?src=topdev_home&medium=superhotjobs", "2141050"),
            ("topdev", "https://topdev.vn/detail-jobs/tester-2026td456989-vi-du-2145660",
             "2145660"),
            ("vietnamworks", "https://www.vietnamworks.com/business-analyst-vi-du-2123957-jv",
             "2123957"),
            ("vietnamworks",
             "https://www.vietnamworks.com/accounting-staff-1793331192453026645-2125688-jv",
             "2125688"),
            ("itviec", "https://itviec.com/it-jobs/business-analyst-vi-du-4637"
                       "?lab_feature=preview_jd_page", "business-analyst-vi-du-4637"),
            ("careerviet", "https://careerviet.vn/vi/tim-viec-lam/business-analyst.35C8909D.html",
             "35C8909D"),
            ("careerviet", "https://careerviet.vn/vi/tim-viec-lam/business-analyst.35c8909d.html",
             "35C8909D"),
        ]
        for source, url, expected in cases:
            with self.subTest(url=url):
                self.assertEqual(job_id(source, url), expected)

    def test_listing_and_company_pages_are_not_postings(self):
        cases = [
            ("topdev", "https://topdev.vn/companies/vi-du-94346"),
            ("topdev", "https://topdev.vn/viec-lam-it"),
            ("vietnamworks", "https://www.vietnamworks.com/viec-lam?q=business-analyst"),
            ("itviec", "https://itviec.com/it-jobs/business-analyst"),
            ("careerviet", "https://careerviet.vn/vi/nha-tuyen-dung/vi-du.35A58049.html"),
        ]
        for source, url in cases:
            with self.subTest(url=url):
                self.assertIsNone(job_id(source, url))


class SourceOfTest(unittest.TestCase):
    def test_host_decides_the_source(self):
        self.assertEqual(source_of("https://www.vietnamworks.com/x-2123957-jv"), "vietnamworks")
        self.assertEqual(source_of("https://topdev.vn/detail-jobs/x-2141050"), "topdev")
        self.assertIsNone(source_of("https://example.com/detail-jobs/x-2141050"))
        self.assertIsNone(source_of("https://nottopdev.vn/detail-jobs/x-2141050"))

    def test_clean_url_drops_tracking_parameters(self):
        self.assertEqual(
            clean_url("https://TopDev.vn/detail-jobs/x-2141050?src=home#apply"),
            "https://topdev.vn/detail-jobs/x-2141050",
        )

    def test_unverified_sources_are_marked(self):
        self.assertFalse(SOURCES["topcv"].verified)
        self.assertTrue(all(SOURCES[name].verified for name in SOURCES if name != "topcv"))


if __name__ == "__main__":
    unittest.main()
