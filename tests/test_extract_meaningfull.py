"""Tests for src/data_preprocessing/extract_meaningfull.py on small hand-written pages."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "data_preprocessing" / "extract_meaningfull.py"
spec = importlib.util.spec_from_file_location("extract_meaningfull", SCRIPT)
em = importlib.util.module_from_spec(spec)
sys.modules["extract_meaningfull"] = em
spec.loader.exec_module(em)

FILLER = "<p>" + "Responsibilities and requirements of the job. " * 20 + "</p>"


def page(title, posted="2025-03-01", salary=None, location=None, description=None):
    job = {
        "@context": "https://schema.org", "@type": "JobPosting", "title": title,
        "datePosted": posted,
        "hiringOrganization": {"@type": "Organization", "name": "Example Co"},
        "description": description or "<p>Write SQL</p>",
        "jobLocation": location or [{"@type": "Place", "address": {
            "@type": "PostalAddress", "streetAddress": "1 Example Street",
            "addressLocality": "Cau Giay", "addressRegion": "Ha Noi"}}],
    }
    if salary is not None:
        job["baseSalary"] = salary
    return (f'<html><head><title>{title}</title><script type="application/ld+json">'
            f"{json.dumps(job)}</script></head><body><main>{FILLER}</main></body></html>")


def salary(value, currency="USD"):
    return {"@type": "MonetaryAmount", "currency": currency,
            "value": {"@type": "QuantitativeValue", "unitText": "MONTH", **value}}


class HelperTest(unittest.TestCase):
    def test_salary_keeps_figures_only(self):
        self.assertEqual(em.salary_text(salary({"value": "You'll love it"})), "")
        self.assertEqual(em.salary_text(salary({"value": "Negotiable"})), "")
        self.assertEqual(em.salary_text(salary({"value": "1,000 - 2,000 USD"})),
                         "1,000 - 2,000 USD / month")
        self.assertEqual(
            em.salary_text(salary({"minValue": 20000000, "maxValue": 35000000}, "VND")),
            "20,000,000 - 35,000,000 VND / month")
        self.assertEqual(em.salary_text(None), "")

    def test_location_keeps_city_and_district(self):
        parts = em.location_parts([
            {"@type": "Place", "address": {"streetAddress": "lau 12A, 258 Nam Ky Khoi Nghia",
                                           "addressLocality": "Thu Duc",
                                           "addressRegion": "Ho Chi Minh"}},
            {"@type": "Place", "address": {"addressRegion": "Ha Noi"}},
        ])
        self.assertEqual(parts["location"], "Thu Duc, Hồ Chí Minh; Hà Nội")
        self.assertEqual(parts["city"], "Hồ Chí Minh; Hà Nội")
        self.assertEqual(parts["district"], "Thu Duc")
        self.assertEqual(parts["street_address"], "lau 12A, 258 Nam Ky Khoi Nghia")
        self.assertNotIn("Place", parts["location"])

    def test_city_names_get_one_spelling(self):
        cases = {
            "Hồ Chí Minh": "Hồ Chí Minh", "Ho Chi Minh": "Hồ Chí Minh",
            "Thành phố Hồ Chí Minh": "Hồ Chí Minh", "TP HCM": "Hồ Chí Minh",
            "Ha Noi": "Hà Nội", "Hà Nội": "Hà Nội", "Da Nang": "Đà Nẵng",
            "Thành phố khác": "Khác", "Others": "Khác", "Remote": "Remote",
            "Tỉnh Bình Dương": "Bình Dương", "Tỉnh Khánh Hòa": "Khánh Hòa",
            "Not Available": "", "": "",
        }
        for raw, expected in cases.items():
            self.assertEqual(em.normalize_city(raw), expected, raw)

    def test_location_uses_the_normalized_city(self):
        parts = em.location_parts([{"address": {"addressLocality": "Not Available",
                                                "addressRegion": "Ho Chi Minh"}},
                                   {"address": {"addressLocality": "Thành phố Thủ Đức"}}])
        self.assertEqual(parts["city"], "Hồ Chí Minh")
        self.assertEqual(parts["location"], "Hồ Chí Minh; Thành phố Thủ Đức, Hồ Chí Minh")

    def test_description_loses_markup_and_entities(self):
        text = em.html_to_text('<br>Thu nh&#7853;p l&ecirc;n<li style="x">SQL</li>'
                               "&lt;p&gt;Agile&lt;/p&gt;")
        self.assertEqual(text, "Thu nhập lên SQL Agile")


class ExtractTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = self.root / "data" / "raw"
        batch = self.raw / "itviec" / "archive" / "census" / "tester-01"
        batch.mkdir(parents=True)
        pages = {
            "business-analyst-1234": page("Business Analyst",
                                          salary=salary({"value": "You'll love it"})),
            "java-developer-5678": page("Java Developer", posted="2019-06-01"),
            "tester-9999": page("Tester"),
            "_frame-page-001": "<html><title>IT Jobs in Viet Nam Page 1</title></html>",
        }
        for name, body in pages.items():
            (batch / f"{name}.html").write_text(body, encoding="utf-8")
        rows = [("business-analyst-1234", "ok"), ("java-developer-5678", "ok"),
                ("tester-9999", "duplicate")]
        with (self.raw.parent / "manifest.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["source", "file", "status"])
            for name, status in rows:
                writer.writerow(["itviec", f"raw/itviec/archive/census/tester-01/{name}.html",
                                 status])

    def read(self, name):
        with (self.root / "out" / name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_keeps_ok_postings_in_range_only(self):
        kept, failed = em.extract([self.raw], self.root / "out", ["itviec"])
        self.assertEqual((kept, failed), (1, 0))
        [row] = self.read("postings.csv")
        self.assertEqual(row["job_id"], "business-analyst-1234")
        self.assertEqual(row["salary"], "")
        self.assertEqual(row["city"], "Hà Nội")
        self.assertEqual(row["location"], "Cau Giay, Hà Nội")
        self.assertEqual(row["description"], "Write SQL")
        audit = {row["posting_id"]: row["kept"] for row in self.read("extraction_audit.csv")}
        self.assertEqual(audit, {"itviec:business-analyst-1234": "yes",
                                 "itviec:java-developer-5678": "outside_years"})

    def test_without_a_manifest_every_posting_page_is_read(self):
        (self.raw.parent / "manifest.csv").unlink()
        kept, _ = em.extract([self.raw], self.root / "out", ["itviec"], 2019, 2026)
        self.assertEqual(kept, 3)  # the listing page is still left out


if __name__ == "__main__":
    unittest.main()
