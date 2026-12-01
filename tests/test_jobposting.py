import unittest

from skillmining.parse import coverage
from skillmining.parse.jobposting import (
    body_sections,
    extract,
    find_job_posting,
    html_to_text,
    visible_chars,
)

from .helpers import job_posting, plain_page, singlefile_page

URL = "https://topdev.vn/detail-jobs/business-analyst-vi-du-2141050"


class HtmlToTextTest(unittest.TestCase):
    def test_blocks_become_lines_and_list_items_become_bullets(self):
        fragment = (
            "<h3>Requirements</h3><ul><li>SQL  basics&nbsp;only</li>"
            "<li><p>English <b>reading</b></p></li>"
            "</ul><p>Preferred:<br>Certificate</p>"
        )
        self.assertEqual(
            html_to_text(fragment),
            "Requirements\n- SQL basics only\n- English reading\nPreferred:\nCertificate",
        )

    def test_scripts_styles_and_head_are_dropped(self):
        page = plain_page(head="<style>p{color:red}</style>",
                          body="<script>var a = '<p>x</p>';</script><p>Content</p>")
        self.assertEqual(html_to_text(page), "Page\nContent")

    def test_escaped_html_is_unescaped_first(self):
        self.assertEqual(html_to_text("&lt;p&gt;A &amp;amp; B&lt;/p&gt;&lt;p&gt;C&lt;/p&gt;"),
                         "A & B\nC")

    def test_plain_text_keeps_its_lines(self):
        self.assertEqual(html_to_text("Line 1\n\n  Line 2  "), "Line 1\nLine 2")
        self.assertEqual(html_to_text(""), "")


class ExtractTest(unittest.TestCase):
    def test_all_fields_from_json_ld(self):
        posting = extract(singlefile_page(URL, jsonld=job_posting()))
        self.assertTrue(posting.has_jsonld)
        self.assertEqual((posting.title, posting.title_from), ("Business Analyst", "jsonld"))
        self.assertIn("- Analyse business requirements\n- Write BRD and SRS documents",
                      posting.description_text)
        self.assertEqual((posting.date_posted, posting.valid_through), ("2026-11-10", "2026-12-10"))
        self.assertEqual(posting.locations, ["Hà Nội"])
        self.assertEqual(posting.company, "Example Company")
        self.assertEqual((posting.salary_min, posting.salary_max), (20000000.0, 35000000.0))
        self.assertEqual((posting.currency, posting.salary_unit), ("VND", "MONTH"))
        self.assertEqual(posting.skill_tags, ["SQL", "UML", "Jira"])

    def test_graph_wrapper_type_list_and_several_scripts(self):
        graph = {"@context": "https://schema.org", "@graph": [
            {"@type": "BreadcrumbList", "itemListElement": []},
            job_posting(**{"@type": ["JobPosting", "Thing"], "title": "QA Engineer"}),
        ]}
        page = singlefile_page(URL, jsonld={"@type": "WebSite", "name": "x"}).replace(
            "</head>", f'<script type=application/ld+json>{_dump(graph)}</script></head>')
        self.assertEqual(extract(page).title, "QA Engineer")

    def test_raw_line_breaks_inside_strings_are_accepted(self):
        page = (
            '<html><head><script type="application/ld+json">{"@type": "JobPosting", '
            '"title": "Tester", "description": "Line 1\nLine 2"}</script></head></html>'
        )
        posting = extract(page)
        self.assertEqual((posting.title, posting.description_text), ("Tester", "Line 1\nLine 2"))

    def test_location_shapes(self):
        shapes = [
            ([{"address": {"addressLocality": "Quận 1", "addressRegion": "Hồ Chí Minh"}},
              {"address": {"addressRegion": "Đà Nẵng"}}], ["Quận 1, Hồ Chí Minh", "Đà Nẵng"]),
            ({"address": "Hà Nội"}, ["Hà Nội"]),
            ({"name": "Remote"}, ["Remote"]),
            ("Cần Thơ", ["Cần Thơ"]),
            (None, []),
        ]
        for value, expected in shapes:
            with self.subTest(value=value):
                page = singlefile_page(URL, jsonld=job_posting(jobLocation=value))
                self.assertEqual(extract(page).locations, expected)

    def test_salary_shapes(self):
        shapes = [
            ({"currency": "USD", "value": {"value": "1,500", "unitText": "MONTH"}},
             (1500.0, 1500.0)),
            ({"currency": "VND", "value": {"minValue": 0, "maxValue": 0}}, (None, None)),
            ({"currency": "VND", "value": 25000000}, (25000000.0, 25000000.0)),
            ({"currency": "VND", "value": "Negotiable"}, (None, None)),
            ("Negotiable", (None, None)),
        ]
        for value, expected in shapes:
            with self.subTest(value=value):
                posting = extract(singlefile_page(URL, jsonld=job_posting(baseSalary=value)))
                self.assertEqual((posting.salary_min, posting.salary_max), expected)

    def test_skill_shapes(self):
        for value, expected in (
            (["SQL", {"name": "Power BI"}, "SQL"], ["SQL", "Power BI"]),
            ("Java; Spring\nKafka", ["Java", "Spring", "Kafka"]),
            (None, []),
        ):
            with self.subTest(value=value):
                page = singlefile_page(URL, jsonld=job_posting(skills=value))
                self.assertEqual(extract(page).skill_tags, expected)

    def test_page_without_json_ld_keeps_only_the_html_title(self):
        posting = extract(singlefile_page(URL, title="Data Analyst | Example"))
        self.assertFalse(posting.has_jsonld)
        self.assertEqual((posting.title, posting.title_from), ("Data Analyst | Example", "html"))
        self.assertEqual(posting.description_text, "")

    def test_broken_json_ld_is_skipped(self):
        page = '<script type="application/ld+json">{"@type": "JobPosting", </script>'
        self.assertIsNone(find_job_posting(page))
        self.assertIsNone(find_job_posting('<script type="application/ld+json">[1, "a"]</script>'))


def _section(number: int, heading: str, content: str) -> str:
    """One section of a posting as TopDev lays it out in the page body."""
    return (
        f'<span class="flex font-semibold"><div class="inline-flex">{number}</div>{heading}</span>'
        f'<div class="mt-2"><div class="prose-ul text-sm bg-[#F5F5F5]">{content}</div></div>'
    )


class BodySectionsTest(unittest.TestCase):
    BODY = (
        "<div><p>About the company</p></div>"
        + _section(1, "Your role &amp; responsibilities",
                   "<ul><li><span>Gather requirements</span></li>"
                   "<li>Write user stories<br></li></ul>")
        + _section(2, "Your skills &amp; qualifications",
                   "<p><strong>Must have:</strong></p><ul><li><div>SQL</div></li><li>UML</li></ul>")
        + _section(3, "Benefits", "<ul><li>13th month salary</li></ul>")
        + "<footer><p>Other jobs</p></footer>"
    )
    # TopDev's JSON-LD description keeps the headings but leaves two sections empty.
    DESCRIPTION = (
        "<p>About the company</p>Your role &amp; responsibilities<br><br>"
        "Your skills &amp; qualifications<br><br>Benefits for you<br>"
        "<ul><li><ul><li>13th month salary</li></ul></li></ul>"
    )

    def test_sections_are_read_with_their_headings(self):
        self.assertEqual(body_sections(plain_page(body=self.BODY)), [
            ("Your role & responsibilities", "- Gather requirements\n- Write user stories"),
            ("Your skills & qualifications", "Must have:\n- SQL\n- UML"),
            ("Benefits", "- 13th month salary"),
        ])

    def test_page_without_sections(self):
        self.assertEqual(body_sections(plain_page()), [])
        self.assertEqual(body_sections(plain_page(body='<div class="prose-ul"> </div>')), [])

    def test_empty_sections_of_the_description_are_filled_from_the_body(self):
        page = plain_page(body=self.BODY, jsonld=job_posting(description=self.DESCRIPTION))
        self.assertEqual(extract(page).description_text.split("\n"), [
            "About the company",
            "Your role & responsibilities",
            "- Gather requirements",
            "- Write user stories",
            "Your skills & qualifications",
            "Must have:",
            "- SQL",
            "- UML",
            "Benefits for you",
            "- - 13th month salary",
        ])

    def test_section_without_a_matching_heading_is_appended(self):
        page = plain_page(body=_section(1, "Requirements", "<p>Python</p>"),
                          jsonld=job_posting(description="<p>We build software.</p>"))
        self.assertEqual(extract(page).description_text,
                         "We build software.\nRequirements\nPython")

    def test_complete_description_is_left_alone(self):
        page = plain_page(body=_section(1, "Requirements", "<ul><li>Python</li></ul>"),
                          jsonld=job_posting(description="Requirements<ul><li>Python</li></ul>"))
        self.assertEqual(extract(page).description_text, "Requirements\n- Python")


class CoverageTest(unittest.TestCase):
    def test_complete_page_passes_every_check(self):
        checks = coverage.check_page(singlefile_page(URL, jsonld=job_posting()))
        self.assertTrue(all(checks[key] for key, _ in coverage.CHECKS))
        self.assertGreater(checks["description_chars"], 200)
        self.assertGreater(checks["visible_chars"], 1000)

    def test_report_gives_a_verdict_per_source(self):
        good = {"source": "topdev", "file": "a", **coverage.check_page(
            singlefile_page(URL, jsonld=job_posting()))}
        bare = {"source": "vietnamworks", "file": "b", **coverage.check_page(
            singlefile_page(URL, jsonld=job_posting(description="short", baseSalary=None)))}
        lines = coverage.report([good, bare])
        self.assertTrue(lines[1].startswith("topdev"))
        self.assertIn(
            "topdev: title, description, location ≥ 95%: PASS. Salary: enough to describe.", lines
        )
        self.assertIn(
            "vietnamworks: title, description, location ≥ 95%: FAIL, missing: Description. "
            "Salary: below the 40% threshold.",
            lines,
        )

    def test_visible_chars_ignores_head_and_scripts(self):
        page = plain_page(head="<style>" + "x" * 5000 + "</style>", body="<p>Ten chars</p>")
        self.assertEqual(visible_chars(page), len("Page\nTen chars"))


def _dump(value):
    import json

    return json.dumps(value, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
