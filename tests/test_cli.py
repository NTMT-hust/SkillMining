import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from skillmining.collect.__main__ import main

from .helpers import job_posting, plain_page, singlefile_page


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(part) for part in argv])
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.folder = self.data / "raw" / "topdev" / "pilot" / "ba" / "tuananh-01"

    def _open(self):
        return run("--data-dir", self.data, "batch-new", "--source", "topdev", "--wave", "pilot",
                   "--stratum", "ba", "--who", "tuananh", "--query", "business analyst",
                   "--frame-size", "213")

    def test_one_session_from_open_to_probe(self):
        code, out, _ = self._open()
        self.assertEqual(code, 0)
        self.assertIn("topdev-pilot-ba-tuananh-01", out)
        self.assertIn(str(self.folder), out)

        url = "https://topdev.vn/detail-jobs/business-analyst-vi-du-2141050"
        (self.folder / "a.html").write_text(singlefile_page(url, jsonld=job_posting()),
                                            encoding="utf-8")
        (self.folder / "_frame.png").write_bytes(b"png")

        code, out, _ = run("--data-dir", self.data, "batch-close", "topdev-pilot-ba-tuananh-01",
                           "--skipped", "3", "--minutes", "6")
        self.assertEqual(code, 0)

        code, out, _ = run("--data-dir", self.data, "manifest")
        self.assertEqual(code, 0, out)
        self.assertIn("(1 page(s))", out)
        self.assertNotIn("Warnings", out)
        self.assertTrue((self.data / "manifest.csv").is_file())

        code, out, _ = run("--data-dir", self.data, "probe", "--list")
        self.assertEqual(code, 0)
        self.assertIn("topdev: title, description, location ≥ 95%: PASS", out)
        self.assertIn("raw/topdev/pilot/ba/tuananh-01/a.html", out)

    def test_bad_pages_make_manifest_fail_and_are_listed(self):
        self._open()
        (self.folder / "listing.html").write_text(plain_page(), encoding="utf-8")
        code, out, _ = run("--data-dir", self.data, "manifest")
        self.assertEqual(code, 1)
        self.assertIn("Errors to fix (1)", out)
        self.assertIn("listing.html", out)
        code, out, _ = run("--data-dir", self.data, "probe")
        self.assertEqual(code, 1)

    def test_lost_page_refuses_to_overwrite_the_manifest(self):
        self._open()
        page = self.folder / "a.html"
        page.write_text(singlefile_page("https://topdev.vn/detail-jobs/x-2141050"),
                        encoding="utf-8")
        run("--data-dir", self.data, "manifest")
        page.unlink()
        code, out, _ = run("--data-dir", self.data, "manifest")
        self.assertEqual(code, 1)
        self.assertIn("Manifest NOT written", out)
        code, out, _ = run("--data-dir", self.data, "manifest", "--allow-removal")
        self.assertEqual(code, 0)

    def test_protocol_errors_exit_with_code_2(self):
        code, _, err = run("--data-dir", self.data, "batch-new", "--source", "topdev", "--wave",
                           "pilot", "--stratum", "ba", "--who", "Tuan Anh", "--query", "ba")
        self.assertEqual(code, 2)
        self.assertIn("Error:", err)
        code, _, err = run("--data-dir", self.data, "batch-close", "no-such-batch",
                           "--skipped", "0", "--minutes", "1")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
