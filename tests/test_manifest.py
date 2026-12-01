import tempfile
import unittest
from pathlib import Path

from skillmining.collect import manifest
from skillmining.collect.batch import close_batch, new_batch

from .helpers import browser_page, plain_page, singlefile_page

TOPDEV = "https://topdev.vn/detail-jobs/{}"
OPENED = "2026-11-18T19:00:00+07:00"


class ManifestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)

    def batch(self, stratum="ba", collector="tuananh", source="topdev", **options):
        options.setdefault("query", "business analyst")
        batch, _ = new_batch(self.data, source=source, wave="pilot", stratum=stratum,
                             collector=collector, opened_at=OPENED, **options)
        return batch

    def save(self, batch, name, content):
        path = batch.folder(self.data) / name
        path.write_text(content, encoding="utf-8")
        return path

    def rows(self):
        return {Path(row["file"]).name: row for row in manifest.build(self.data).rows}


class RowTest(ManifestCase):
    def test_good_page_is_fully_described(self):
        batch = self.batch(frame_size=213)
        self.save(batch, "ba one.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050?src=x")))
        row = self.rows()["ba one.html"]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["source_job_id"], "2141050")
        self.assertEqual(row["url"], "https://topdev.vn/detail-jobs/ba-vi-du-2141050")
        self.assertEqual(row["file"], "raw/topdev/pilot/ba/tuananh-01/ba one.html")
        self.assertEqual(row["saved_at"], "2026-11-18T20:15:02+07:00")
        self.assertEqual(row["saved_at_from"], "header")
        self.assertEqual(row["method"], "manual-singlefile")
        self.assertEqual((row["collector"], row["query"], row["frame_size"]),
                         ("tuananh", "business analyst", "213"))
        self.assertEqual(len(row["sha256"]), 64)
        self.assertEqual(set(row), set(manifest.MANIFEST_FIELDS))

    def test_browser_save_falls_back_to_batch_time(self):
        batch = self.batch()
        self.save(batch, "a.htm", browser_page(TOPDEV.format("ba-vi-du-2141051")))
        row = self.rows()["a.htm"]
        self.assertEqual((row["status"], row["method"]), ("ok", "manual-browser"))
        self.assertEqual((row["saved_at"], row["saved_at_from"]), (OPENED, "batch"))

    def test_each_kind_of_bad_page_gets_its_reason(self):
        batch = self.batch()
        self.save(batch, "tiny.html", singlefile_page(TOPDEV.format("x-2141052"), body=""))
        self.save(batch, "blocked.html",
                  singlefile_page(TOPDEV.format("x-2141053"), title="Just a moment..."))
        self.save(batch, "nourl.html", plain_page())
        self.save(batch, "other.html",
                  singlefile_page("https://www.vietnamworks.com/ba-vi-du-2123957-jv"))
        self.save(batch, "listing.html", singlefile_page("https://topdev.vn/viec-lam-it"))
        self.save(batch, "_frame.html", plain_page())  # evidence, not a posting
        rows = self.rows()
        self.assertEqual(
            {name: row["detail"] for name, row in rows.items()},
            {"tiny.html": "too_small", "blocked.html": "blocked_page", "nourl.html": "no_url",
             "other.html": "wrong_source", "listing.html": "not_a_job_page"},
        )
        self.assertTrue(all(row["status"] == "error" for row in rows.values()))
        self.assertEqual(len(manifest.build(self.data).errors), 5)


class DuplicateTest(ManifestCase):
    def test_same_posting_twice_keeps_the_ba_row(self):
        it_batch = self.batch(stratum="it", collector="an", query="", filters="IT category")
        ba_batch = self.batch(stratum="ba", collector="tuananh")
        self.save(it_batch, "x.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050")))
        self.save(ba_batch, "y.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050?src=q")))
        self.save(ba_batch, "z.html", singlefile_page(TOPDEV.format("ba-khac-2141099")))
        rows = self.rows()
        self.assertEqual(rows["y.html"]["status"], "ok")
        self.assertEqual(rows["z.html"]["status"], "ok")
        self.assertEqual(rows["x.html"]["status"], "duplicate")
        self.assertEqual(rows["x.html"]["detail"], "raw/topdev/pilot/ba/tuananh-01/y.html")
        self.assertEqual(manifest.build(self.data).errors, [])

    def test_same_posting_in_another_wave_is_not_a_duplicate(self):
        pilot = self.batch()
        later, _ = new_batch(self.data, source="topdev", wave="w1", stratum="ba",
                             collector="tuananh", query="business analyst")
        self.save(pilot, "a.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050")))
        (later.folder(self.data) / "a.html").write_text(
            singlefile_page(TOPDEV.format("ba-vi-du-2141050")), encoding="utf-8")
        self.assertEqual([row["status"] for row in manifest.build(self.data).rows], ["ok", "ok"])


class StoreTest(ManifestCase):
    def test_orphan_pages_are_errors_but_resource_folders_are_ignored(self):
        batch = self.batch()
        self.save(batch, "a.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050")))
        stray = self.data / "raw" / "topdev" / "pilot" / "stray.html"
        stray.write_text(plain_page(), encoding="utf-8")
        resources = batch.folder(self.data) / "a_files"
        resources.mkdir()
        (resources / "frame.html").write_text(plain_page(), encoding="utf-8")
        errors = manifest.build(self.data).errors
        self.assertEqual([problem.where for problem in errors], ["raw/topdev/pilot/stray.html"])

    def test_empty_store_is_a_warning_not_a_crash(self):
        result = manifest.build(self.data)
        self.assertEqual((result.rows, result.errors), ([], []))
        self.assertEqual(len(result.warnings), 1)

    def test_log_counts_and_batch_warnings(self):
        batch = self.batch(frame_size=213)
        self.save(batch, "a.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050")))
        self.save(batch, "b.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050")))
        self.save(batch, "c.html", plain_page())
        result = manifest.build(self.data)
        (log,) = result.log
        self.assertEqual((log["n_files"], log["n_ok"], log["n_duplicate"], log["n_error"]),
                         ("3", "1", "1", "1"))
        self.assertEqual(set(log), set(manifest.LOG_FIELDS))
        notes = {problem.message for problem in result.warnings}
        self.assertEqual(len(notes), 2)  # no frame screenshot, batch not closed

        (batch.folder(self.data) / "_frame.png").write_bytes(b"png")
        close_batch(self.data, batch.batch_id, skipped=4, minutes=9)
        result = manifest.build(self.data)
        self.assertEqual(result.warnings, [])
        self.assertEqual((result.log[0]["frame_evidence"], result.log[0]["skipped"],
                          result.log[0]["minutes"]), ("_frame.png", "4", "9"))

    def test_batch_without_frame_size_or_pages_is_flagged(self):
        self.batch()
        notes = [problem.message for problem in manifest.build(self.data).warnings]
        self.assertEqual(len(notes), 4)


class WriteTest(ManifestCase):
    def setUp(self):
        super().setUp()
        self.first = self.batch(frame_size=213)
        self.page = self.save(self.first, "a.html",
                              singlefile_page(TOPDEV.format("ba-vi-du-2141050")))
        self.save(self.first, "b.html", singlefile_page(TOPDEV.format("ba-khac-2141099")))

    def _files(self):
        return ((self.data / manifest.MANIFEST).read_bytes(),
                (self.data / manifest.LOG).read_bytes())

    def test_rebuilding_gives_identical_files(self):
        self.assertEqual(manifest.write(self.data, manifest.build(self.data)), [])
        before = self._files()
        self.assertEqual(manifest.write(self.data, manifest.build(self.data)), [])
        self.assertEqual(self._files(), before)
        self.assertTrue(before[0].startswith(b"source,source_job_id,wave,"))

    def test_new_pages_are_appended(self):
        manifest.write(self.data, manifest.build(self.data))
        self.save(self.first, "c.html", singlefile_page(TOPDEV.format("ba-moi-2141100")))
        self.assertEqual(manifest.write(self.data, manifest.build(self.data)), [])
        self.assertEqual(self._files()[0].count(b"\n"), 4)

    def test_lost_or_edited_page_blocks_the_write(self):
        manifest.write(self.data, manifest.build(self.data))
        before = self._files()
        for change in ("edit", "delete"):
            with self.subTest(change=change):
                if change == "edit":
                    self.page.write_text(singlefile_page(TOPDEV.format("ba-vi-du-2141050"),
                                                         title="Edited"), encoding="utf-8")
                else:
                    self.page.unlink()
                problems = manifest.write(self.data, manifest.build(self.data))
                self.assertEqual([(p.level, p.where) for p in problems],
                                 [("error", "raw/topdev/pilot/ba/tuananh-01/a.html")])
                self.assertEqual(self._files(), before)

        problems = manifest.write(self.data, manifest.build(self.data), allow_removal=True)
        self.assertEqual([p.level for p in problems], ["warning"])
        self.assertEqual(self._files()[0].count(b"\n"), 2)

    def test_renaming_a_page_is_not_a_loss(self):
        manifest.write(self.data, manifest.build(self.data))
        self.page.rename(self.page.with_name("renamed.html"))
        self.assertEqual(manifest.write(self.data, manifest.build(self.data)), [])


class SummaryTest(ManifestCase):
    def test_counts_per_stratum(self):
        batch = self.batch()
        self.save(batch, "a.html", singlefile_page(TOPDEV.format("ba-vi-du-2141050")))
        self.save(batch, "b.html", plain_page())
        lines = manifest.summary(manifest.build(self.data))
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1].split(), ["topdev", "pilot", "ba", "1", "0", "1"])


if __name__ == "__main__":
    unittest.main()
