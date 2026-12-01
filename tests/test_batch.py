import json
import tempfile
import unittest
from pathlib import Path

from skillmining.collect.batch import (
    POSITIONS,
    SIDECAR,
    BatchError,
    close_batch,
    default_seed,
    find_batch,
    iter_batches,
    new_batch,
    systematic_positions,
    take_part,
)


class TempDataDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Path(self._tmp.name)


class NewBatchTest(TempDataDir):
    def _new(self, **overrides):
        options = {"source": "topdev", "wave": "pilot", "stratum": "ba", "collector": "tuananh",
                   "query": "business analyst", "frame_size": 213}
        options.update(overrides)
        return new_batch(self.data, **options)

    def test_creates_folder_and_sidecar(self):
        batch, positions = self._new()
        folder = self.data / "raw" / "topdev" / "pilot" / "ba" / "tuananh-01"
        self.assertEqual(batch.batch_id, "topdev-pilot-ba-tuananh-01")
        self.assertEqual(batch.folder(self.data), folder)
        self.assertEqual(positions, [])
        saved = json.loads((folder / SIDECAR).read_text(encoding="utf-8"))
        self.assertEqual(saved["query"], "business analyst")
        self.assertEqual(saved["frame_size"], 213)
        self.assertTrue(saved["opened_at"])

    def test_sequence_counts_per_collector(self):
        self._new()
        second, _ = self._new()
        other, _ = self._new(collector="an")
        self.assertEqual(second.batch_id, "topdev-pilot-ba-tuananh-02")
        self.assertEqual(other.batch_id, "topdev-pilot-ba-an-01")

    def test_rejects_requests_outside_the_protocol(self):
        bad = [
            {"source": "linkedin"},
            {"wave": "w9"},
            {"stratum": "sales"},
            {"collector": "Tuan Anh"},
            {"collector": "tuan-anh"},
            {"query": "", "filters": ""},
            {"frame_size": -1},
            {"part": "1/4"},
            {"target": 10, "frame_size": None},
            {"target": 0},
            {"target": 10, "part": "5/4"},
            {"target": 10, "part": "một"},
        ]
        for overrides in bad:
            with self.subTest(overrides=overrides), self.assertRaises(BatchError):
                self._new(**overrides)
        self.assertFalse((self.data / "raw").exists(), "a rejected request must create nothing")

    def test_systematic_batch_writes_positions_by_page(self):
        batch, positions = self._new(stratum="it", query="", filters="IT category",
                                     sort="newest first", wave="w1", frame_size=5039,
                                     target=800, part="1/4", page_size=20)
        self.assertEqual((batch.interval, batch.start, batch.seed), (7, 6, 1902977070))
        self.assertEqual(len(positions), 180)
        text = (batch.folder(self.data) / POSITIONS).read_text(encoding="utf-8")
        self.assertIn("page 1 | 6, 13, 20 | 6, 13, 20", text)
        self.assertIn("page 2 | 7, 14 | 27, 34", text)


class SystematicSampleTest(unittest.TestCase):
    def test_seed_and_start_are_stable_across_python_versions(self):
        # Pinned values: if these change, collectors on different Pythons would
        # open different postings for the same batch settings.
        self.assertEqual(default_seed("topdev", "w1"), 1902977070)
        self.assertEqual(default_seed("topdev", "pilot"), 2787314694)
        interval, start, positions = systematic_positions(5039, 800, 1902977070)
        self.assertEqual((interval, start, len(positions)), (7, 6, 720))
        self.assertEqual(systematic_positions(100, 12, 2787314694)[:2], (9, 7))

    def test_small_frame_is_taken_whole(self):
        interval, start, positions = systematic_positions(598, 800, 1)
        self.assertEqual((interval, start), (1, 1))
        self.assertEqual(positions, list(range(1, 599)))

    def test_start_is_always_inside_the_first_interval(self):
        for seed in range(200):
            interval, start, positions = systematic_positions(1000, 90, seed)
            self.assertEqual(interval, 12)
            self.assertTrue(1 <= start <= interval)
            self.assertTrue(all(1 <= p <= 1000 for p in positions))
            self.assertTrue(len(positions) <= 90)

    def test_parts_split_the_sample_without_overlap(self):
        _, _, positions = systematic_positions(5039, 800, 1902977070)
        shares = [take_part(positions, f"{i}/4") for i in range(1, 5)]
        self.assertEqual([p for share in shares for p in share], positions)
        self.assertEqual([len(share) for share in shares], [180, 180, 180, 180])
        uneven = [take_part(list(range(10)), f"{i}/3") for i in range(1, 4)]
        self.assertEqual([p for share in uneven for p in share], list(range(10)))


class CloseAndFindTest(TempDataDir):
    def test_close_records_effort(self):
        batch, _ = new_batch(self.data, source="vietnamworks", wave="pilot", stratum="boundary",
                             collector="son", query="data analyst", note="first try")
        closed = close_batch(self.data, batch.batch_id, skipped=7, minutes=18, note="fine")
        again = find_batch(self.data, batch.batch_id)
        self.assertEqual((again.skipped, again.minutes, again.note), (7, 18, "first try; fine"))
        self.assertEqual(again.closed_at, closed.closed_at)
        self.assertTrue(again.closed_at)

    def test_unknown_or_malformed_ids(self):
        for batch_id in ("topdev-pilot-ba-tuananh-01", "not-a-batch-id", ""):
            with self.subTest(batch_id=batch_id), self.assertRaises(BatchError):
                close_batch(self.data, batch_id, skipped=0, minutes=1)

    def test_negative_effort_is_rejected(self):
        batch, _ = new_batch(self.data, source="topdev", wave="pilot", stratum="ba",
                             collector="tri", query="business analyst")
        with self.assertRaises(BatchError):
            close_batch(self.data, batch.batch_id, skipped=-1, minutes=5)

    def test_moved_folder_is_reported_not_trusted(self):
        batch, _ = new_batch(self.data, source="topdev", wave="pilot", stratum="ba",
                             collector="tri", query="business analyst")
        folder = batch.folder(self.data)
        folder.rename(folder.with_name("tri-09"))
        (found,) = list(iter_batches(self.data))
        self.assertIsNone(found[1])
        self.assertIn("does not match", found[2])

    def test_unreadable_sidecar_is_reported(self):
        batch, _ = new_batch(self.data, source="topdev", wave="pilot", stratum="ba",
                             collector="tri", query="business analyst")
        (batch.folder(self.data) / SIDECAR).write_text("{broken", encoding="utf-8")
        (found,) = list(iter_batches(self.data))
        self.assertIsNone(found[1])


if __name__ == "__main__":
    unittest.main()
