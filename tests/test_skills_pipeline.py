from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skillmining import demo
from skillmining.skills.analyze import analyze, normalize_region
from skillmining.skills.bio import (
    BEGIN_SKILL,
    INSIDE_SKILL,
    OUTSIDE,
    AnnotatedSentence,
    bio_to_spans,
    compute_iaa,
    detect_language,
    grouped_kfold_by_posting,
    load_annotations,
    repair_bio_tags,
    sample_postings_for_annotation,
    spans_to_bio,
    split_by_posting,
    tokenize_with_offsets,
    write_bio_jsonl,
    write_conll,
)
from skillmining.skills.dictionary import (
    SkillEntry,
    SkillMatcher,
    SkillNormalizer,
    read_dictionary,
)
from skillmining.skills.eval import evaluate_predictions
from skillmining.skills.eval import main as eval_main


class DictionaryAndNormalizerTest(unittest.TestCase):
    def test_boundary_aware_and_longest_non_overlapping_matches(self) -> None:
        entries = [
            SkillEntry("C", ("C",), "language"),
            SkillEntry("C++", ("C++",), "language"),
            SkillEntry("C#", ("C#",), "language"),
            SkillEntry("Power BI", ("Power BI", "Microsoft Power BI"), "analytics"),
            SkillEntry("BI", ("BI",), "analytics"),
        ]
        matcher = SkillMatcher(entries)
        text = "Use C++, C#, and Microsoft   Power BI; plain C is optional."
        hits = matcher.find(text)
        self.assertEqual(
            [(hit.canonical, text[hit.start : hit.end]) for hit in hits],
            [
                ("C++", "C++"),
                ("C#", "C#"),
                ("Power BI", "Microsoft   Power BI"),
                ("C", "C"),
            ],
        )

    def test_colliding_aliases_raise_value_error(self) -> None:
        entries = [
            SkillEntry("Java", ("Java", "JS"), "language"),
            SkillEntry("JavaScript", ("JavaScript", "js"), "language"),
        ]
        with self.assertRaises(ValueError):
            SkillMatcher(entries)
        with self.assertRaises(ValueError):
            SkillNormalizer(entries)

    def test_normalizer_handles_phobert_underscores_and_case(self) -> None:
        normalizer = SkillNormalizer([
            SkillEntry("Business Analysis", ("phân tích nghiệp vụ", "BA skill"), "ba_method"),
            SkillEntry("Power BI", ("Power BI",), "analytics"),
        ])
        self.assertEqual(
            normalizer.resolve("Phân_tích_nghiệp_vụ"),
            ("Business Analysis", "ba_method", "phân tích nghiệp vụ"),
        )
        self.assertEqual(
            normalizer.resolve("power_bi,"),
            ("Power BI", "analytics", "Power BI"),
        )
        self.assertIsNone(normalizer.resolve("FastAPI"))


class BioTokenizationAndSplitsTest(unittest.TestCase):
    def test_tech_tokens_slash_lists_and_vi_compounds_keep_exact_offsets(self) -> None:
        text = "Có kinh nghiệm phân tích nghiệp vụ với C++, .NET, Node.js, CI/CD và Python/SQL."
        tokens = tokenize_with_offsets(text, segment_vi_compounds=True)
        surfaces = [tok.text for tok in tokens]
        self.assertIn("kinh_nghiệm", surfaces)
        self.assertIn("phân_tích_nghiệp_vụ", surfaces)
        self.assertIn("C++", surfaces)
        self.assertIn(".NET", surfaces)
        self.assertIn("Node.js", surfaces)
        self.assertIn("CI/CD", surfaces)
        self.assertIn("Python", surfaces)
        self.assertIn("SQL", surfaces)
        for tok in tokens:
            self.assertEqual(
                text[tok.start : tok.end].replace(" ", "_"),
                tok.text,
            )

    def test_language_detection_distinguishes_vi_en_and_mixed(self) -> None:
        self.assertEqual(detect_language("Build Python APIs and maintain SQL databases."), "en")
        self.assertEqual(
            detect_language("Có kinh nghiệm phân tích nghiệp vụ và giao tiếp khách hàng tốt."),
            "vi",
        )
        self.assertEqual(
            detect_language("Có kinh nghiệm làm việc với Python, Docker, Kubernetes và Cloud."),
            "mixed",
        )

    def test_spans_to_bio_and_bio_to_spans_roundtrip(self) -> None:
        text = "Prepare user stories and Power BI dashboards."
        tokens = tokenize_with_offsets(text)
        matcher = SkillMatcher([
            SkillEntry("User stories", ("user stories",), "ba"),
            SkillEntry("Power BI", ("Power BI",), "analytics"),
        ])
        hits = matcher.find(text)
        tags = spans_to_bio(tokens, [(h.start, h.end) for h in hits])
        spans = bio_to_spans(
            [t.text for t in tokens],
            [(t.start, t.end) for t in tokens],
            tags,
            source_text=text,
        )
        self.assertEqual([s.surface for s in spans], ["user stories", "Power BI"])

    def test_repair_bio_tags_strict_and_permissive(self) -> None:
        with self.assertRaises(ValueError):
            repair_bio_tags([OUTSIDE, INSIDE_SKILL], strict=True)
        self.assertEqual(
            repair_bio_tags([OUTSIDE, INSIDE_SKILL, INSIDE_SKILL]),
            [OUTSIDE, BEGIN_SKILL, INSIDE_SKILL],
        )

    def test_jsonl_and_skillspan_conll_io_and_iaa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conll_path = root / "skillspan_sample.conll"
            conll_path.write_text(
                "# id = post-1\n"
                "# role = IT\n"
                "Experience\tO\n"
                "with\tO\n"
                "Apache\tB-Skill\n"
                "Spark\tI-Skill\n"
                "and\tO\n"
                "SQL\tB-Knowledge\n\n",
                encoding="utf-8",
            )
            loaded = load_annotations(conll_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual([s.surface for s in loaded[0].spans()], ["Apache Spark", "SQL"])

            jsonl_path = root / "roundtrip.jsonl"
            write_bio_jsonl(jsonl_path, loaded)
            reloaded = load_annotations(jsonl_path)
            self.assertEqual(loaded[0].tags, reloaded[0].tags)

            out_conll = root / "exported.conll"
            write_conll(out_conll, reloaded)
            self.assertEqual(load_annotations(out_conll)[0].tags, loaded[0].tags)

            # Second annotator misses "SQL" -> partial agreement (< 1.0, > 0.0).
            annotator_b = [
                AnnotatedSentence(
                    posting_id=loaded[0].posting_id,
                    sentence_id=loaded[0].sentence_id,
                    text=loaded[0].text,
                    tokens=loaded[0].tokens,
                    offsets=loaded[0].offsets,
                    tags=("O", "O", "B-SKILL", "I-SKILL", "O", "O"),
                    role="IT",
                )
            ]
            iaa = compute_iaa(loaded, annotator_b)
            self.assertEqual(iaa["paired_sentences"], 1)
            self.assertGreater(float(iaa["cohen_kappa"]), 0.4)
            self.assertAlmostEqual(float(iaa["exact_span_f1"]), 2 / 3, places=5)

    def test_posting_splits_and_grouped_kfold_never_leak_postings(self) -> None:
        sentences: list[AnnotatedSentence] = []
        for idx in range(20):
            pid = f"post-{idx:03d}"
            role = "BA" if idx < 6 else "IT"
            source = "topdev" if idx % 2 == 0 else "itviec"
            for s_idx in range(2):
                sentences.append(
                    AnnotatedSentence(
                        posting_id=pid,
                        sentence_id=f"{pid}#s{s_idx}",
                        text="Python SQL",
                        tokens=("Python", "SQL"),
                        offsets=((0, 6), (7, 10)),
                        tags=(BEGIN_SKILL, BEGIN_SKILL),
                        source=source,
                        role=role,
                    )
                )

        splits = split_by_posting(sentences, seed=42)
        train_ids = {s.posting_id for s in splits["train"]}
        dev_ids = {s.posting_id for s in splits["dev"]}
        test_ids = {s.posting_id for s in splits["test"]}
        self.assertTrue(train_ids and dev_ids and test_ids)
        self.assertEqual(len(train_ids & dev_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(dev_ids & test_ids), 0)
        self.assertEqual(len(train_ids | dev_ids | test_ids), 20)

        folds = grouped_kfold_by_posting(sentences, n_splits=5, seed=42)
        val_union: set[str] = set()
        for tr, va in folds:
            tr_ids = {s.posting_id for s in tr}
            va_ids = {s.posting_id for s in va}
            self.assertEqual(len(tr_ids & va_ids), 0)
            val_union |= va_ids
        self.assertEqual(len(val_union), 20)


class EvaluationAndCorpusAnalysisTest(unittest.TestCase):
    def test_one_to_one_overlap_and_unseen_recall_metrics(self) -> None:
        gold = [
            AnnotatedSentence(
                posting_id="p1",
                sentence_id="p1#s0",
                text="Python SQL FastAPI",
                tokens=("Python", "SQL", "FastAPI"),
                offsets=((0, 6), (7, 10), (11, 18)),
                tags=(BEGIN_SKILL, BEGIN_SKILL, BEGIN_SKILL),
                source="itviec",
                role="IT",
                language="en",
            )
        ]
        # Prediction merges Python+SQL into one span (1 boundary overlap, not 2!)
        # and finds unseen "FastAPI" exactly.
        pred = [
            AnnotatedSentence(
                posting_id="p1",
                sentence_id="p1#s0",
                text="Python SQL FastAPI",
                tokens=("Python", "SQL", "FastAPI"),
                offsets=((0, 6), (7, 10), (11, 18)),
                tags=(BEGIN_SKILL, INSIDE_SKILL, BEGIN_SKILL),
                source="itviec",
                role="IT",
                language="en",
                annotation_status="predicted",
            )
        ]
        normalizer = SkillNormalizer([
            SkillEntry("Python", ("Python",), "language"),
            SkillEntry("SQL", ("SQL",), "database"),
        ])
        summary, _, errors, _ = evaluate_predictions(
            "M2_mock",
            gold,
            pred,
            normalizer=normalizer,
            min_support_spans=1,
        )
        # Exact: only FastAPI matches (TP=1, FP=1, FN=2).
        self.assertEqual(summary["exact_tp"], 1)
        self.assertEqual(summary["exact_fp"], 1)
        self.assertEqual(summary["exact_fn"], 2)
        # Overlap: Python_SQL matches 1 of {Python, SQL}, FastAPI matches -> TP=2, FP=0, FN=1.
        self.assertEqual(summary["overlap_tp"], 2)
        self.assertEqual(summary["overlap_fp"], 0)
        self.assertEqual(summary["overlap_fn"], 1)
        # Unseen surface ("FastAPI") was recovered!
        self.assertEqual(summary["unseen_surface_gold"], 1)
        self.assertEqual(float(str(summary["unseen_surface_recall"])), 1.0)
        error_types = {row["error_type"] for row in errors}
        self.assertIn("boundary_error", error_types)
        self.assertIn("fn_known_alias", error_types)

    def test_eval_cli_and_corpus_analyzer_m1_and_m2_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            examples = Path(__file__).resolve().parents[1] / "examples"

            # 1. Run demo
            demo_dir = root / "demo"
            with (
                patch("sys.argv", ["demo", "--output-dir", str(demo_dir)]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                demo.main()
            self.assertTrue((demo_dir / "skill_prevalence.csv").is_file())
            self.assertTrue((demo_dir / "skill_location_prevalence.csv").is_file())
            self.assertTrue((demo_dir / "demo_eval_summary.csv").is_file())

            # 2. Run eval CLI on demo gold
            eval_dir = root / "eval"
            priv_err = eval_dir / "priv_errors.csv"
            with patch(
                "sys.argv",
                [
                    "eval",
                    "--gold",
                    str(examples / "annotations_demo.jsonl"),
                    "--dictionary",
                    str(examples / "skill_dictionary_demo.csv"),
                    "--private-error-spans",
                    str(priv_err),
                    "--output-dir",
                    str(eval_dir),
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                eval_main()
            self.assertTrue((eval_dir / "eval_summary.csv").is_file())
            self.assertTrue(priv_err.is_file())

            # 3. Verify M2 mentions mode preserves zero-skill posting denominators
            postings_csv = root / "postings.csv"
            postings_csv.write_text(
                "posting_id,source,city,description\n"
                "p1,itviec,Hà Nội,Python and SQL\n"
                "p2,itviec,Hồ Chí Minh; Hà Nội,General management role\n",
                encoding="utf-8",
            )
            mentions_csv = root / "m2_mentions.csv"
            mentions_csv.write_text(
                "posting_id,source,role,canonical,alias,category,start,end\n"
                "p1,itviec,IT,Python,Python,language,0,6\n"
                "p1,itviec,IT,SQL,SQL,database,11,14\n",
                encoding="utf-8",
            )
            m2_out = root / "m2_analysis"
            n_postings, n_mentions = analyze(
                postings_csv,
                None,
                m2_out,
                mentions_csv=mentions_csv,
                min_location_postings=2,
            )
            self.assertEqual((n_postings, n_mentions), (2, 2))
            with (m2_out / "skill_prevalence.csv").open("r", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            all_python = next(
                r for r in rows if r["group_type"] == "all" and r["skill"] == "Python"
            )
            self.assertEqual(int(all_python["group_postings"]), 2)
            self.assertAlmostEqual(float(all_python["share"]), 0.5, places=5)

    def test_region_normalization_and_annotation_sampling(self) -> None:
        self.assertEqual(normalize_region(""), "Unknown")
        self.assertEqual(normalize_region("Thành phố Hà Nội"), "Hanoi")
        self.assertEqual(normalize_region("TP. Hồ Chí Minh"), "Ho Chi Minh City")
        self.assertEqual(normalize_region("Đà Nẵng"), "Da Nang")
        self.assertEqual(normalize_region("Remote"), "Remote")
        self.assertEqual(normalize_region("Hà Nội; Hồ Chí Minh"), "Other/Multiple")
        self.assertEqual(normalize_region("Cần Thơ"), "Other/Multiple")

        examples = Path(__file__).resolve().parents[1] / "examples"
        entries = read_dictionary(examples / "skill_dictionary_demo.csv")
        drafts = sample_postings_for_annotation(
            examples / "postings_demo.csv",
            sample_size=4,
            roles_csv=examples / "role_labels_demo.csv",
            matcher=SkillMatcher(entries),
            seed=7,
        )
        self.assertEqual(len({d.posting_id for d in drafts}), 4)
        self.assertTrue(all(d.annotation_status == "silver_draft" for d in drafts))


if __name__ == "__main__":
    unittest.main()
