from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

from skillmining.skills.analyze import analyze
from skillmining.skills.bio import (
    BEGIN_SKILL,
    BIO_LABELS,
    IGNORE_INDEX,
    INSIDE_SKILL,
    OUTSIDE,
    AnnotatedSentence,
    load_annotations,
    write_bio_jsonl,
)
from skillmining.skills.dictionary import SkillEntry, SkillNormalizer
from skillmining.skills.phobert import (
    TrainConfig,
    encode_sentence_windows,
    extract_postings_with_model,
    load_checkpoint,
    merge_window_word_probs,
    resolve_effective_max_length,
    train_phobert_classifier,
    verify_disjoint_postings,
    verify_gold_annotations,
    viterbi_decode_bio,
)
from skillmining.skills.phobert import main as phobert_main

HAS_TORCH = importlib.util.find_spec("torch") is not None


class MockPhobertBpeTokenizer:
    """Offline slow-BPE style tokenizer (no .word_ids()) mimicking PhobertTokenizer."""

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    cls_token_id = None
    sep_token_id = None

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<s>": 0,
            "<pad>": 1,
            "</s>": 2,
            "<unk>": 3,
        }

    def _id_for(self, piece: str) -> int:
        if piece not in self._vocab:
            # Deterministic bucketed ID in [4, 255] so unseen test words map stably.
            self._vocab[piece] = 4 + (sum(ord(ch) for ch in piece) % 250)
        return self._vocab[piece]

    def register_vocab(self, pieces: list[str]) -> None:
        next_id = 260
        for piece in pieces:
            if piece not in self._vocab:
                self._vocab[piece] = next_id
                next_id += 1

    def tokenize(self, text: str) -> list[str]:
        # Split long tokens or compound words into BPE-like pieces with '@@'.
        if "_" in text:
            parts = text.split("_")
            return [f"{part}@@" for part in parts[:-1]] + [parts[-1]]
        if len(text) > 5:
            return [text[:3] + "@@", text[3:]]
        return [text]

    def convert_tokens_to_ids(self, tokens: list[str] | str) -> list[int] | int:
        if isinstance(tokens, str):
            return self._id_for(tokens)
        return [self._id_for(tok) for tok in tokens]


@dataclass
class _MockPhobertConfig:
    model_type: str = "roberta"
    max_position_embeddings: int = 258
    pad_token_id: int = 1


class PhobertAlignmentAndDecodingTest(unittest.TestCase):
    def test_effective_max_length_clamps_phobert_position_limit(self) -> None:
        cfg = _MockPhobertConfig()
        self.assertEqual(resolve_effective_max_length(512, cfg), 256)
        self.assertEqual(resolve_effective_max_length(128, cfg), 128)

    def test_subword_alignment_first_and_propagate_policies(self) -> None:
        tokenizer = MockPhobertBpeTokenizer()
        sent = AnnotatedSentence(
            posting_id="p1",
            sentence_id="p1#s0",
            text="Yêu cầu phân tích nghiệp vụ và SQL",
            tokens=("Yêu_cầu", "phân_tích_nghiệp_vụ", "và", "SQL"),
            offsets=((0, 7), (8, 27), (28, 30), (31, 34)),
            tags=(OUTSIDE, BEGIN_SKILL, OUTSIDE, BEGIN_SKILL),
        )
        # Word 0 -> 2 subwords, Word 1 -> 4 subwords, Word 2 -> 1 subword, Word 3 -> 1 subword.
        win_first = encode_sentence_windows(
            sent, 0, tokenizer, max_length=32, subword_label_policy="first"
        )
        self.assertEqual(len(win_first), 1)
        self.assertEqual(
            win_first[0].label_ids,
            (
                IGNORE_INDEX,  # <s>
                0,
                IGNORE_INDEX,  # Yêu@@ cầu
                1,
                IGNORE_INDEX,
                IGNORE_INDEX,
                IGNORE_INDEX,  # phân@@ tích@@ nghiệp@@ vụ
                0,  # và
                1,  # SQL
                IGNORE_INDEX,  # </s>
            ),
        )

        win_prop = encode_sentence_windows(
            sent, 0, tokenizer, max_length=32, subword_label_policy="propagate"
        )
        self.assertEqual(
            win_prop[0].label_ids,
            (
                IGNORE_INDEX,
                0,
                0,
                1,
                2,
                2,
                2,
                0,
                1,
                IGNORE_INDEX,
            ),
        )

    def test_sliding_window_chunking_and_overlap_merging(self) -> None:
        tokenizer = MockPhobertBpeTokenizer()
        words = tuple(f"tok{i}" for i in range(9))
        offsets = tuple((i * 5, i * 5 + 4) for i in range(9))
        tags = tuple([OUTSIDE] * 9)
        sent = AnnotatedSentence(
            posting_id="p2",
            sentence_id="p2#s0",
            text=" ".join(words),
            tokens=words,
            offsets=offsets,
            tags=tags,
        )
        # max_length=6 -> max_body=4 words per window, stride=2 -> step=2
        windows = encode_sentence_windows(
            sent, 0, tokenizer, max_length=6, word_stride=2, include_labels=False
        )
        self.assertGreater(len(windows), 2)
        covered_words = {
            word_idx
            for win in windows
            for word_idx, _ in win.first_subword_positions
        }
        self.assertEqual(covered_words, set(range(9)))

        # Give word 4 strong B-SKILL logits in every window where it appears.
        win_logits = []
        for win in windows:
            seq = [[3.0, -2.0, -2.0] for _ in win.input_ids]
            for word_idx, sub_pos in win.first_subword_positions:
                if word_idx == 4:
                    seq[sub_pos] = [-2.0, 4.0, -2.0]
            win_logits.append((win.first_subword_positions, seq))

        merged = merge_window_word_probs(9, win_logits)
        decoded = viterbi_decode_bio(merged)
        self.assertEqual(decoded[4], BEGIN_SKILL)
        self.assertEqual(decoded.count(BEGIN_SKILL), 1)

    def test_viterbi_forbids_invalid_o_to_i_transitions(self) -> None:
        # Word 0 strongly prefers O; Word 1 gives highest probability to I-SKILL,
        # moderate probability to B-SKILL, and low probability to O.
        probs = [
            (0.95, 0.03, 0.02),
            (0.05, 0.35, 0.60),
            (0.05, 0.10, 0.85),
        ]
        decoded = viterbi_decode_bio(probs)
        self.assertEqual(decoded, [OUTSIDE, BEGIN_SKILL, INSIDE_SKILL])

    def test_leakage_and_gold_status_guards_and_prepare_cli(self) -> None:
        sent_a = AnnotatedSentence(
            posting_id="leak-1",
            sentence_id="leak-1#s0",
            text="Python",
            tokens=("Python",),
            offsets=((0, 6),),
            tags=(BEGIN_SKILL,),
        )
        sent_b = AnnotatedSentence(
            posting_id="leak-1",
            sentence_id="leak-1#s1",
            text="SQL",
            tokens=("SQL",),
            offsets=((0, 3),),
            tags=(BEGIN_SKILL,),
        )
        with self.assertRaises(ValueError):
            verify_disjoint_postings([("train", [sent_a]), ("test", [sent_b])])

        silver = AnnotatedSentence(
            posting_id="p-silver",
            sentence_id="p-silver#s0",
            text="Python",
            tokens=("Python",),
            offsets=((0, 6),),
            tags=(BEGIN_SKILL,),
            annotation_status="silver_draft",
        )
        with self.assertRaises(ValueError):
            verify_gold_annotations([silver], split_name="train", allow_non_gold=False)
        verify_gold_annotations([silver], split_name="train", allow_non_gold=True)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            examples = Path(__file__).resolve().parents[1] / "examples"
            splits_dir = root / "splits"
            with patch(
                "sys.argv",
                [
                    "phobert",
                    "prepare-data",
                    "--annotations",
                    str(examples / "annotations_demo.jsonl"),
                    "--seed",
                    "42",
                    "--output-dir",
                    str(splits_dir),
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                phobert_main()
            self.assertTrue((splits_dir / "train.jsonl").is_file())
            self.assertTrue((splits_dir / "dev.jsonl").is_file())
            self.assertTrue((splits_dir / "test.jsonl").is_file())
            self.assertTrue((splits_dir / "split_manifest.json").is_file())


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class PhobertEndToEndTorchTest(unittest.TestCase):
    def _build_tiny_model_and_tokenizer(self, vocab_pieces: list[str]) -> Any:
        if sys.platform == "win32":
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from torch import nn

        tokenizer = MockPhobertBpeTokenizer()
        tokenizer.register_vocab(vocab_pieces)

        class TinyTokenClassifier(nn.Module):
            def __init__(self, vocab_size: int = 512, hidden: int = 48) -> None:
                super().__init__()
                self.config = _MockPhobertConfig()
                self.embed = nn.Embedding(vocab_size, hidden, padding_idx=1)
                self.context = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
                self.norm = nn.LayerNorm(hidden)
                self.classifier = nn.Linear(hidden, len(BIO_LABELS))

            def forward(
                self,
                input_ids: Any,
                attention_mask: Any = None,
            ) -> dict[str, Any]:
                x = self.embed(input_ids)
                if attention_mask is not None:
                    x = x * attention_mask.unsqueeze(-1).float()
                h = torch.relu(self.context(x.transpose(1, 2)).transpose(1, 2))
                logits = self.classifier(self.norm(x + h))
                return {"logits": logits}

        return TinyTokenClassifier, tokenizer

    def test_end_to_end_training_checkpoint_reload_and_corpus_mining(self) -> None:
        vocab_pieces = [
            "Build",
            "Py@@",
            "thon",
            "SQL",
            "Power",
            "BI",
            "Fast@@",
            "API",
            "services",
            "and",
            "reports",
            "with",
        ]
        model_cls, shared_tokenizer = self._build_tiny_model_and_tokenizer(vocab_pieces)

        def make_sent(pid: str, role: str) -> AnnotatedSentence:
            return AnnotatedSentence(
                posting_id=pid,
                sentence_id=f"{pid}#s0",
                text="Build Python and Power BI reports with FastAPI",
                tokens=("Build", "Python", "and", "Power", "BI", "reports", "with", "FastAPI"),
                offsets=(
                    (0, 5),
                    (6, 12),
                    (13, 16),
                    (17, 22),
                    (23, 25),
                    (26, 33),
                    (34, 38),
                    (39, 46),
                ),
                tags=(
                    OUTSIDE,
                    BEGIN_SKILL,
                    OUTSIDE,
                    BEGIN_SKILL,
                    INSIDE_SKILL,
                    OUTSIDE,
                    OUTSIDE,
                    BEGIN_SKILL,
                ),
                source="itviec",
                role=role,
                language="en",
                annotation_status="gold",
            )

        train_sents = [make_sent(f"tr-{i}", "IT") for i in range(12)]
        dev_sents = [make_sent(f"dv-{i}", "IT") for i in range(3)]
        test_sents = [make_sent(f"te-{i}", "BA") for i in range(3)]

        normalizer = SkillNormalizer([
            SkillEntry("Python", ("Python",), "language"),
            SkillEntry("Power BI", ("Power BI",), "analytics"),
        ])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_out = root / "m2_run"
            cfg = TrainConfig(
                model_name="tiny-local-phobert",
                max_length=64,
                epochs=25,
                batch_size=4,
                eval_batch_size=4,
                learning_rate=1e-2,
                warmup_ratio=0.1,
                patience=10,
                seed=123,
                device="cpu",
            )
            manifest = train_phobert_classifier(
                train_sents,
                dev_sents,
                model_out,
                cfg,
                test_sentences=test_sents,
                eval_test=True,
                normalizer=normalizer,
                model_builder=lambda _: (model_cls(), shared_tokenizer),
            )

            self.assertGreaterEqual(manifest["best_dev_exact_f1"], 0.95)
            self.assertIsNotNone(manifest["test_summary"])
            self.assertGreaterEqual(float(manifest["test_summary"]["exact_f1"]), 0.95)
            self.assertEqual(float(manifest["test_summary"]["unseen_surface_recall"]), 1.0)
            self.assertTrue((model_out / "training_manifest.json").is_file())
            self.assertTrue((model_out / "best_model" / "skillmining_m2_meta.json").is_file())

            # Reload saved checkpoint and run corpus extraction + RQ1-RQ3 analysis!
            reloaded_model, reloaded_tok, reloaded_cfg = load_checkpoint(
                model_out / "best_model",
                custom_builder=lambda _: (model_cls(), shared_tokenizer),
                device="cpu",
            )
            dict_csv = root / "dict.csv"
            dict_csv.write_text(
                "canonical,aliases,category\n"
                "Python,Python,language\n"
                "Power BI,Power BI,analytics\n",
                encoding="utf-8",
            )
            postings_csv = root / "postings.csv"
            postings_csv.write_text(
                "posting_id,source,city,description\n"
                "corp-1,itviec,Hà Nội,Build Python and Power BI reports with FastAPI\n"
                "corp-2,topdev,Đà Nẵng,Build Python and Power BI reports with FastAPI\n",
                encoding="utf-8",
            )
            mentions_dir = root / "m2_mentions"
            n_post, n_mapped, n_unmapped = extract_postings_with_model(
                reloaded_model,
                reloaded_tok,
                postings_csv,
                mentions_dir,
                dictionary_csv=dict_csv,
                config=reloaded_cfg,
            )
            self.assertEqual(n_post, 2)
            self.assertEqual(n_mapped, 4)  # Python + Power BI in 2 postings
            self.assertEqual(n_unmapped, 2)  # FastAPI in 2 postings

            with (mentions_dir / "unmapped_skill_candidates.csv").open(
                "r", encoding="utf-8-sig"
            ) as stream:
                unmapped_rows = list(csv.DictReader(stream))
            self.assertEqual(unmapped_rows[0]["normalized_surface"], "fastapi")
            self.assertEqual(int(unmapped_rows[0]["posting_count"]), 2)

            # Aggregate M2 mentions with analyze()
            analysis_dir = root / "m2_analysis"
            analyze(
                postings_csv,
                None,
                analysis_dir,
                mentions_csv=mentions_dir / "skill_mentions.csv",
                min_location_postings=1,
            )
            test_preds = load_annotations(model_out / "test_predictions.jsonl")
            self.assertEqual(len(test_preds), 3)
            write_bio_jsonl(root / "recheck.jsonl", test_preds)


if __name__ == "__main__":
    unittest.main()
