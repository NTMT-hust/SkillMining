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

from skillmining.skills.benchmark import ALL_MODEL_KEYS, run_benchmark
from skillmining.skills.bilstm_crf import (
    BiLstmCrfConfig,
    extract_postings_with_bilstm_crf,
    load_bilstm_checkpoint,
    load_fasttext_embeddings,
    train_bilstm_crf_classifier,
)
from skillmining.skills.bio import (
    BEGIN_SKILL,
    BIO_LABELS,
    INSIDE_SKILL,
    OUTSIDE,
    AnnotatedSentence,
)
from skillmining.skills.crf import (
    CrfConfig,
    LinearChainCRF,
    extract_postings_with_crf,
    predict_sentences_with_crf,
    train_crf_classifier,
)
from skillmining.skills.crf import main as crf_main
from skillmining.skills.gliner_probe import (
    GlinerConfig,
    extract_postings_with_gliner,
    predict_sentences_with_gliner,
    select_non_overlapping_char_spans,
)
from skillmining.skills.phobert import TrainConfig, encode_sentence_windows

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _RecordingTokenizer:
    """Tokenizer stub recording exact formatted word strings passed to tokenize()."""

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    cls_token_id = None
    sep_token_id = None

    def __init__(self) -> None:
        self.seen_words: list[str] = []
        self._vocab: dict[str, int] = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}

    def register(self, pieces: list[str]) -> None:
        for piece in pieces:
            if piece not in self._vocab:
                self._vocab[piece] = 10 + len(self._vocab)

    def tokenize(self, text: str) -> list[str]:
        self.seen_words.append(text)
        return text.split() if " " in text else [text]

    def convert_tokens_to_ids(self, tokens: list[str] | str) -> list[int] | int:
        if isinstance(tokens, str):
            return self._vocab.get(tokens, 4 + (sum(ord(c) for c in tokens) % 200))
        return [
            self._vocab.get(tok, 4 + (sum(ord(c) for c in tok) % 200))
            for tok in tokens
        ]


def _make_sample_sentence(pid: str, role: str = "IT") -> AnnotatedSentence:
    return AnnotatedSentence(
        posting_id=pid,
        sentence_id=f"{pid}#s0",
        text="Build Python and Power BI services with FastAPI",
        tokens=("Build", "Python", "and", "Power", "BI", "services", "with", "FastAPI"),
        offsets=(
            (0, 5),
            (6, 12),
            (13, 16),
            (17, 22),
            (23, 25),
            (26, 34),
            (35, 39),
            (40, 47),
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


class CrfPresetsAndGlinerTest(unittest.TestCase):
    def test_crf_trains_converges_reloads_and_extracts_postings(self) -> None:
        train_sents = [_make_sample_sentence(f"tr-{i}") for i in range(10)]
        dev_sents = [_make_sample_sentence(f"dv-{i}") for i in range(3)]
        test_sents = [_make_sample_sentence(f"te-{i}", role="BA") for i in range(3)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crf_dir = root / "crf_run"
            manifest = train_crf_classifier(
                train_sents,
                dev_sents,
                crf_dir,
                CrfConfig(epochs=20, batch_size=4, learning_rate=0.08, seed=42),
                test_sentences=test_sents,
                eval_test=True,
            )
            self.assertGreaterEqual(manifest["best_dev_exact_f1"], 0.99)
            self.assertLess(
                manifest["history"][-1]["train_nll"],
                manifest["history"][0]["train_nll"],
            )
            reloaded, saved_cfg = LinearChainCRF.load(crf_dir / "best_crf.json")
            preds = predict_sentences_with_crf(reloaded, test_sents)
            self.assertEqual(
                [s.surface for s in preds[0].spans()],
                ["Python", "Power BI", "FastAPI"],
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
                "c1,itviec,Hà Nội,Build Python and Power BI services with FastAPI\n",
                encoding="utf-8",
            )
            mentions_dir = root / "crf_mentions"
            n_post, n_mapped, n_unmapped = extract_postings_with_crf(
                reloaded,
                postings_csv,
                mentions_dir,
                dictionary_csv=dict_csv,
                config=saved_cfg,
            )
            self.assertEqual((n_post, n_mapped, n_unmapped), (1, 2, 1))

            # Also verify CLI entrypoint
            cli_preds = root / "cli_preds.jsonl"
            test_path = root / "test.jsonl"
            from skillmining.skills.bio import write_bio_jsonl

            write_bio_jsonl(test_path, test_sents)
            with (
                patch(
                    "sys.argv",
                    [
                        "crf",
                        "predict",
                        "--checkpoint",
                        str(crf_dir / "best_crf.json"),
                        "--input",
                        str(test_path),
                        "--output",
                        str(cli_preds),
                    ],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                crf_main()
            self.assertTrue(cli_preds.is_file())

    def test_xlmr_and_esco_presets_strip_phobert_underscores_cleanly(self) -> None:
        sent = AnnotatedSentence(
            posting_id="vi-1",
            sentence_id="vi-1#s0",
            text="Kỹ năng phân tích nghiệp vụ và SQL",
            tokens=("Kỹ_năng", "phân_tích_nghiệp_vụ", "và", "SQL"),
            offsets=((0, 7), (8, 27), (28, 30), (31, 34)),
            tags=(OUTSIDE, BEGIN_SKILL, OUTSIDE, BEGIN_SKILL),
        )

        pho_cfg = TrainConfig.from_preset("phobert-base-v2")
        self.assertTrue(pho_cfg.resolved_phobert_underscores())
        self.assertEqual(pho_cfg.max_length, 256)
        pho_tok = _RecordingTokenizer()
        encode_sentence_windows(
            sent,
            0,
            pho_tok,
            use_phobert_underscores=pho_cfg.resolved_phobert_underscores(),
        )
        self.assertIn("phân_tích_nghiệp_vụ", pho_tok.seen_words)

        for preset in ("xlm-roberta-large", "esco-xlm-roberta-large"):
            xlmr_cfg = TrainConfig.from_preset(preset)
            self.assertFalse(xlmr_cfg.resolved_phobert_underscores())
            self.assertEqual(xlmr_cfg.max_length, 512)
            sp_tok = _RecordingTokenizer()
            wins = encode_sentence_windows(
                sent,
                0,
                sp_tok,
                use_phobert_underscores=xlmr_cfg.resolved_phobert_underscores(),
            )
            self.assertIn("phân tích nghiệp vụ", sp_tok.seen_words)
            # Word index 1 still points cleanly to the first subword of "phân tích nghiệp vụ"!
            first_map = dict(wins[0].first_subword_positions)
            self.assertEqual(set(first_map), {0, 1, 2, 3})
            self.assertEqual(wins[0].label_ids[first_map[1]], 1)

    def test_gliner_zero_shot_span_selection_and_corpus_probe(self) -> None:
        raw = [
            {"start": 6, "end": 12, "label": "skill", "score": 0.92},   # Python
            {"start": 6, "end": 10, "label": "skill", "score": 0.80},   # overlap lower score
            {"start": 17, "end": 25, "label": "skill", "score": 0.88},  # Power BI
            {"start": 40, "end": 47, "label": "skill", "score": 0.30},  # below threshold
        ]
        chosen = select_non_overlapping_char_spans(raw, threshold=0.50)
        self.assertEqual([(s, e) for s, e, _ in chosen], [(6, 12), (17, 25)])

        def mock_predictor(
            text: str,
            labels: Any,
            threshold: float,
            flat_ner: bool,
        ) -> list[dict[str, Any]]:
            spans: list[dict[str, Any]] = []
            for target, score in (("Python", 0.91), ("Power BI", 0.87), ("FastAPI", 0.79)):
                pos = text.find(target)
                if pos >= 0:
                    spans.append({
                        "start": pos,
                        "end": pos + len(target),
                        "label": labels[0],
                        "score": score,
                    })
            return spans

        sent = _make_sample_sentence("g-1")
        preds = predict_sentences_with_gliner(
            [sent], GlinerConfig(threshold=0.50), predictor=mock_predictor
        )
        self.assertEqual(preds[0].annotation_status, "predicted_zero_shot")
        self.assertEqual([s.surface for s in preds[0].spans()], ["Python", "Power BI", "FastAPI"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dict_csv = root / "dict.csv"
            dict_csv.write_text(
                "canonical,aliases,category\nPython,Python,language\nPower BI,Power BI,analytics\n",
                encoding="utf-8",
            )
            postings_csv = root / "postings.csv"
            postings_csv.write_text(
                "posting_id,source,description\n"
                "p1,itviec,Build Python and Power BI services with FastAPI\n",
                encoding="utf-8",
            )
            out_dir = root / "gliner_mentions"
            n_post, n_mapped, n_unmapped = extract_postings_with_gliner(
                postings_csv,
                out_dir,
                GlinerConfig(threshold=0.50),
                dictionary_csv=dict_csv,
                predictor=mock_predictor,
            )
            self.assertEqual((n_post, n_mapped, n_unmapped), (1, 2, 1))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class BiLstmCrfAndFullBenchmarkTorchTest(unittest.TestCase):
    def _tiny_transformer_builder(self, _: TrainConfig) -> tuple[Any, Any]:
        if sys.platform == "win32":
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from torch import nn

        @dataclass
        class _Cfg:
            model_type: str = "roberta"
            max_position_embeddings: int = 514
            pad_token_id: int = 1

        tok = _RecordingTokenizer()
        tok.register(["Build", "Python", "and", "Power", "BI", "services", "with", "FastAPI"])

        class _TinyEncoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _Cfg()
                self.embed = nn.Embedding(256, 32, padding_idx=1)
                self.conv = nn.Conv1d(32, 32, kernel_size=3, padding=1)
                self.head = nn.Linear(32, len(BIO_LABELS))

            def forward(self, input_ids: Any, attention_mask: Any = None) -> dict[str, Any]:
                x = self.embed(input_ids)
                if attention_mask is not None:
                    x = x * attention_mask.unsqueeze(-1).float()
                h = torch.relu(self.conv(x.transpose(1, 2)).transpose(1, 2))
                return {"logits": self.head(x + h)}

        return _TinyEncoder(), tok

    def test_bilstm_crf_with_fasttext_and_seven_model_benchmark(self) -> None:
        train_sents = [_make_sample_sentence(f"tr-{i}") for i in range(12)]
        dev_sents = [_make_sample_sentence(f"dv-{i}") for i in range(3)]
        test_sents = [_make_sample_sentence(f"te-{i}", role="BA") for i in range(3)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Create synthetic fastText .vec file (dim=8)
            vec_path = root / "mini_fasttext.vec"
            vec_path.write_text(
                "4 8\n"
                "python 0.8 0.1 -0.2 0.3 0.5 -0.4 0.2 0.7\n"
                "power 0.6 0.2 -0.1 0.4 0.4 -0.3 0.1 0.6\n"
                "bi 0.5 0.3 -0.1 0.5 0.3 -0.2 0.2 0.5\n"
                "fastapi 0.9 0.0 -0.3 0.2 0.6 -0.5 0.3 0.8\n",
                encoding="utf-8",
            )
            emb_tensor, dim, matched = load_fasttext_embeddings(
                vec_path,
                {"<pad>": 0, "<unk>": 1, "python": 2, "fastapi": 3, "other": 4},
            )
            self.assertEqual(dim, 8)
            self.assertEqual(matched, 2)
            self.assertEqual(tuple(emb_tensor.shape), (5, 8))

            # 2. Train standalone BiLSTM-CRF + reload + extract corpus
            bilstm_dir = root / "bilstm"
            b_cfg = BiLstmCrfConfig(
                word_dim=16,
                char_dim=8,
                char_filters=8,
                hidden_dim=24,
                epochs=25,
                batch_size=4,
                learning_rate=8e-3,
                patience=10,
                seed=42,
                device="cpu",
            )
            b_manifest = train_bilstm_crf_classifier(
                train_sents,
                dev_sents,
                bilstm_dir,
                b_cfg,
                pretrained_vectors=vec_path,
                test_sentences=test_sents,
                eval_test=True,
            )
            self.assertEqual(b_manifest["pretrained_words_matched"], 4)
            self.assertGreaterEqual(b_manifest["best_dev_exact_f1"], 0.95)

            b_model, b_vocab, loaded_b_cfg = load_bilstm_checkpoint(
                bilstm_dir / "best_model", device="cpu"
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
                "posting_id,source,description\n"
                "b1,itviec,Build Python and Power BI services with FastAPI\n",
                encoding="utf-8",
            )
            b_mentions = root / "bilstm_mentions"
            n_post, n_map, n_unmap = extract_postings_with_bilstm_crf(
                b_model,
                b_vocab,
                postings_csv,
                b_mentions,
                dictionary_csv=dict_csv,
                config=loaded_b_cfg,
            )
            self.assertEqual((n_post, n_map, n_unmap), (1, 2, 1))

            # 3. Run unified benchmark across ALL 7 model keys!
            def mock_gliner(
                text: str, labels: Any, threshold: float, flat_ner: bool
            ) -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                for kw in ("Python", "Power BI", "FastAPI"):
                    idx = text.find(kw)
                    if idx >= 0:
                        out.append({"start": idx, "end": idx + len(kw), "score": 0.9})
                return out

            bench_dir = root / "full_benchmark"
            report = run_benchmark(
                ALL_MODEL_KEYS,
                train_sents,
                dev_sents,
                bench_dir,
                test_sentences=test_sents,
                eval_test=True,
                dictionary_csv=dict_csv,
                pretrained_vectors=vec_path,
                transformer_epochs=15,
                bilstm_epochs=18,
                crf_epochs=15,
                batch_size=4,
                seed=42,
                device="cpu",
                min_support_spans=1,
                transformer_builder=self._tiny_transformer_builder,
                gliner_predictor=mock_gliner,
            )
            self.assertEqual(len(report["summaries"]), 7)
            with (bench_dir / "supervised_eval_summary.csv").open(
                "r", encoding="utf-8-sig"
            ) as stream:
                sup_rows = list(csv.DictReader(stream))
            with (bench_dir / "zeroshot_eval_summary.csv").open(
                "r", encoding="utf-8-sig"
            ) as stream:
                zs_rows = list(csv.DictReader(stream))
            self.assertEqual(len(sup_rows), 6)
            self.assertEqual(len(zs_rows), 1)
            self.assertEqual(zs_rows[0]["paradigm"], "zero_shot")


if __name__ == "__main__":
    unittest.main()
