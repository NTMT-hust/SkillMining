"""Unified multi-model benchmark runner across all proposal model tiers.

Trains and evaluates any subset of the project's five extraction tiers on
identical posting-disjoint splits:
  - m1_dictionary : M1 bilingual dictionary matcher (rule_based)
  - crf           : M2a statistical Linear-Chain CRF (supervised_statistical)
  - bilstm_crf    : M2b CharCNN + fastText + BiLSTM-CRF (supervised_neural)
  - phobert       : M3 PhoBERT-v2 BIO classifier (supervised_transformer)
  - xlmr          : M4 XLM-RoBERTa BIO classifier (supervised_transformer)
  - esco_xlmr     : M4-ext ESCOXLM-R BIO classifier (supervised_transformer)
  - gliner        : M5 GLiNER zero-shot span NER probe (zero_shot; kept in a
                    dedicated zero-shot report as well as tagged in summary)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .bilstm_crf import (
    BiLstmCrfConfig,
    load_bilstm_checkpoint,
    predict_sentences_with_bilstm_crf,
    train_bilstm_crf_classifier,
)
from .bio import (
    AnnotatedSentence,
    load_annotations,
    predict_m1_on_sentences,
    write_bio_jsonl,
)
from .crf import (
    CrfConfig,
    LinearChainCRF,
    predict_sentences_with_crf,
    train_crf_classifier,
)
from .dictionary import SkillMatcher, SkillNormalizer, read_dictionary
from .eval import (
    _BREAKDOWN_FIELDS,
    _ERROR_SUMMARY_FIELDS,
    _SUMMARY_FIELDS,
    evaluate_predictions,
)
from .gliner_probe import GlinerConfig, SpanPredictor, predict_sentences_with_gliner
from .phobert import (
    TrainConfig,
    WordSubwordTokenizer,
    predict_sentences_with_model,
    train_phobert_classifier,
    verify_disjoint_postings,
    verify_gold_annotations,
)

ALL_MODEL_KEYS: tuple[str, ...] = (
    "m1_dictionary",
    "crf",
    "bilstm_crf",
    "phobert",
    "xlmr",
    "esco_xlmr",
    "gliner",
)


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    models: Sequence[str],
    train_sentences: Sequence[AnnotatedSentence],
    dev_sentences: Sequence[AnnotatedSentence],
    output_dir: Path,
    *,
    test_sentences: Sequence[AnnotatedSentence] | None = None,
    eval_test: bool = False,
    dictionary_csv: Path | None = None,
    pretrained_vectors: Path | None = None,
    xlmr_preset: str = "xlm-roberta-large",
    gliner_threshold: float = 0.50,
    transformer_epochs: int = 10,
    bilstm_epochs: int = 20,
    crf_epochs: int = 18,
    batch_size: int = 16,
    seed: int = 42,
    device: str = "auto",
    allow_non_gold: bool = False,
    min_support_spans: int = 20,
    transformer_builder: Callable[[TrainConfig], tuple[Any, WordSubwordTokenizer]] | None = None,
    gliner_predictor: SpanPredictor | None = None,
) -> dict[str, Any]:
    """Train/run selected models and write unified RQ4 comparison tables."""
    unknown = [m for m in models if m not in ALL_MODEL_KEYS]
    if unknown:
        raise ValueError(f"Unknown model keys {unknown}; choose from {ALL_MODEL_KEYS}.")
    if eval_test and not test_sentences:
        raise ValueError("eval_test=True requires non-empty test_sentences.")

    splits: list[tuple[str, Sequence[AnnotatedSentence]]] = [
        ("train", train_sentences),
        ("dev", dev_sentences),
    ]
    if test_sentences is not None:
        splits.append(("test", test_sentences))
    verify_disjoint_postings(splits)

    target_split_name = "test" if eval_test else "dev"
    eval_gold = test_sentences if (eval_test and test_sentences is not None) else dev_sentences
    verify_gold_annotations(
        eval_gold, split_name=target_split_name, allow_non_gold=allow_non_gold
    )

    entries = read_dictionary(dictionary_csv) if dictionary_csv is not None else None
    normalizer = SkillNormalizer(entries) if entries is not None else None

    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"

    summaries: list[dict[str, object]] = []
    breakdowns: list[dict[str, object]] = []
    error_summaries: list[dict[str, object]] = []
    per_model_manifests: dict[str, Any] = {}

    for key in models:
        model_dir = runs_dir / key
        model_dir.mkdir(parents=True, exist_ok=True)

        if key == "m1_dictionary":
            if entries is None:
                raise ValueError("Model 'm1_dictionary' requires dictionary_csv.")
            matcher = SkillMatcher(entries)
            preds = predict_m1_on_sentences(eval_gold, matcher)
            display = "M1_dictionary"
            paradigm = "rule_based"
            write_bio_jsonl(model_dir / f"{target_split_name}_predictions.jsonl", preds)
            per_model_manifests[key] = {"model": display, "paradigm": paradigm}

        elif key == "crf":
            crf_cfg = CrfConfig(epochs=crf_epochs, batch_size=batch_size, seed=seed)
            manifest = train_crf_classifier(
                train_sentences,
                dev_sentences,
                model_dir,
                crf_cfg,
                test_sentences=test_sentences,
                eval_test=eval_test,
                allow_non_gold=allow_non_gold,
                dictionary_csv=dictionary_csv,
            )
            crf_model, _ = LinearChainCRF.load(model_dir / "best_crf.json")
            preds = predict_sentences_with_crf(crf_model, eval_gold)
            display = "M2a_CRF"
            paradigm = "supervised_statistical"
            per_model_manifests[key] = manifest

        elif key == "bilstm_crf":
            bilstm_cfg = BiLstmCrfConfig(
                epochs=bilstm_epochs,
                batch_size=batch_size,
                seed=seed,
                device=device,
            )
            manifest = train_bilstm_crf_classifier(
                train_sentences,
                dev_sentences,
                model_dir,
                bilstm_cfg,
                pretrained_vectors=pretrained_vectors,
                test_sentences=test_sentences,
                eval_test=eval_test,
                allow_non_gold=allow_non_gold,
                dictionary_csv=dictionary_csv,
            )
            b_model, b_vocab, _ = load_bilstm_checkpoint(
                model_dir / "best_model", device=device
            )
            preds = predict_sentences_with_bilstm_crf(
                b_model, b_vocab, eval_gold, device=device
            )
            display = "M2b_BiLSTM_CRF"
            paradigm = "supervised_neural"
            per_model_manifests[key] = manifest

        elif key in {"phobert", "xlmr", "esco_xlmr"}:
            preset_name = {
                "phobert": "phobert-base-v2",
                "xlmr": xlmr_preset,
                "esco_xlmr": "esco-xlm-roberta-large",
            }[key]
            t_cfg = TrainConfig.from_preset(
                preset_name,
                epochs=transformer_epochs,
                batch_size=batch_size,
                seed=seed,
                device=device,
            )
            manifest = train_phobert_classifier(
                train_sentences,
                dev_sentences,
                model_dir,
                t_cfg,
                test_sentences=test_sentences,
                eval_test=eval_test,
                allow_non_gold=allow_non_gold,
                normalizer=normalizer,
                model_builder=transformer_builder,
            )
            pred_file = (
                model_dir / "test_predictions.jsonl"
                if eval_test
                else model_dir / "dev_predictions.jsonl"
            )
            preds = load_annotations(pred_file)
            display = t_cfg.display_name
            paradigm = "supervised_transformer"
            per_model_manifests[key] = manifest

        elif key == "gliner":
            g_cfg = GlinerConfig(threshold=gliner_threshold, device=device)
            preds = predict_sentences_with_gliner(
                eval_gold, g_cfg, predictor=gliner_predictor
            )
            write_bio_jsonl(model_dir / f"{target_split_name}_predictions.jsonl", preds)
            display = "M5_GLiNER_zeroshot"
            paradigm = "zero_shot"
            per_model_manifests[key] = {
                "model": display,
                "paradigm": paradigm,
                "threshold": gliner_threshold,
            }
        else:  # pragma: no cover
            raise AssertionError(f"Unhandled model key: {key}")

        # Unused import guard: predict_sentences_with_model re-exported for callers
        _ = predict_sentences_with_model

        sum_row, b_rows, err_rows, _ = evaluate_predictions(
            display,
            eval_gold,
            preds,
            normalizer=normalizer,
            min_support_spans=min_support_spans,
            paradigm=paradigm,
        )
        summaries.append(sum_row)
        breakdowns.extend(b_rows)
        error_summaries.extend(err_rows)

    supervised_and_rule = [r for r in summaries if r["paradigm"] != "zero_shot"]
    zero_shot_only = [r for r in summaries if r["paradigm"] == "zero_shot"]

    _write_csv(output_dir / "eval_summary.csv", _SUMMARY_FIELDS, summaries)
    _write_csv(
        output_dir / "supervised_eval_summary.csv",
        _SUMMARY_FIELDS,
        supervised_and_rule,
    )
    if zero_shot_only:
        _write_csv(
            output_dir / "zeroshot_eval_summary.csv",
            _SUMMARY_FIELDS,
            zero_shot_only,
        )
    _write_csv(output_dir / "eval_breakdowns.csv", _BREAKDOWN_FIELDS, breakdowns)
    _write_csv(output_dir / "error_summary.csv", _ERROR_SUMMARY_FIELDS, error_summaries)

    report = {
        "evaluated_split": target_split_name,
        "seed": seed,
        "models_run": list(models),
        "summaries": summaries,
        "runs": per_model_manifests,
    }
    (output_dir / "benchmark_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODEL_KEYS,
        default=["m1_dictionary", "crf", "bilstm_crf", "phobert"],
        help="subset of model tiers to run on identical splits",
    )
    parser.add_argument("--train", type=Path, required=True, help="train.jsonl or .conll")
    parser.add_argument("--dev", type=Path, required=True, help="dev.jsonl or .conll")
    parser.add_argument("--test", type=Path, help="optional held-out test.jsonl or .conll")
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="evaluate frozen models once on --test instead of --dev",
    )
    parser.add_argument("--dictionary", type=Path, help="skill dictionary CSV")
    parser.add_argument("--pretrained-vectors", type=Path, help="optional fastText .vec")
    parser.add_argument(
        "--xlmr-preset",
        choices=("xlm-roberta-base", "xlm-roberta-large"),
        default="xlm-roberta-large",
    )
    parser.add_argument("--gliner-threshold", type=float, default=0.50)
    parser.add_argument("--transformer-epochs", type=int, default=10)
    parser.add_argument("--bilstm-epochs", type=int, default=20)
    parser.add_argument("--crf-epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-non-gold", action="store_true")
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    report = run_benchmark(
        args.models,
        load_annotations(args.train),
        load_annotations(args.dev),
        args.output_dir,
        test_sentences=load_annotations(args.test) if args.test is not None else None,
        eval_test=args.eval_test,
        dictionary_csv=args.dictionary,
        pretrained_vectors=args.pretrained_vectors,
        xlmr_preset=args.xlmr_preset,
        gliner_threshold=args.gliner_threshold,
        transformer_epochs=args.transformer_epochs,
        bilstm_epochs=args.bilstm_epochs,
        crf_epochs=args.crf_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        allow_non_gold=args.allow_non_gold,
        min_support_spans=args.min_support,
    )
    for row in report["summaries"]:
        print(
            f"{row['model']} [{row['paradigm']}]: "
            f"exact P={float(str(row['exact_precision'])):.3f} "
            f"R={float(str(row['exact_recall'])):.3f} "
            f"F1={float(str(row['exact_f1'])):.3f}"
        )


if __name__ == "__main__":
    main()
