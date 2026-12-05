"""Apply the analysis and multi-model BIO evaluation to a fictional corpus.

Run from the repository root with ``python -m skillmining.demo``. The output
goes under the ignored ``data/`` directory and contains no real posting data.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .skills.analyze import analyze
from .skills.bio import load_annotations, predict_m1_on_sentences, split_by_posting
from .skills.crf import CrfConfig, LinearChainCRF, predict_sentences_with_crf, train_crf_classifier
from .skills.dictionary import SkillMatcher, SkillNormalizer, read_dictionary
from .skills.eval import evaluate_predictions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = PROJECT_ROOT / "examples"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo-output",
        help="folder for the fictional demo CSV outputs",
    )
    args = parser.parse_args()
    postings, mentions = analyze(
        EXAMPLES / "postings_demo.csv",
        EXAMPLES / "skill_dictionary_demo.csv",
        args.output_dir,
        EXAMPLES / "role_labels_demo.csv",
    )

    entries = read_dictionary(EXAMPLES / "skill_dictionary_demo.csv")
    normalizer = SkillNormalizer(entries)
    gold = load_annotations(EXAMPLES / "annotations_demo.jsonl")
    splits = split_by_posting(gold, train_ratio=0.50, dev_ratio=0.25, test_ratio=0.25, seed=42)

    m1_preds = predict_m1_on_sentences(gold, SkillMatcher(entries))
    m1_summary, _, _, _ = evaluate_predictions(
        "M1_dictionary",
        gold,
        m1_preds,
        normalizer=normalizer,
        min_support_spans=5,
        paradigm="rule_based",
    )

    crf_dir = args.output_dir / "crf_demo_model"
    train_crf_classifier(
        splits["train"],
        splits["dev"],
        crf_dir,
        CrfConfig(epochs=15, batch_size=4, seed=42),
    )
    crf_model, _ = LinearChainCRF.load(crf_dir / "best_crf.json")
    crf_preds = predict_sentences_with_crf(crf_model, splits["test"])
    crf_summary, _, _, _ = evaluate_predictions(
        "M2a_CRF",
        splits["test"],
        crf_preds,
        normalizer=normalizer,
        min_support_spans=2,
        paradigm="supervised_statistical",
    )

    eval_path = args.output_dir / "demo_eval_summary.csv"
    with eval_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(m1_summary.keys()))
        writer.writeheader()
        writer.writerows([m1_summary, crf_summary])

    print("FICTIONAL DEMO DATA — not project findings")
    print(f"Read {postings} postings and wrote {mentions} skill matches.")
    print(
        f"Demo BIO evaluation — M1 exact F1={float(str(m1_summary['exact_f1'])):.3f} | "
        f"CRF held-out exact F1={float(str(crf_summary['exact_f1'])):.3f}"
    )
    print(f"Open the output CSVs in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
