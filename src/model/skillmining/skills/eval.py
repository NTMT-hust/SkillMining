"""Span-level evaluation, subgroup breakdowns, and error analysis for RQ4.

Evaluates M1 (dictionary matcher projected to BIO) and M2 (PhoBERT BIO tagger)
on identical sentence-level gold annotations using exact-span micro P/R/F1 as
primary metrics and one-to-one token-overlap P/R/F1 as secondary metrics.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .bio import (
    AnnotatedSentence,
    BioSpan,
    load_annotations,
    predict_m1_on_sentences,
)
from .dictionary import SkillMatcher, SkillNormalizer, read_dictionary

_SUMMARY_FIELDS = (
    "model",
    "paradigm",
    "postings",
    "sentences",
    "gold_spans",
    "pred_spans",
    "exact_tp",
    "exact_fp",
    "exact_fn",
    "exact_precision",
    "exact_recall",
    "exact_f1",
    "overlap_tp",
    "overlap_fp",
    "overlap_fn",
    "overlap_precision",
    "overlap_recall",
    "overlap_f1",
    "canonical_micro_f1",
    "canonical_macro_f1",
    "unseen_surface_gold",
    "unseen_surface_recall",
    "exact_jaccard",
    "exact_f0_5",
    "exact_f2",
    "exact_miss_rate",
    "exact_false_discovery_rate",
    "pred_gold_ratio",
    "boundary_error_rate",
    "mean_matched_iou",
    "token_accuracy",
    "token_kappa",
    "prevalence_spearman",
    "prevalence_mae",
)

_BREAKDOWN_FIELDS = (
    "model",
    "group_type",
    "group_value",
    "postings",
    "sentences",
    "gold_spans",
    "pred_spans",
    "sufficient_support",
    "exact_precision",
    "exact_recall",
    "exact_f1",
    "overlap_precision",
    "overlap_recall",
    "overlap_f1",
)

_ERROR_SUMMARY_FIELDS = (
    "model",
    "error_type",
    "language",
    "role",
    "count",
)

_PRIVATE_ERROR_FIELDS = (
    "model",
    "posting_id",
    "sentence_id",
    "role",
    "source",
    "language",
    "error_type",
    "gold_surface",
    "pred_surface",
    "tok_range",
)


@dataclass(frozen=True)
class MetricScores:
    """Precision, recall, F1, and raw confusion counts."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


def _prf(tp: int, fp: int, fn: int) -> MetricScores:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return MetricScores(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def align_gold_and_predictions(
    gold: Sequence[AnnotatedSentence],
    predicted: Sequence[AnnotatedSentence],
) -> list[tuple[AnnotatedSentence, AnnotatedSentence]]:
    """Pair gold and predicted sentences by (posting_id, sentence_id) and check tokens."""
    pred_map = {(sent.posting_id, sent.sentence_id): sent for sent in predicted}
    if len(pred_map) != len(predicted):
        raise ValueError("Predicted annotations contain duplicate (posting_id, sentence_id) keys.")

    pairs: list[tuple[AnnotatedSentence, AnnotatedSentence]] = []
    for gold_sent in gold:
        key = (gold_sent.posting_id, gold_sent.sentence_id)
        pred_sent = pred_map.get(key)
        if pred_sent is None:
            raise ValueError(f"Missing prediction for sentence {key}.")
        if len(gold_sent.tokens) != len(pred_sent.tokens):
            raise ValueError(
                f"Token length mismatch in {key}: gold has {len(gold_sent.tokens)}, "
                f"predicted has {len(pred_sent.tokens)}."
            )
        pairs.append((gold_sent, pred_sent))
    return pairs


def _match_overlapping_spans(
    gold_spans: Sequence[BioSpan],
    pred_spans: Sequence[BioSpan],
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Greedy maximum-IoU one-to-one matching between overlapping spans."""
    candidates: list[tuple[float, int, int]] = []
    for g_idx, g_span in enumerate(gold_spans):
        for p_idx, p_span in enumerate(pred_spans):
            inter_start = max(g_span.tok_start, p_span.tok_start)
            inter_end = min(g_span.tok_end, p_span.tok_end)
            if inter_end <= inter_start:
                continue
            inter = inter_end - inter_start
            g_len = g_span.tok_end - g_span.tok_start
            p_len = p_span.tok_end - p_span.tok_start
            union = g_len + p_len - inter
            iou = inter / union if union > 0 else 0.0
            candidates.append((iou, g_idx, p_idx))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched_gold: set[int] = set()
    matched_pred: set[int] = set()
    matched_pairs: list[tuple[int, int]] = []
    for _, g_idx, p_idx in candidates:
        if g_idx in matched_gold or p_idx in matched_pred:
            continue
        matched_gold.add(g_idx)
        matched_pred.add(p_idx)
        matched_pairs.append((g_idx, p_idx))
    return matched_pairs, matched_gold, matched_pred


def compute_span_metrics(
    pairs: Sequence[tuple[AnnotatedSentence, AnnotatedSentence]],
) -> tuple[MetricScores, MetricScores]:
    """Return (exact_span_metrics, overlap_span_metrics) across paired sentences."""
    exact_tp = exact_fp = exact_fn = 0
    overlap_tp = overlap_fp = overlap_fn = 0

    for gold_sent, pred_sent in pairs:
        gold_spans = gold_sent.spans()
        pred_spans = pred_sent.spans()

        gold_coords = {(span.tok_start, span.tok_end) for span in gold_spans}
        pred_coords = {(span.tok_start, span.tok_end) for span in pred_spans}
        tp_here = len(gold_coords & pred_coords)
        exact_tp += tp_here
        exact_fp += len(pred_coords) - tp_here
        exact_fn += len(gold_coords) - tp_here

        matched, _, _ = _match_overlapping_spans(gold_spans, pred_spans)
        ov_tp = len(matched)
        overlap_tp += ov_tp
        overlap_fp += len(pred_spans) - ov_tp
        overlap_fn += len(gold_spans) - ov_tp

    return (
        _prf(exact_tp, exact_fp, exact_fn),
        _prf(overlap_tp, overlap_fp, overlap_fn),
    )


def compute_canonical_posting_metrics(
    pairs: Sequence[tuple[AnnotatedSentence, AnnotatedSentence]],
    normalizer: SkillNormalizer | None,
) -> tuple[float, float]:
    """Compute posting-level canonical micro-F1 and macro-F1 when dictionary is supplied."""
    if normalizer is None:
        return 0.0, 0.0

    gold_by_posting: dict[str, set[str]] = defaultdict(set)
    pred_by_posting: dict[str, set[str]] = defaultdict(set)
    all_skills: set[str] = set()

    for gold_sent, pred_sent in pairs:
        for span in gold_sent.spans():
            resolved = normalizer.resolve(span.surface)
            if resolved is not None:
                gold_by_posting[gold_sent.posting_id].add(resolved[0])
                all_skills.add(resolved[0])
        for span in pred_sent.spans():
            resolved = normalizer.resolve(span.surface)
            if resolved is not None:
                pred_by_posting[pred_sent.posting_id].add(resolved[0])
                all_skills.add(resolved[0])

    posting_ids = sorted({gold_sent.posting_id for gold_sent, _ in pairs})
    micro_tp = micro_fp = micro_fn = 0
    for pid in posting_ids:
        g_set = gold_by_posting[pid]
        p_set = pred_by_posting[pid]
        tp = len(g_set & p_set)
        micro_tp += tp
        micro_fp += len(p_set) - tp
        micro_fn += len(g_set) - tp
    micro_f1 = _prf(micro_tp, micro_fp, micro_fn).f1

    per_skill_f1: list[float] = []
    for skill in sorted(all_skills):
        tp = fp = fn = 0
        for pid in posting_ids:
            in_gold = skill in gold_by_posting[pid]
            in_pred = skill in pred_by_posting[pid]
            if in_gold and in_pred:
                tp += 1
            elif in_pred and not in_gold:
                fp += 1
            elif in_gold and not in_pred:
                fn += 1
        if tp + fn > 0:
            per_skill_f1.append(_prf(tp, fp, fn).f1)
    macro_f1 = sum(per_skill_f1) / len(per_skill_f1) if per_skill_f1 else 0.0
    return micro_f1, macro_f1


def _fbeta(precision: float, recall: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    return (1 + b2) * precision * recall / denom if denom > 0 else 0.0


def _ranks(values: Sequence[float]) -> list[float]:
    """Average ranks (1-based) with ties handled."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else 0.0


def compute_extra_metrics(
    pairs: Sequence[tuple[AnnotatedSentence, AnnotatedSentence]],
    exact: MetricScores,
    overlap: MetricScores,
    normalizer: SkillNormalizer | None,
) -> dict[str, float]:
    """Metrics beyond F1.

    - exact_jaccard: TP / (TP + FP + FN) (critical success index), punishes both error types.
    - exact_f0_5 / exact_f2: precision-weighted / recall-weighted F-beta.
    - exact_miss_rate (FNR) and exact_false_discovery_rate (FDR = 1 - precision).
    - pred_gold_ratio: predicted / gold span count (>1 over-extracts, <1 under-extracts).
    - boundary_error_rate: share of overlap-matched pairs whose boundaries differ.
    - mean_matched_iou: mean token IoU over overlap-matched pairs (boundary quality).
    - token_accuracy / token_kappa: token-level B/I-vs-O agreement and Cohen's kappa.
    - prevalence_spearman / prevalence_mae: agreement between gold and predicted
      per-skill posting prevalence (what RQ1 actually consumes); needs a normalizer.
    """
    tp, fp, fn = exact.tp, exact.fp, exact.fn
    jaccard = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    miss_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    gold_n, pred_n = tp + fn, tp + fp
    ratio = pred_n / gold_n if gold_n > 0 else 0.0
    boundary_rate = (
        (overlap.tp - tp) / overlap.tp if overlap.tp > 0 else 0.0
    )

    ious: list[float] = []
    tok_tp = tok_tn = tok_fp = tok_fn = 0
    for gold_sent, pred_sent in pairs:
        gold_spans, pred_spans = gold_sent.spans(), pred_sent.spans()
        matched, _, _ = _match_overlapping_spans(gold_spans, pred_spans)
        for g_idx, p_idx in matched:
            g, p = gold_spans[g_idx], pred_spans[p_idx]
            inter = min(g.tok_end, p.tok_end) - max(g.tok_start, p.tok_start)
            union = (g.tok_end - g.tok_start) + (p.tok_end - p.tok_start) - inter
            ious.append(inter / union if union > 0 else 0.0)
        for g_tag, p_tag in zip(gold_sent.tags, pred_sent.tags, strict=True):
            g_in, p_in = g_tag != "O", p_tag != "O"
            if g_in and p_in:
                tok_tp += 1
            elif g_in:
                tok_fn += 1
            elif p_in:
                tok_fp += 1
            else:
                tok_tn += 1
    total = tok_tp + tok_tn + tok_fp + tok_fn
    accuracy = (tok_tp + tok_tn) / total if total else 0.0
    expected = (
        ((tok_tp + tok_fn) * (tok_tp + tok_fp) + (tok_tn + tok_fp) * (tok_tn + tok_fn)) / total**2
        if total
        else 0.0
    )
    kappa = (accuracy - expected) / (1 - expected) if expected < 1 else 0.0

    spearman = mae = 0.0
    if normalizer is not None:
        gold_post: dict[str, set[str]] = defaultdict(set)
        pred_post: dict[str, set[str]] = defaultdict(set)
        posting_ids: set[str] = set()
        for gold_sent, pred_sent in pairs:
            posting_ids.add(gold_sent.posting_id)
            for span in gold_sent.spans():
                res = normalizer.resolve(span.surface)
                if res is not None:
                    gold_post[gold_sent.posting_id].add(res[0])
            for span in pred_sent.spans():
                res = normalizer.resolve(span.surface)
                if res is not None:
                    pred_post[pred_sent.posting_id].add(res[0])
        n = len(posting_ids)
        skills = sorted(
            {s for v in gold_post.values() for s in v} | {s for v in pred_post.values() for s in v}
        )
        if n and skills:
            g_prev = [sum(s in gold_post[p] for p in posting_ids) / n for s in skills]
            p_prev = [sum(s in pred_post[p] for p in posting_ids) / n for s in skills]
            spearman = _spearman(g_prev, p_prev)
            mae = sum(abs(a - b) for a, b in zip(g_prev, p_prev, strict=True)) / len(skills)

    return {
        "exact_jaccard": jaccard,
        "exact_f0_5": _fbeta(exact.precision, exact.recall, 0.5),
        "exact_f2": _fbeta(exact.precision, exact.recall, 2.0),
        "exact_miss_rate": miss_rate,
        "exact_false_discovery_rate": 1 - exact.precision if pred_n > 0 else 0.0,
        "pred_gold_ratio": ratio,
        "boundary_error_rate": boundary_rate,
        "mean_matched_iou": sum(ious) / len(ious) if ious else 0.0,
        "token_accuracy": accuracy,
        "token_kappa": kappa,
        "prevalence_spearman": spearman,
        "prevalence_mae": mae,
    }


def compute_unseen_surface_recall(
    pairs: Sequence[tuple[AnnotatedSentence, AnnotatedSentence]],
    normalizer: SkillNormalizer | None,
) -> tuple[int, float]:
    """Measure exact-span recall on gold spans absent from the M1 skill dictionary."""
    if normalizer is None:
        return 0, 0.0
    total_unseen = 0
    recovered = 0
    for gold_sent, pred_sent in pairs:
        pred_coords = {(span.tok_start, span.tok_end) for span in pred_sent.spans()}
        for span in gold_sent.spans():
            if not normalizer.contains(span.surface):
                total_unseen += 1
                if (span.tok_start, span.tok_end) in pred_coords:
                    recovered += 1
    recall = recovered / total_unseen if total_unseen > 0 else 0.0
    return total_unseen, recall


def analyze_errors(
    model_name: str,
    pairs: Sequence[tuple[AnnotatedSentence, AnnotatedSentence]],
    normalizer: SkillNormalizer | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Categorize span-level discrepancies into aggregate counts and private rows."""
    counts: Counter[tuple[str, str, str]] = Counter()
    detailed: list[dict[str, object]] = []

    for gold_sent, pred_sent in pairs:
        gold_spans = gold_sent.spans()
        pred_spans = pred_sent.spans()
        matched_pairs, matched_gold, matched_pred = _match_overlapping_spans(
            gold_spans, pred_spans
        )

        for g_idx, p_idx in matched_pairs:
            g_span = gold_spans[g_idx]
            p_span = pred_spans[p_idx]
            if (g_span.tok_start, g_span.tok_end) == (p_span.tok_start, p_span.tok_end):
                continue
            err_type = "boundary_error"
            counts[(err_type, gold_sent.language, gold_sent.role)] += 1
            detailed.append({
                "model": model_name,
                "posting_id": gold_sent.posting_id,
                "sentence_id": gold_sent.sentence_id,
                "role": gold_sent.role,
                "source": gold_sent.source,
                "language": gold_sent.language,
                "error_type": err_type,
                "gold_surface": g_span.surface,
                "pred_surface": p_span.surface,
                "tok_range": (
                    f"gold[{g_span.tok_start}:{g_span.tok_end}]"
                    f"!=pred[{p_span.tok_start}:{p_span.tok_end}]"
                ),
            })

        for g_idx, g_span in enumerate(gold_spans):
            if g_idx in matched_gold:
                continue
            in_dict = normalizer.contains(g_span.surface) if normalizer is not None else False
            err_type = "fn_known_alias" if in_dict else "fn_unseen_surface"
            counts[(err_type, gold_sent.language, gold_sent.role)] += 1
            detailed.append({
                "model": model_name,
                "posting_id": gold_sent.posting_id,
                "sentence_id": gold_sent.sentence_id,
                "role": gold_sent.role,
                "source": gold_sent.source,
                "language": gold_sent.language,
                "error_type": err_type,
                "gold_surface": g_span.surface,
                "pred_surface": "",
                "tok_range": f"gold[{g_span.tok_start}:{g_span.tok_end}]",
            })

        for p_idx, p_span in enumerate(pred_spans):
            if p_idx in matched_pred:
                continue
            stripped = p_span.surface.strip()
            is_short_or_acronym = len(stripped) <= 2 or (
                stripped.isupper() and len(stripped) <= 4
            )
            err_type = "fp_short_or_ambiguous" if is_short_or_acronym else "fp_other"
            counts[(err_type, gold_sent.language, gold_sent.role)] += 1
            detailed.append({
                "model": model_name,
                "posting_id": gold_sent.posting_id,
                "sentence_id": gold_sent.sentence_id,
                "role": gold_sent.role,
                "source": gold_sent.source,
                "language": gold_sent.language,
                "error_type": err_type,
                "gold_surface": "",
                "pred_surface": p_span.surface,
                "tok_range": f"pred[{p_span.tok_start}:{p_span.tok_end}]",
            })

    summary = [
        {
            "model": model_name,
            "error_type": err_type,
            "language": language,
            "role": role,
            "count": count,
        }
        for (err_type, language, role), count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    return summary, detailed


def evaluate_predictions(
    model_name: str,
    gold: Sequence[AnnotatedSentence],
    predicted: Sequence[AnnotatedSentence],
    *,
    normalizer: SkillNormalizer | None = None,
    min_support_spans: int = 20,
    paradigm: str = "unspecified",
) -> tuple[
    dict[str, object],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Evaluate one model's BIO predictions against gold annotations."""
    pairs = align_gold_and_predictions(gold, predicted)
    exact, overlap = compute_span_metrics(pairs)
    canon_micro, canon_macro = compute_canonical_posting_metrics(pairs, normalizer)
    unseen_count, unseen_recall = compute_unseen_surface_recall(pairs, normalizer)

    gold_span_count = sum(len(g.spans()) for g, _ in pairs)
    pred_span_count = sum(len(p.spans()) for _, p in pairs)
    posting_count = len({g.posting_id for g, _ in pairs})

    summary_row: dict[str, object] = {
        "model": model_name,
        "paradigm": paradigm,
        "postings": posting_count,
        "sentences": len(pairs),
        "gold_spans": gold_span_count,
        "pred_spans": pred_span_count,
        "exact_tp": exact.tp,
        "exact_fp": exact.fp,
        "exact_fn": exact.fn,
        "exact_precision": f"{exact.precision:.6f}",
        "exact_recall": f"{exact.recall:.6f}",
        "exact_f1": f"{exact.f1:.6f}",
        "overlap_tp": overlap.tp,
        "overlap_fp": overlap.fp,
        "overlap_fn": overlap.fn,
        "overlap_precision": f"{overlap.precision:.6f}",
        "overlap_recall": f"{overlap.recall:.6f}",
        "overlap_f1": f"{overlap.f1:.6f}",
        "canonical_micro_f1": f"{canon_micro:.6f}",
        "canonical_macro_f1": f"{canon_macro:.6f}",
        "unseen_surface_gold": unseen_count,
        "unseen_surface_recall": f"{unseen_recall:.6f}",
    }
    for key, value in compute_extra_metrics(pairs, exact, overlap, normalizer).items():
        summary_row[key] = f"{value:.6f}"

    grouped: dict[
        tuple[str, str], list[tuple[AnnotatedSentence, AnnotatedSentence]]
    ] = defaultdict(list)
    for pair in pairs:
        gold_sent = pair[0]
        grouped[("all", "all")].append(pair)
        grouped[("role", gold_sent.role)].append(pair)
        grouped[("source", gold_sent.source)].append(pair)
        grouped[("language", gold_sent.language)].append(pair)

    breakdown_rows: list[dict[str, object]] = []
    for (g_type, g_val), sub_pairs in sorted(grouped.items()):
        sub_exact, sub_overlap = compute_span_metrics(sub_pairs)
        sub_gold_spans = sum(len(g.spans()) for g, _ in sub_pairs)
        sub_pred_spans = sum(len(p.spans()) for _, p in sub_pairs)
        breakdown_rows.append({
            "model": model_name,
            "group_type": g_type,
            "group_value": g_val,
            "postings": len({g.posting_id for g, _ in sub_pairs}),
            "sentences": len(sub_pairs),
            "gold_spans": sub_gold_spans,
            "pred_spans": sub_pred_spans,
            "sufficient_support": "yes" if sub_gold_spans >= min_support_spans else "no",
            "exact_precision": f"{sub_exact.precision:.6f}",
            "exact_recall": f"{sub_exact.recall:.6f}",
            "exact_f1": f"{sub_exact.f1:.6f}",
            "overlap_precision": f"{sub_overlap.precision:.6f}",
            "overlap_recall": f"{sub_overlap.recall:.6f}",
            "overlap_f1": f"{sub_overlap.f1:.6f}",
        })

    error_summary, error_details = analyze_errors(model_name, pairs, normalizer)
    return summary_row, breakdown_rows, error_summary, error_details


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _parse_named_prediction(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
        return name.strip(), Path(raw_path.strip())
    path = Path(spec.strip())
    return path.stem, path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="held-out gold annotations (.jsonl or .conll)",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        help="skill dictionary CSV; runs M1 baseline and enables canonical/error breakdowns",
    )
    parser.add_argument(
        "--pred",
        action="append",
        default=[],
        help="named model prediction file as NAME=PATH (repeatable, e.g. M2_phobert=preds.jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for aggregate evaluation CSV tables",
    )
    parser.add_argument(
        "--private-error-spans",
        type=Path,
        help="optional private CSV path for span-level error inspection (keep under data/)",
    )
    parser.add_argument(
        "--min-support",
        type=int,
        default=20,
        help="minimum gold spans required to mark a breakdown group as sufficient_support=yes",
    )
    args = parser.parse_args()

    gold = load_annotations(args.gold)
    normalizer: SkillNormalizer | None = None
    runs: list[tuple[str, str, list[AnnotatedSentence]]] = []

    if args.dictionary is not None:
        entries = read_dictionary(args.dictionary)
        matcher = SkillMatcher(entries)
        normalizer = SkillNormalizer(entries)
        runs.append(("M1_dictionary", "rule_based", predict_m1_on_sentences(gold, matcher)))

    for spec in args.pred:
        name, pred_path = _parse_named_prediction(spec)
        loaded_preds = load_annotations(pred_path)
        inferred_paradigm = (
            "zero_shot"
            if any(s.annotation_status == "predicted_zero_shot" for s in loaded_preds)
            else "supervised"
        )
        runs.append((name, inferred_paradigm, loaded_preds))

    if not runs:
        raise SystemExit("Provide --dictionary and/or at least one --pred NAME=PATH to evaluate.")

    summaries: list[dict[str, object]] = []
    breakdowns: list[dict[str, object]] = []
    error_summaries: list[dict[str, object]] = []
    private_errors: list[dict[str, object]] = []

    for model_name, paradigm, preds in runs:
        summary_row, breakdown_rows, err_sum, err_det = evaluate_predictions(
            model_name,
            gold,
            preds,
            normalizer=normalizer,
            min_support_spans=args.min_support,
            paradigm=paradigm,
        )
        summaries.append(summary_row)
        breakdowns.extend(breakdown_rows)
        error_summaries.extend(err_sum)
        private_errors.extend(err_det)

    _write_csv(args.output_dir / "eval_summary.csv", _SUMMARY_FIELDS, summaries)
    _write_csv(args.output_dir / "eval_breakdowns.csv", _BREAKDOWN_FIELDS, breakdowns)
    _write_csv(args.output_dir / "error_summary.csv", _ERROR_SUMMARY_FIELDS, error_summaries)
    if args.private_error_spans is not None:
        _write_csv(args.private_error_spans, _PRIVATE_ERROR_FIELDS, private_errors)

    for row in summaries:
        print(
            f"{row['model']}: exact P={float(str(row['exact_precision'])):.3f} "
            f"R={float(str(row['exact_recall'])):.3f} "
            f"F1={float(str(row['exact_f1'])):.3f} | "
            f"overlap F1={float(str(row['overlap_f1'])):.3f} | "
            f"Jaccard={float(str(row['exact_jaccard'])):.3f} "
            f"F2={float(str(row['exact_f2'])):.3f} "
            f"kappa={float(str(row['token_kappa'])):.3f} "
            f"IoU={float(str(row['mean_matched_iou'])):.3f} "
            f"prev-rho={float(str(row['prevalence_spearman'])):.3f}"
        )


if __name__ == "__main__":
    main()
