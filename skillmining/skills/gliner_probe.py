"""M5 GLiNER zero-shot span-based NER probe for skill extraction.

Implements the read-only zero-shot probe described in Section 5.5 of the
proposal (NAACL 2024 GLiNER). Scores candidate spans against natural-language
labels (default: ``["skill"]``) without any supervised BIO training data, maps
non-overlapping spans above a confidence threshold onto sentence tokens, and
tags outputs with ``paradigm="zero_shot"`` so zero-shot scores are kept distinct
from supervised models.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .bio import (
    OUTSIDE,
    AnnotatedSentence,
    TokenOffset,
    detect_language,
    load_annotations,
    spans_to_bio,
    split_sentences_with_offsets,
    tokenize_with_offsets,
    write_bio_jsonl,
)
from .dictionary import SkillNormalizer, normalize_alias_key, read_dictionary
from .eval import evaluate_predictions
from .phobert import _import_torch, _resolve_device

DEFAULT_GLINER_MODEL = "urchade/gliner_multi-v2.1"
SpanPredictor = Callable[[str, Sequence[str], float, bool], Sequence[dict[str, Any]]]


@dataclass
class GlinerConfig:
    """Configuration for the read-only zero-shot GLiNER skill probe."""

    model_name: str = DEFAULT_GLINER_MODEL
    labels: tuple[str, ...] = ("skill",)
    threshold: float = 0.50
    flat_ner: bool = True
    device: str = "auto"

    def validate(self) -> None:
        if not self.labels or any(not lbl.strip() for lbl in self.labels):
            raise ValueError("At least one non-empty entity label is required.")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be in [0.0, 1.0].")


def _load_gliner_predictor(config: GlinerConfig) -> SpanPredictor:
    _import_torch()
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise RuntimeError(
            "Zero-shot GLiNER probe requires the 'gliner' package. "
            "Install with: pip install -e '.[zeroshot]'"
        ) from exc

    device = _resolve_device(config.device)
    model = GLiNER.from_pretrained(config.model_name)
    model = model.to(device)
    model.eval()

    def _predict(
        text: str,
        labels: Sequence[str],
        threshold: float,
        flat_ner: bool,
    ) -> Sequence[dict[str, Any]]:
        if not text.strip():
            return ()
        return model.predict_entities(
            text,
            list(labels),
            threshold=threshold,
            flat_ner=flat_ner,
        )

    return _predict


def select_non_overlapping_char_spans(
    raw_entities: Sequence[dict[str, Any]],
    *,
    threshold: float = 0.50,
) -> list[tuple[int, int, float]]:
    """Select highest-scoring non-overlapping [start, end) spans above threshold."""
    candidates: list[tuple[float, int, int]] = []
    for item in raw_entities:
        score = float(item.get("score", 1.0))
        if score < threshold:
            continue
        start = int(item["start"])
        end = int(item["end"])
        if end <= start:
            continue
        candidates.append((score, start, end))

    # Highest score first; tie-break by longer span, then earlier start.
    candidates.sort(key=lambda row: (-row[0], -(row[2] - row[1]), row[1]))
    chosen: list[tuple[int, int, float]] = []
    for score, start, end in candidates:
        if any(not (end <= c_start or start >= c_end) for c_start, c_end, _ in chosen):
            continue
        chosen.append((start, end, score))
    chosen.sort(key=lambda row: (row[0], row[1]))
    return chosen


def predict_sentences_with_gliner(
    sentences: Sequence[AnnotatedSentence],
    config: GlinerConfig,
    *,
    predictor: SpanPredictor | None = None,
) -> list[AnnotatedSentence]:
    """Run zero-shot GLiNER entity prediction and project spans onto BIO tokens."""
    config.validate()
    run_fn = predictor or _load_gliner_predictor(config)
    predictions: list[AnnotatedSentence] = []

    for sent in sentences:
        raw_entities = run_fn(
            sent.text,
            config.labels,
            config.threshold,
            config.flat_ner,
        )
        selected = select_non_overlapping_char_spans(
            raw_entities, threshold=config.threshold
        )
        toks = [
            TokenOffset(tok, start, end)
            for tok, (start, end) in zip(sent.tokens, sent.offsets, strict=True)
        ]
        tags = spans_to_bio(toks, [(start, end) for start, end, _ in selected])
        predictions.append(
            AnnotatedSentence(
                posting_id=sent.posting_id,
                sentence_id=sent.sentence_id,
                text=sent.text,
                tokens=sent.tokens,
                offsets=sent.offsets,
                tags=tuple(tags),
                source=sent.source,
                role=sent.role,
                language=sent.language,
                annotation_status="predicted_zero_shot",
            )
        )
    return predictions


def extract_postings_with_gliner(
    postings_csv: Path,
    output_dir: Path,
    config: GlinerConfig,
    *,
    dictionary_csv: Path | None = None,
    roles_csv: Path | None = None,
    include_unmapped: bool = False,
    predictor: SpanPredictor | None = None,
) -> tuple[int, int, int]:
    """Run zero-shot GLiNER across postings.csv and export canonical mentions."""
    config.validate()
    run_fn = predictor or _load_gliner_predictor(config)
    normalizer = (
        SkillNormalizer(read_dictionary(dictionary_csv))
        if dictionary_csv is not None
        else None
    )

    roles: dict[str, str] = {}
    if roles_csv is not None:
        with roles_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                pid = (row.get("posting_id") or "").strip()
                role = (row.get("role") or "").strip()
                if pid and role:
                    roles[pid] = role

    sentences: list[AnnotatedSentence] = []
    base_offsets: list[int] = []
    seen_postings: set[str] = set()
    with postings_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pid = (row.get("posting_id") or "").strip()
            if not pid:
                continue
            if pid in seen_postings:
                raise ValueError(f"Duplicate posting_id {pid!r}.")
            seen_postings.add(pid)
            source = (row.get("source") or "unknown").strip() or "unknown"
            role = roles.get(pid, "unlabeled")
            text = (row.get("description") or "").strip() or (row.get("job_text") or "").strip()
            for s_idx, (sent_text, sent_start, _) in enumerate(
                split_sentences_with_offsets(text)
            ):
                toks = tokenize_with_offsets(sent_text, segment_vi_compounds=False)
                if not toks:
                    continue
                sentences.append(
                    AnnotatedSentence(
                        posting_id=pid,
                        sentence_id=f"{pid}#s{s_idx}",
                        text=sent_text,
                        tokens=tuple(t.text for t in toks),
                        offsets=tuple((t.start, t.end) for t in toks),
                        tags=tuple([OUTSIDE] * len(toks)),
                        source=source,
                        role=role,
                        language=detect_language(sent_text),
                        annotation_status="unannotated",
                    )
                )
                base_offsets.append(sent_start)

    predicted = predict_sentences_with_gliner(sentences, config, predictor=run_fn)
    mentions: list[dict[str, object]] = []
    unmapped_count = 0
    unmapped_postings: dict[str, set[str]] = defaultdict(set)
    unmapped_freq: Counter[str] = Counter()
    unmapped_examples: dict[str, str] = {}

    for sent, base_start in zip(predicted, base_offsets, strict=True):
        for span in sent.spans():
            c_start = base_start + span.char_start
            c_end = base_start + span.char_end
            resolved = normalizer.resolve(span.surface) if normalizer is not None else None
            if resolved is not None:
                canonical, category, _ = resolved
                mentions.append({
                    "posting_id": sent.posting_id,
                    "source": sent.source,
                    "role": sent.role,
                    "canonical": canonical,
                    "alias": span.surface,
                    "category": category,
                    "start": c_start,
                    "end": c_end,
                })
            else:
                key = normalize_alias_key(span.surface)
                if not key:
                    continue
                unmapped_count += 1
                unmapped_freq[key] += 1
                unmapped_postings[key].add(sent.posting_id)
                unmapped_examples.setdefault(key, span.surface)
                if include_unmapped:
                    mentions.append({
                        "posting_id": sent.posting_id,
                        "source": sent.source,
                        "role": sent.role,
                        "canonical": f"UNMAPPED:{key}",
                        "alias": span.surface,
                        "category": "unmapped",
                        "start": c_start,
                        "end": c_end,
                    })

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "skill_mentions.csv").open("w", encoding="utf-8-sig", newline="") as out_f:
        writer = csv.DictWriter(
            out_f,
            fieldnames=(
                "posting_id", "source", "role", "canonical",
                "alias", "category", "start", "end",
            ),
        )
        writer.writeheader()
        writer.writerows(mentions)

    unmapped_rows = [
        {
            "normalized_surface": k,
            "example_surface": unmapped_examples[k],
            "posting_count": len(unmapped_postings[k]),
            "mention_count": cnt,
        }
        for k, cnt in sorted(
            unmapped_freq.items(),
            key=lambda item: (-len(unmapped_postings[item[0]]), -item[1], item[0]),
        )
    ]
    with (output_dir / "unmapped_skill_candidates.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as out_f:
        writer = csv.DictWriter(
            out_f,
            fieldnames=(
                "normalized_surface", "example_surface", "posting_count", "mention_count"
            ),
        )
        writer.writeheader()
        writer.writerows(unmapped_rows)

    return len(seen_postings), len(mentions), unmapped_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("predict", help="run zero-shot GLiNER on sentences or postings")
    pr.add_argument("--model-name", default=DEFAULT_GLINER_MODEL)
    pr.add_argument("--label", action="append", dest="labels", help="entity prompt label")
    pr.add_argument("--threshold", type=float, default=0.50)
    pr.add_argument("--device", default="auto")
    pr.add_argument("--input", type=Path)
    pr.add_argument("--output", type=Path)
    pr.add_argument("--postings", type=Path)
    pr.add_argument("--dictionary", type=Path)
    pr.add_argument("--roles", type=Path)
    pr.add_argument("--output-dir", type=Path)
    pr.add_argument("--include-unmapped", action="store_true")

    ev = sub.add_parser("evaluate", help="evaluate zero-shot GLiNER on a gold split")
    ev.add_argument("--gold", type=Path, required=True)
    ev.add_argument("--dictionary", type=Path)
    ev.add_argument("--model-name", default=DEFAULT_GLINER_MODEL)
    ev.add_argument("--label", action="append", dest="labels")
    ev.add_argument("--threshold", type=float, default=0.50)
    ev.add_argument("--device", default="auto")
    ev.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()
    labels = tuple(args.labels) if args.labels else ("skill",)
    cfg = GlinerConfig(
        model_name=args.model_name,
        labels=labels,
        threshold=args.threshold,
        device=args.device,
    )

    if args.command == "predict":
        if args.input is not None:
            if args.output is None:
                raise SystemExit("--output is required with --input.")
            preds = predict_sentences_with_gliner(load_annotations(args.input), cfg)
            write_bio_jsonl(args.output, preds)
            print(f"Wrote {len(preds):,} zero-shot GLiNER predictions to {args.output.resolve()}")
        elif args.postings is not None:
            if args.output_dir is None:
                raise SystemExit("--output-dir is required with --postings.")
            postings, mapped, unmapped = extract_postings_with_gliner(
                args.postings,
                args.output_dir,
                cfg,
                dictionary_csv=args.dictionary,
                roles_csv=args.roles,
                include_unmapped=args.include_unmapped,
            )
            print(
                f"Zero-shot GLiNER processed {postings:,} postings: "
                f"{mapped:,} mentions, {unmapped:,} unmapped occurrences."
            )
        else:
            raise SystemExit("Provide --input or --postings.")
    else:
        gold = load_annotations(args.gold)
        preds = predict_sentences_with_gliner(gold, cfg)
        normalizer = (
            SkillNormalizer(read_dictionary(args.dictionary))
            if args.dictionary is not None
            else None
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_bio_jsonl(args.output_dir / "gliner_predictions.jsonl", preds)
        summary, _, _, _ = evaluate_predictions(
            "M5_GLiNER_zeroshot",
            gold,
            preds,
            normalizer=normalizer,
        )
        manifest = {
            "model": "M5_GLiNER_zeroshot",
            "paradigm": "zero_shot",
            "config": asdict(cfg),
            "summary": summary,
        }
        (args.output_dir / "gliner_probe_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"M5_GLiNER_zeroshot (zero_shot): "
            f"exact P={float(str(summary['exact_precision'])):.3f} "
            f"R={float(str(summary['exact_recall'])):.3f} "
            f"F1={float(str(summary['exact_f1'])):.3f}"
        )


if __name__ == "__main__":
    main()
