"""Statistical Linear-Chain CRF sequence labeler for BIO skill extraction.

Implements the feature-based Conditional Random Field baseline from the project
proposal using exact log-space Forward-Backward marginal inference, sparse AdamW
optimization with L2 regularization, and constrained Viterbi decoding. Runs on
the Python standard library alone with zero compiled C++ dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .bio import (
    BEGIN_SKILL,
    BIO_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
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
from .dictionary import (
    SkillMatcher,
    SkillNormalizer,
    normalize_alias_key,
    read_dictionary,
)
from .eval import align_gold_and_predictions, compute_span_metrics, evaluate_predictions
from .phobert import verify_disjoint_postings, verify_gold_annotations

_NEG_INF = -1e18
_ALLOWED_START = (LABEL_TO_ID[OUTSIDE], LABEL_TO_ID[BEGIN_SKILL])
_ALLOWED_TRANSITIONS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
    (1, 2),
    (2, 0),
    (2, 1),
    (2, 2),
)
_ALLOWED_NEXT: dict[int, tuple[int, ...]] = {
    0: (0, 1),
    1: (0, 1, 2),
    2: (0, 1, 2),
}
_ALLOWED_PREV: dict[int, tuple[int, ...]] = {
    0: (0, 1, 2),
    1: (0, 1, 2),
    2: (1, 2),
}


@dataclass
class CrfConfig:
    """Hyperparameters for the statistical Linear-Chain CRF baseline."""

    epochs: int = 18
    batch_size: int = 16
    learning_rate: float = 0.05
    weight_decay: float = 1e-4
    min_feature_freq: int = 1
    use_dict_features: bool = False
    segment_vi_compounds: bool = True
    patience: int = 4
    seed: int = 42

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if self.min_feature_freq < 1:
            raise ValueError("min_feature_freq must be >= 1.")


def _strip_accents(value: str) -> str:
    folded = unicodedata.normalize("NFD", value.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")


def _word_shape(token: str) -> str:
    chars: list[str] = []
    for ch in token:
        if ch.isupper():
            chars.append("A")
        elif ch.islower():
            chars.append("a")
        elif ch.isdigit():
            chars.append("0")
        else:
            chars.append(ch)
    # Collapse runs of identical shape symbols ("Aaaaa" -> "Aa").
    collapsed: list[str] = []
    for symbol in chars:
        if not collapsed or collapsed[-1] != symbol:
            collapsed.append(symbol)
    return "".join(collapsed[:8])


def extract_sentence_features(
    tokens: Sequence[str],
    *,
    dict_tags: Sequence[str] | None = None,
) -> list[list[str]]:
    """Extract orthographic, affix, shape, and context-window features per token."""
    total = len(tokens)
    lowers = [tok.lower() for tok in tokens]
    plains = [_strip_accents(low) for low in lowers]
    shapes = [_word_shape(tok) for tok in tokens]
    all_features: list[list[str]] = []

    for idx, tok in enumerate(tokens):
        low = lowers[idx]
        plain = plains[idx]
        feats = [
            "bias",
            f"w0={low}",
            f"p0={plain}",
            f"shape0={shapes[idx]}",
        ]
        if len(low) >= 2:
            feats.append(f"pref2={low[:2]}")
            feats.append(f"suf2={low[-2:]}")
        if len(low) >= 3:
            feats.append(f"pref3={low[:3]}")
            feats.append(f"suf3={low[-3:]}")
        if len(low) >= 4:
            feats.append(f"suf4={low[-4:]}")

        if tok.isupper() and any(ch.isalpha() for ch in tok):
            feats.append("is_upper")
        if tok[:1].isupper() and tok[1:].islower():
            feats.append("is_title")
        if any(ch.isupper() for ch in tok[1:]):
            feats.append("has_inner_upper")
        if any(ch.isdigit() for ch in tok):
            feats.append("has_digit")
        if "+" in tok or "#" in tok:
            feats.append("has_plus_or_sharp")
        if "." in tok and len(tok) > 1:
            feats.append("has_dot")
        if "/" in tok and len(tok) > 1:
            feats.append("has_slash")
        if "_" in tok:
            feats.append("is_vi_compound")
        if plain != low:
            feats.append("has_vi_diacritic")

        if idx == 0:
            feats.append("BOS")
        else:
            feats.append(f"w-1={lowers[idx - 1]}")
            feats.append(f"shape-1={shapes[idx - 1]}")
            feats.append(f"bi-1={lowers[idx - 1]}|{low}")
        if idx >= 2:
            feats.append(f"w-2={lowers[idx - 2]}")

        if idx == total - 1:
            feats.append("EOS")
        else:
            feats.append(f"w+1={lowers[idx + 1]}")
            feats.append(f"shape+1={shapes[idx + 1]}")
            feats.append(f"bi+1={low}|{lowers[idx + 1]}")
        if idx + 2 < total:
            feats.append(f"w+2={lowers[idx + 2]}")

        if dict_tags is not None and idx < len(dict_tags):
            feats.append(f"dict={dict_tags[idx]}")

        all_features.append(feats)
    return all_features


def _logsumexp(values: Sequence[float]) -> float:
    peak = max(values)
    if peak <= _NEG_INF / 2:
        return _NEG_INF
    return peak + math.log(sum(math.exp(val - peak) for val in values))


class LinearChainCRF:
    """Sparse feature-based 3-state BIO Linear-Chain Conditional Random Field."""

    def __init__(self, feature_to_id: dict[str, int]) -> None:
        self.feature_to_id = dict(feature_to_id)
        num_feats = len(self.feature_to_id)
        self.weights: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(num_feats)]
        self.start_scores: list[float] = [0.0, 0.0, _NEG_INF]
        self.end_scores: list[float] = [0.0, 0.0, 0.0]
        self.transitions: list[list[float]] = [
            [0.0, 0.0, _NEG_INF],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]

    def encode_features(self, token_features: Sequence[Sequence[str]]) -> list[list[int]]:
        fmap = self.feature_to_id
        return [
            [fmap[name] for name in feats if name in fmap]
            for feats in token_features
        ]

    def _emissions(self, feat_ids_seq: Sequence[Sequence[int]]) -> list[list[float]]:
        weights = self.weights
        emissions: list[list[float]] = []
        for feat_ids in feat_ids_seq:
            s0 = s1 = s2 = 0.0
            for fid in feat_ids:
                row = weights[fid]
                s0 += row[0]
                s1 += row[1]
                s2 += row[2]
            emissions.append([s0, s1, s2])
        return emissions

    def loss_and_gradients(
        self,
        feat_ids_seq: Sequence[Sequence[int]],
        gold_ids: Sequence[int],
        grad_weights: dict[int, list[float]],
        grad_start: list[float],
        grad_end: list[float],
        grad_trans: list[list[float]],
    ) -> float:
        """Accumulate exact NLL gradients for one sentence and return its NLL."""
        length = len(feat_ids_seq)
        if length == 0:
            return 0.0

        emissions = self._emissions(feat_ids_seq)
        trans = self.transitions

        # Forward pass
        alpha = [[_NEG_INF, _NEG_INF, _NEG_INF] for _ in range(length)]
        for state in _ALLOWED_START:
            alpha[0][state] = self.start_scores[state] + emissions[0][state]
        for pos in range(1, length):
            emit_t = emissions[pos]
            prev_a = alpha[pos - 1]
            for state in (0, 1, 2):
                alpha[pos][state] = emit_t[state] + _logsumexp([
                    prev_a[prev] + trans[prev][state]
                    for prev in _ALLOWED_PREV[state]
                ])
        log_z = _logsumexp([
            alpha[length - 1][state] + self.end_scores[state]
            for state in (0, 1, 2)
        ])

        # Backward pass
        beta = [[_NEG_INF, _NEG_INF, _NEG_INF] for _ in range(length)]
        for state in (0, 1, 2):
            beta[length - 1][state] = self.end_scores[state]
        for pos in range(length - 2, -1, -1):
            emit_next = emissions[pos + 1]
            beta_next = beta[pos + 1]
            for prev in (0, 1, 2):
                beta[pos][prev] = _logsumexp([
                    trans[prev][nxt] + emit_next[nxt] + beta_next[nxt]
                    for nxt in _ALLOWED_NEXT[prev]
                ])

        # Gold path score
        gold_score = self.start_scores[gold_ids[0]] + self.end_scores[gold_ids[-1]]
        for pos in range(length):
            gold_score += emissions[pos][gold_ids[pos]]
            if pos > 0:
                gold_score += trans[gold_ids[pos - 1]][gold_ids[pos]]

        # Node marginals -> start, end, and sparse emission gradients
        for pos in range(length):
            probs = [
                math.exp(max(_NEG_INF, min(0.0, alpha[pos][s] + beta[pos][s] - log_z)))
                for s in (0, 1, 2)
            ]
            if pos == 0:
                for s in _ALLOWED_START:
                    grad_start[s] += probs[s] - (1.0 if gold_ids[0] == s else 0.0)
            if pos == length - 1:
                for s in (0, 1, 2):
                    grad_end[s] += probs[s] - (1.0 if gold_ids[-1] == s else 0.0)

            d0 = probs[0] - (1.0 if gold_ids[pos] == 0 else 0.0)
            d1 = probs[1] - (1.0 if gold_ids[pos] == 1 else 0.0)
            d2 = probs[2] - (1.0 if gold_ids[pos] == 2 else 0.0)
            for fid in feat_ids_seq[pos]:
                bucket = grad_weights.get(fid)
                if bucket is None:
                    grad_weights[fid] = [d0, d1, d2]
                else:
                    bucket[0] += d0
                    bucket[1] += d1
                    bucket[2] += d2

        # Edge marginals -> transition gradients
        for pos in range(1, length):
            g_prev = gold_ids[pos - 1]
            g_curr = gold_ids[pos]
            for prev, curr in _ALLOWED_TRANSITIONS:
                log_edge = (
                    alpha[pos - 1][prev]
                    + trans[prev][curr]
                    + emissions[pos][curr]
                    + beta[pos][curr]
                    - log_z
                )
                edge_prob = math.exp(max(_NEG_INF, min(0.0, log_edge)))
                target = 1.0 if (prev == g_prev and curr == g_curr) else 0.0
                grad_trans[prev][curr] += edge_prob - target

        return max(0.0, log_z - gold_score)

    def decode(self, feat_ids_seq: Sequence[Sequence[int]]) -> list[str]:
        """Run constrained Viterbi decoding over emission and transition scores."""
        length = len(feat_ids_seq)
        if length == 0:
            return []
        emissions = self._emissions(feat_ids_seq)
        trans = self.transitions

        dp = [_NEG_INF, _NEG_INF, _NEG_INF]
        for state in _ALLOWED_START:
            dp[state] = self.start_scores[state] + emissions[0][state]

        backpointers: list[list[int]] = []
        for pos in range(1, length):
            emit_t = emissions[pos]
            next_dp = [_NEG_INF, _NEG_INF, _NEG_INF]
            bp = [0, 0, 1]
            for state in (0, 1, 2):
                best_score = _NEG_INF
                best_prev = _ALLOWED_PREV[state][0]
                for prev in _ALLOWED_PREV[state]:
                    cand = dp[prev] + trans[prev][state] + emit_t[state]
                    if cand > best_score:
                        best_score = cand
                        best_prev = prev
                next_dp[state] = best_score
                bp[state] = best_prev
            dp = next_dp
            backpointers.append(bp)

        for state in (0, 1, 2):
            dp[state] += self.end_scores[state]
        best_last = max((0, 1, 2), key=lambda s: dp[s])
        seq = [best_last]
        for bp in reversed(backpointers):
            seq.append(bp[seq[-1]])
        seq.reverse()
        return [ID_TO_LABEL[s] for s in seq]

    def to_dict(self, config: CrfConfig) -> dict[str, Any]:
        return {
            "model_type": "linear_chain_crf",
            "labels": list(BIO_LABELS),
            "config": asdict(config),
            "feature_to_id": self.feature_to_id,
            "weights": self.weights,
            "start_scores": self.start_scores,
            "end_scores": self.end_scores,
            "transitions": self.transitions,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> tuple[LinearChainCRF, CrfConfig]:
        fmap = {str(k): int(v) for k, v in payload["feature_to_id"].items()}
        crf = cls(fmap)
        crf.weights = [[float(x) for x in row] for row in payload["weights"]]
        crf.start_scores = [float(x) for x in payload["start_scores"]]
        crf.end_scores = [float(x) for x in payload["end_scores"]]
        crf.transitions = [[float(x) for x in row] for row in payload["transitions"]]
        cfg = CrfConfig(**dict(payload.get("config") or {}))
        return crf, cfg

    def save(self, path: Path, config: CrfConfig) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(config), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> tuple[LinearChainCRF, CrfConfig]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def _dict_tags_for_sentence(
    sentence: AnnotatedSentence,
    matcher: SkillMatcher | None,
) -> list[str] | None:
    if matcher is None:
        return None
    toks = [
        TokenOffset(tok, start, end)
        for tok, (start, end) in zip(sentence.tokens, sentence.offsets, strict=True)
    ]
    hits = matcher.find(sentence.text)
    return spans_to_bio(toks, [(h.start, h.end) for h in hits])


def predict_sentences_with_crf(
    crf: LinearChainCRF,
    sentences: Sequence[AnnotatedSentence],
    *,
    matcher: SkillMatcher | None = None,
) -> list[AnnotatedSentence]:
    """Predict BIO tags on pre-tokenized sentences using a trained LinearChainCRF."""
    preds: list[AnnotatedSentence] = []
    for sent in sentences:
        dict_tags = _dict_tags_for_sentence(sent, matcher)
        feats = extract_sentence_features(sent.tokens, dict_tags=dict_tags)
        feat_ids = crf.encode_features(feats)
        tags = crf.decode(feat_ids)
        preds.append(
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
                annotation_status="predicted",
            )
        )
    return preds


def train_crf_classifier(
    train_sentences: Sequence[AnnotatedSentence],
    dev_sentences: Sequence[AnnotatedSentence],
    output_dir: Path,
    config: CrfConfig,
    *,
    test_sentences: Sequence[AnnotatedSentence] | None = None,
    eval_test: bool = False,
    allow_non_gold: bool = False,
    dictionary_csv: Path | None = None,
) -> dict[str, Any]:
    """Train a statistical Linear-Chain CRF, select on dev F1, and save checkpoint."""
    config.validate()
    if not train_sentences or not dev_sentences:
        raise ValueError("train_sentences and dev_sentences must be non-empty.")

    splits: list[tuple[str, Sequence[AnnotatedSentence]]] = [
        ("train", train_sentences),
        ("dev", dev_sentences),
    ]
    if test_sentences is not None:
        splits.append(("test", test_sentences))
    verify_disjoint_postings(splits)
    verify_gold_annotations(train_sentences, split_name="train", allow_non_gold=allow_non_gold)
    verify_gold_annotations(dev_sentences, split_name="dev", allow_non_gold=allow_non_gold)
    if test_sentences is not None and eval_test:
        verify_gold_annotations(test_sentences, split_name="test", allow_non_gold=allow_non_gold)

    entries = read_dictionary(dictionary_csv) if dictionary_csv is not None else None
    matcher = SkillMatcher(entries) if (entries and config.use_dict_features) else None
    normalizer = SkillNormalizer(entries) if entries is not None else None

    feat_counts: Counter[str] = Counter()
    raw_train_feats: list[list[list[str]]] = []
    for sent in train_sentences:
        dtags = _dict_tags_for_sentence(sent, matcher)
        sfeats = extract_sentence_features(sent.tokens, dict_tags=dtags)
        raw_train_feats.append(sfeats)
        for tfeats in sfeats:
            feat_counts.update(tfeats)

    feature_to_id = {
        feat: idx
        for idx, (feat, count) in enumerate(sorted(feat_counts.items()))
        if count >= config.min_feature_freq
    }
    crf = LinearChainCRF(feature_to_id)
    encoded_train = [
        (crf.encode_features(sfeats), [LABEL_TO_ID[t] for t in sent.tags])
        for sfeats, sent in zip(raw_train_feats, train_sentences, strict=True)
    ]

    # Sparse AdamW state
    num_feats = len(feature_to_id)
    m_w = [[0.0, 0.0, 0.0] for _ in range(num_feats)]
    v_w = [[0.0, 0.0, 0.0] for _ in range(num_feats)]
    m_start, v_start = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    m_end, v_end = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    m_trans = [[0.0, 0.0, 0.0] for _ in range(3)]
    v_trans = [[0.0, 0.0, 0.0] for _ in range(3)]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best_crf.json"
    best_dev_f1 = -1.0
    best_epoch = 0
    best_dev_preds: list[AnnotatedSentence] = []
    best_snapshot: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    rng = random.Random(config.seed)

    for epoch in range(1, config.epochs + 1):
        indices = list(range(len(encoded_train)))
        rng.shuffle(indices)
        epoch_loss = 0.0

        for start in range(0, len(indices), config.batch_size):
            batch_idx = indices[start : start + config.batch_size]
            scale = 1.0 / len(batch_idx)
            grad_w: dict[int, list[float]] = {}
            grad_start = [0.0, 0.0, 0.0]
            grad_end = [0.0, 0.0, 0.0]
            grad_trans = [[0.0, 0.0, 0.0] for _ in range(3)]

            for idx in batch_idx:
                f_seq, g_seq = encoded_train[idx]
                epoch_loss += crf.loss_and_gradients(
                    f_seq, g_seq, grad_w, grad_start, grad_end, grad_trans
                )

            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            lr = config.learning_rate

            for fid, g_vec in grad_w.items():
                w_row = crf.weights[fid]
                m_row = m_w[fid]
                v_row = v_w[fid]
                for s in (0, 1, 2):
                    g = g_vec[s] * scale
                    m_row[s] = beta1 * m_row[s] + (1.0 - beta1) * g
                    v_row[s] = beta2 * v_row[s] + (1.0 - beta2) * g * g
                    m_hat = m_row[s] / bc1
                    v_hat = v_row[s] / bc2
                    step_val = m_hat / (math.sqrt(v_hat) + eps) + config.weight_decay * w_row[s]
                    w_row[s] -= lr * step_val

            for s in _ALLOWED_START:
                g = grad_start[s] * scale
                m_start[s] = beta1 * m_start[s] + (1.0 - beta1) * g
                v_start[s] = beta2 * v_start[s] + (1.0 - beta2) * g * g
                denom = math.sqrt(v_start[s] / bc2) + eps
                crf.start_scores[s] -= lr * ((m_start[s] / bc1) / denom)

            for s in (0, 1, 2):
                g = grad_end[s] * scale
                m_end[s] = beta1 * m_end[s] + (1.0 - beta1) * g
                v_end[s] = beta2 * v_end[s] + (1.0 - beta2) * g * g
                crf.end_scores[s] -= lr * ((m_end[s] / bc1) / (math.sqrt(v_end[s] / bc2) + eps))

            for prev, curr in _ALLOWED_TRANSITIONS:
                g = grad_trans[prev][curr] * scale
                m_trans[prev][curr] = beta1 * m_trans[prev][curr] + (1.0 - beta1) * g
                v_trans[prev][curr] = beta2 * v_trans[prev][curr] + (1.0 - beta2) * g * g
                crf.transitions[prev][curr] -= lr * (
                    (m_trans[prev][curr] / bc1) / (math.sqrt(v_trans[prev][curr] / bc2) + eps)
                )

        dev_preds = predict_sentences_with_crf(crf, dev_sentences, matcher=matcher)
        dev_exact, dev_overlap = compute_span_metrics(
            align_gold_and_predictions(dev_sentences, dev_preds)
        )
        mean_loss = epoch_loss / len(encoded_train)
        history.append({
            "epoch": epoch,
            "train_nll": round(mean_loss, 6),
            "dev_exact_f1": round(dev_exact.f1, 6),
            "dev_overlap_f1": round(dev_overlap.f1, 6),
        })

        if dev_exact.f1 > best_dev_f1:
            best_dev_f1 = dev_exact.f1
            best_epoch = epoch
            best_dev_preds = dev_preds
            best_snapshot = crf.to_dict(config)
            crf.save(best_path, config)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config.patience:
                break

    if best_snapshot is not None:
        crf, _ = LinearChainCRF.from_dict(best_snapshot)

    write_bio_jsonl(output_dir / "dev_predictions.jsonl", best_dev_preds)

    test_summary: dict[str, object] | None = None
    if test_sentences is not None and eval_test:
        test_preds = predict_sentences_with_crf(crf, test_sentences, matcher=matcher)
        write_bio_jsonl(output_dir / "test_predictions.jsonl", test_preds)
        test_summary, _, _, _ = evaluate_predictions(
            "CRF_statistical",
            test_sentences,
            test_preds,
            normalizer=normalizer,
        )

    manifest = {
        "model": "CRF_statistical",
        "paradigm": "supervised_statistical",
        "config": asdict(config),
        "num_features": len(feature_to_id),
        "best_epoch": best_epoch,
        "best_dev_exact_f1": round(best_dev_f1, 6),
        "history": history,
        "test_summary": test_summary,
    }
    (output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def extract_postings_with_crf(
    crf: LinearChainCRF,
    postings_csv: Path,
    output_dir: Path,
    *,
    dictionary_csv: Path | None = None,
    roles_csv: Path | None = None,
    config: CrfConfig | None = None,
    include_unmapped: bool = False,
) -> tuple[int, int, int]:
    """Run LinearChainCRF across postings.csv and write skill_mentions.csv."""
    cfg = config or CrfConfig()
    entries = read_dictionary(dictionary_csv) if dictionary_csv is not None else None
    normalizer = SkillNormalizer(entries) if entries is not None else None
    matcher = SkillMatcher(entries) if (entries and cfg.use_dict_features) else None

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
        rows = csv.DictReader(stream)
        for row in rows:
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
                toks = tokenize_with_offsets(
                    sent_text, segment_vi_compounds=cfg.segment_vi_compounds
                )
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

    predicted = predict_sentences_with_crf(crf, sentences, matcher=matcher)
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

    tr = sub.add_parser("train", help="train statistical Linear-Chain CRF")
    tr.add_argument("--train", type=Path, required=True)
    tr.add_argument("--dev", type=Path, required=True)
    tr.add_argument("--test", type=Path)
    tr.add_argument("--eval-test", action="store_true")
    tr.add_argument("--dictionary", type=Path)
    tr.add_argument("--use-dict-features", action="store_true")
    tr.add_argument("--no-vi-compounds", action="store_true")
    tr.add_argument("--epochs", type=int, default=18)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--learning-rate", type=float, default=0.05)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--min-feature-freq", type=int, default=1)
    tr.add_argument("--patience", type=int, default=4)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--allow-non-gold", action="store_true")
    tr.add_argument("--output-dir", type=Path, required=True)

    pr = sub.add_parser("predict", help="run trained CRF checkpoint on sentences or postings")
    pr.add_argument("--checkpoint", type=Path, required=True, help="path to best_crf.json")
    pr.add_argument("--input", type=Path)
    pr.add_argument("--output", type=Path)
    pr.add_argument("--postings", type=Path)
    pr.add_argument("--dictionary", type=Path)
    pr.add_argument("--roles", type=Path)
    pr.add_argument("--output-dir", type=Path)
    pr.add_argument("--include-unmapped", action="store_true")

    args = parser.parse_args()
    if args.command == "train":
        cfg = CrfConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            min_feature_freq=args.min_feature_freq,
            use_dict_features=args.use_dict_features,
            segment_vi_compounds=not args.no_vi_compounds,
            patience=args.patience,
            seed=args.seed,
        )
        manifest = train_crf_classifier(
            load_annotations(args.train),
            load_annotations(args.dev),
            args.output_dir,
            cfg,
            test_sentences=load_annotations(args.test) if args.test is not None else None,
            eval_test=args.eval_test,
            allow_non_gold=args.allow_non_gold,
            dictionary_csv=args.dictionary,
        )
        print(
            f"CRF best epoch {manifest['best_epoch']}: "
            f"dev exact F1={manifest['best_dev_exact_f1']:.4f} "
            f"({manifest['num_features']:,} features)"
        )
    else:
        crf, saved_cfg = LinearChainCRF.load(args.checkpoint)
        entries = read_dictionary(args.dictionary) if args.dictionary is not None else None
        matcher = SkillMatcher(entries) if (entries and saved_cfg.use_dict_features) else None
        if args.input is not None:
            if args.output is None:
                raise SystemExit("--output is required with --input.")
            preds = predict_sentences_with_crf(crf, load_annotations(args.input), matcher=matcher)
            write_bio_jsonl(args.output, preds)
            print(f"Wrote {len(preds):,} CRF predictions to {args.output.resolve()}")
        elif args.postings is not None:
            if args.output_dir is None:
                raise SystemExit("--output-dir is required with --postings.")
            postings, mapped, unmapped = extract_postings_with_crf(
                crf,
                args.postings,
                args.output_dir,
                dictionary_csv=args.dictionary,
                roles_csv=args.roles,
                config=saved_cfg,
                include_unmapped=args.include_unmapped,
            )
            print(
                f"Processed {postings:,} postings: {mapped:,} mentions, "
                f"{unmapped:,} unmapped occurrences."
            )
        else:
            raise SystemExit("Provide --input or --postings.")


if __name__ == "__main__":
    main()
