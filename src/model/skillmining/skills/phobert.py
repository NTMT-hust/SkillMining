"""M2 PhoBERT-v2 BIO token classifier: alignment, training, decoding, inference.

Supports ``vinai/phobert-base-v2`` (and compatible Hugging Face encoders such as
``xlm-roberta-base``) with deterministic word-to-subword alignment that works for
both slow BPE tokenizers (``PhobertTokenizer``) and fast tokenizers, safe 256-token
sliding-window chunking, constrained Viterbi BIO decoding, posting-disjoint split
checks, dev-set checkpoint selection, and corpus-level span normalization.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .bio import (
    BEGIN_SKILL,
    BIO_LABELS,
    ID_TO_LABEL,
    IGNORE_INDEX,
    INSIDE_SKILL,
    LABEL_TO_ID,
    OUTSIDE,
    AnnotatedSentence,
    compute_iaa,
    detect_language,
    grouped_kfold_by_posting,
    load_annotations,
    repair_bio_tags,
    sample_postings_for_annotation,
    split_by_posting,
    split_sentences_with_offsets,
    to_phobert_token,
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

DEFAULT_MODEL_NAME = "vinai/phobert-base-v2"
PHOBERT_SAFE_MAX_LENGTH = 256

TRANSFORMER_PRESETS: dict[str, dict[str, Any]] = {
    "phobert-base-v2": {
        "model_name": "vinai/phobert-base-v2",
        "display_name": "M3_PhoBERT_v2",
        "max_length": 256,
        "learning_rate": 3e-5,
        "use_phobert_underscores": True,
        "segment_vi_compounds": True,
    },
    "phobert-large": {
        "model_name": "vinai/phobert-large",
        "display_name": "M3_PhoBERT_large",
        "max_length": 256,
        "learning_rate": 2e-5,
        "use_phobert_underscores": True,
        "segment_vi_compounds": True,
    },
    "xlm-roberta-base": {
        "model_name": "xlm-roberta-base",
        "display_name": "M4_XLMR_base",
        "max_length": 512,
        "learning_rate": 3e-5,
        "use_phobert_underscores": False,
        "segment_vi_compounds": False,
    },
    "xlm-roberta-large": {
        "model_name": "xlm-roberta-large",
        "display_name": "M4_XLMR_large",
        "max_length": 512,
        "learning_rate": 2e-5,
        "use_phobert_underscores": False,
        "segment_vi_compounds": False,
    },
    "esco-xlm-roberta-large": {
        "model_name": "jjzha/esco-xlm-roberta-large",
        "display_name": "M4_ESCOXLMR_large",
        "max_length": 512,
        "learning_rate": 2e-5,
        "use_phobert_underscores": False,
        "segment_vi_compounds": False,
    },
}


def infer_use_phobert_underscores(model_name: str) -> bool:
    """Return True for PhoBERT checkpoints and False for SentencePiece/BPE models."""
    return "phobert" in model_name.lower()


class WordSubwordTokenizer(Protocol):
    """Minimal tokenizer interface shared by PhobertTokenizer and test fixtures."""

    bos_token_id: int | None
    eos_token_id: int | None
    cls_token_id: int | None
    sep_token_id: int | None
    pad_token_id: int | None
    unk_token_id: int | None

    def tokenize(self, text: str) -> list[str]: ...

    def convert_tokens_to_ids(self, tokens: list[str] | str) -> list[int] | int: ...


@dataclass(frozen=True)
class SubwordWindow:
    """One subword window derived from a sentence without splitting inside words."""

    sentence_index: int
    word_start: int
    word_end: int
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    label_ids: tuple[int, ...]
    first_subword_positions: tuple[tuple[int, int], ...]


@dataclass
class TrainConfig:
    """Hyperparameters and reproducibility settings for transformer BIO fine-tuning."""

    model_name: str = DEFAULT_MODEL_NAME
    display_name: str = "M2_phobert"
    max_length: int = PHOBERT_SAFE_MAX_LENGTH
    word_stride: int = 16
    subword_label_policy: str = "first"
    decode_mode: str = "viterbi"
    segment_vi_compounds: bool = True
    use_phobert_underscores: bool | None = None
    epochs: int = 10
    batch_size: int = 16
    eval_batch_size: int = 32
    grad_accum_steps: int = 1
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    skill_class_weight: float = 1.0
    patience: int = 3
    seed: int = 42
    amp: bool = False
    device: str = "auto"

    def resolved_phobert_underscores(self) -> bool:
        if self.use_phobert_underscores is not None:
            return self.use_phobert_underscores
        return infer_use_phobert_underscores(self.model_name)

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> TrainConfig:
        if preset not in TRANSFORMER_PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}; choose from {sorted(TRANSFORMER_PRESETS)}."
            )
        params = dict(TRANSFORMER_PRESETS[preset])
        params.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**params)

    def validate(self) -> None:
        if self.max_length < 8:
            raise ValueError("max_length must be at least 8.")
        if self.word_stride < 0:
            raise ValueError("word_stride must be non-negative.")
        if self.subword_label_policy not in {"first", "propagate"}:
            raise ValueError("subword_label_policy must be 'first' or 'propagate'.")
        if self.decode_mode not in {"viterbi", "greedy"}:
            raise ValueError("decode_mode must be 'viterbi' or 'greedy'.")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1.")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch_size and eval_batch_size must be >= 1.")
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0.0, 1.0).")
        if self.skill_class_weight <= 0:
            raise ValueError("skill_class_weight must be positive.")


def _import_torch() -> Any:
    if sys.platform == "win32":
        # Avoid Windows Anaconda Intel OpenMP duplicate runtime abort when MKL and
        # PyTorch both link libiomp5md.dll in the same Python process.
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "M2 PhoBERT requires PyTorch. Install ML extras with: pip install -e '.[ml]'"
        ) from exc
    return torch


def _import_transformers() -> tuple[Any, Any, Any]:
    _import_torch()
    try:
        from transformers import (
            AutoConfig,
            AutoModelForTokenClassification,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise RuntimeError(
            "M2 PhoBERT requires Hugging Face Transformers. "
            "Install ML extras with: pip install -e '.[ml]'"
        ) from exc
    return AutoConfig, AutoModelForTokenClassification, AutoTokenizer


def resolve_special_ids(tokenizer: WordSubwordTokenizer) -> tuple[int, int, int, int]:
    """Return (bos_id, eos_id, pad_id, unk_id) across RoBERTa/PhoBERT/BERT tokenizers."""
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(tokenizer, "cls_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(tokenizer, "sep_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    return (
        0 if bos_id is None else int(bos_id),
        2 if eos_id is None else int(eos_id),
        1 if pad_id is None else int(pad_id),
        3 if unk_id is None else int(unk_id),
    )


def resolve_effective_max_length(requested: int, model_config: Any = None) -> int:
    """Clamp requested max_length to the encoder's usable position embeddings."""
    if model_config is None:
        return requested
    max_pos = getattr(model_config, "max_position_embeddings", None)
    if not isinstance(max_pos, int) or max_pos <= 0:
        return requested
    model_type = str(getattr(model_config, "model_type", "")).lower()
    pad_id = getattr(model_config, "pad_token_id", 1)
    if model_type in {"roberta", "phobert", "xlm-roberta"} and isinstance(pad_id, int):
        usable = max_pos - pad_id - 1
    else:
        usable = max_pos
    return min(requested, usable) if usable >= 8 else requested


def _word_to_subword_ids(
    word: str,
    tokenizer: WordSubwordTokenizer,
    unk_id: int,
    max_subwords: int,
    *,
    use_phobert_underscores: bool = True,
) -> list[int]:
    if use_phobert_underscores:
        formatted = to_phobert_token(word)
    else:
        formatted = " ".join(word.replace("_", " ").strip().split()) or "_"
    pieces = tokenizer.tokenize(formatted)
    if not pieces:
        return [unk_id]
    converted = tokenizer.convert_tokens_to_ids(pieces)
    ids = [int(converted)] if isinstance(converted, int) else [int(x) for x in converted]
    if not ids:
        return [unk_id]
    return ids[:max_subwords]


def encode_sentence_windows(
    sentence: AnnotatedSentence,
    sentence_index: int,
    tokenizer: WordSubwordTokenizer,
    *,
    max_length: int = PHOBERT_SAFE_MAX_LENGTH,
    word_stride: int = 16,
    subword_label_policy: str = "first",
    include_labels: bool = True,
    use_phobert_underscores: bool = True,
) -> list[SubwordWindow]:
    """Align word-level tokens and BIO tags to subword windows without word splitting."""
    if subword_label_policy not in {"first", "propagate"}:
        raise ValueError(f"Unsupported subword_label_policy: {subword_label_policy!r}")
    if not sentence.tokens:
        return []

    bos_id, eos_id, _, unk_id = resolve_special_ids(tokenizer)
    max_body = max(1, max_length - 2)
    per_word_ids = [
        _word_to_subword_ids(
            word,
            tokenizer,
            unk_id,
            max_body,
            use_phobert_underscores=use_phobert_underscores,
        )
        for word in sentence.tokens
    ]
    total_words = len(per_word_ids)
    windows: list[SubwordWindow] = []
    w_start = 0

    while w_start < total_words:
        body_ids: list[int] = []
        body_labels: list[int] = []
        first_positions: list[tuple[int, int]] = []
        w_end = w_start

        while w_end < total_words:
            piece_ids = per_word_ids[w_end]
            if body_ids and len(body_ids) + len(piece_ids) > max_body:
                break

            first_subword_idx = 1 + len(body_ids)  # +1 for leading BOS token
            first_positions.append((w_end, first_subword_idx))
            body_ids.extend(piece_ids)

            if include_labels:
                word_tag = sentence.tags[w_end]
                first_label = LABEL_TO_ID[word_tag]
                if subword_label_policy == "first":
                    cont_label = IGNORE_INDEX
                elif word_tag in {BEGIN_SKILL, INSIDE_SKILL}:
                    cont_label = LABEL_TO_ID[INSIDE_SKILL]
                else:
                    cont_label = LABEL_TO_ID[OUTSIDE]
                body_labels.append(first_label)
                body_labels.extend([cont_label] * (len(piece_ids) - 1))
            else:
                body_labels.extend([IGNORE_INDEX] * len(piece_ids))

            w_end += 1

        input_ids = (bos_id, *body_ids, eos_id)
        attention_mask = (1,) * len(input_ids)
        label_ids = (IGNORE_INDEX, *body_labels, IGNORE_INDEX)
        windows.append(
            SubwordWindow(
                sentence_index=sentence_index,
                word_start=w_start,
                word_end=w_end,
                input_ids=input_ids,
                attention_mask=attention_mask,
                label_ids=label_ids,
                first_subword_positions=tuple(first_positions),
            )
        )
        if w_end >= total_words:
            break
        step = max(1, (w_end - w_start) - word_stride)
        w_start += step

    return windows


def _softmax_3(logits: Sequence[float]) -> tuple[float, float, float]:
    peak = max(logits)
    exps = [math.exp(val - peak) for val in logits]
    denom = sum(exps) or 1.0
    return (exps[0] / denom, exps[1] / denom, exps[2] / denom)


def merge_window_word_probs(
    num_words: int,
    window_word_logits: Sequence[tuple[Sequence[tuple[int, int]], Sequence[Sequence[float]]]],
) -> list[tuple[float, float, float]]:
    """Average word-level class probabilities across overlapping subword windows."""
    accum = [[0.0, 0.0, 0.0] for _ in range(num_words)]
    counts = [0] * num_words

    for first_positions, seq_logits in window_word_logits:
        for word_idx, subword_pos in first_positions:
            if 0 <= word_idx < num_words and 0 <= subword_pos < len(seq_logits):
                probs = _softmax_3(seq_logits[subword_pos])
                accum[word_idx][0] += probs[0]
                accum[word_idx][1] += probs[1]
                accum[word_idx][2] += probs[2]
                counts[word_idx] += 1

    merged: list[tuple[float, float, float]] = []
    for idx in range(num_words):
        if counts[idx] == 0:
            merged.append((1.0, 0.0, 0.0))
        else:
            c = float(counts[idx])
            merged.append((accum[idx][0] / c, accum[idx][1] / c, accum[idx][2] / c))
    return merged


def viterbi_decode_bio(word_probs: Sequence[Sequence[float]]) -> list[str]:
    """Decode word probabilities into valid IOB2 tags via constrained Viterbi.

    Forbids ``START -> I-SKILL`` and ``O -> I-SKILL`` transitions so decoded tag
    sequences always satisfy strict IOB2 span invariants.
    """
    if not word_probs:
        return []

    neg_inf = -1e18
    eps = 1e-12
    o_id = LABEL_TO_ID[OUTSIDE]
    b_id = LABEL_TO_ID[BEGIN_SKILL]
    i_id = LABEL_TO_ID[INSIDE_SKILL]

    def log_p(value: float) -> float:
        return math.log(max(value, eps))

    first = word_probs[0]
    dp = [log_p(first[o_id]), log_p(first[b_id]), neg_inf]
    backpointers: list[list[int]] = []

    # Allowed transitions (prev_state -> next_state):
    # O -> {O, B}, B -> {O, B, I}, I -> {O, B, I}; O -> I is forbidden.
    allowed_prev = {
        o_id: (o_id, b_id, i_id),
        b_id: (o_id, b_id, i_id),
        i_id: (b_id, i_id),
    }

    for probs in word_probs[1:]:
        next_dp = [neg_inf, neg_inf, neg_inf]
        bp = [o_id, o_id, b_id]
        for state in (o_id, b_id, i_id):
            emit = log_p(probs[state])
            best_score = neg_inf
            best_prev = allowed_prev[state][0]
            for prev in allowed_prev[state]:
                candidate = dp[prev] + emit
                if candidate > best_score:
                    best_score = candidate
                    best_prev = prev
            next_dp[state] = best_score
            bp[state] = best_prev
        dp = next_dp
        backpointers.append(bp)

    best_last = max((o_id, b_id, i_id), key=lambda s: dp[s])
    state_seq = [best_last]
    for bp in reversed(backpointers):
        state_seq.append(bp[state_seq[-1]])
    state_seq.reverse()
    return [ID_TO_LABEL[state] for state in state_seq]


def decode_word_probs(
    word_probs: Sequence[Sequence[float]],
    *,
    mode: str = "viterbi",
) -> list[str]:
    """Decode word class probabilities using 'viterbi' or 'greedy' mode."""
    if mode == "viterbi":
        return viterbi_decode_bio(word_probs)
    if mode == "greedy":
        raw = [
            ID_TO_LABEL[max((0, 1, 2), key=lambda idx: probs[idx])]
            for probs in word_probs
        ]
        return repair_bio_tags(raw)
    raise ValueError(f"Unsupported decode mode: {mode!r}")


def verify_disjoint_postings(
    named_splits: Sequence[tuple[str, Sequence[AnnotatedSentence]]],
) -> None:
    """Raise ValueError if any posting_id appears in more than one split."""
    seen_in: dict[str, str] = {}
    for split_name, sentences in named_splits:
        posting_ids = {sent.posting_id for sent in sentences}
        for pid in sorted(posting_ids):
            other = seen_in.get(pid)
            if other is not None and other != split_name:
                raise ValueError(
                    f"Posting {pid!r} leaks across {other!r} and {split_name!r} splits."
                )
            seen_in[pid] = split_name


def verify_gold_annotations(
    sentences: Sequence[AnnotatedSentence],
    *,
    split_name: str,
    allow_non_gold: bool = False,
) -> None:
    """Guard against training or reporting final scores on unadjudicated silver drafts."""
    if allow_non_gold:
        return
    bad_statuses = {
        sent.annotation_status
        for sent in sentences
        if sent.annotation_status not in {"gold"}
    }
    if bad_statuses:
        raise ValueError(
            f"{split_name} contains non-gold annotation_status={sorted(bad_statuses)}. "
            "Adjudicate annotations to 'gold' first, or pass --allow-non-gold for smoke tests."
        )


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    torch = _import_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def _resolve_device(requested: str) -> Any:
    torch = _import_torch()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _collate_windows(
    batch: Sequence[SubwordWindow],
    pad_id: int,
    device: Any,
) -> tuple[Any, Any, Any]:
    torch = _import_torch()
    max_len = max(len(win.input_ids) for win in batch)
    input_rows = [
        list(win.input_ids) + [pad_id] * (max_len - len(win.input_ids))
        for win in batch
    ]
    mask_rows = [
        list(win.attention_mask) + [0] * (max_len - len(win.attention_mask))
        for win in batch
    ]
    label_rows = [
        list(win.label_ids) + [IGNORE_INDEX] * (max_len - len(win.label_ids))
        for win in batch
    ]
    return (
        torch.tensor(input_rows, dtype=torch.long, device=device),
        torch.tensor(mask_rows, dtype=torch.long, device=device),
        torch.tensor(label_rows, dtype=torch.long, device=device),
    )


def _extract_logits(model_output: Any) -> Any:
    if hasattr(model_output, "logits"):
        return model_output.logits
    if isinstance(model_output, dict) and "logits" in model_output:
        return model_output["logits"]
    if isinstance(model_output, tuple):
        return model_output[0]
    return model_output


def predict_sentences_with_model(
    model: Any,
    tokenizer: WordSubwordTokenizer,
    sentences: Sequence[AnnotatedSentence],
    *,
    max_length: int = PHOBERT_SAFE_MAX_LENGTH,
    word_stride: int = 16,
    decode_mode: str = "viterbi",
    batch_size: int = 32,
    device: str | Any = "auto",
    use_phobert_underscores: bool = True,
) -> list[AnnotatedSentence]:
    """Run batched token classification and merge window logits to BIO sentences."""
    if not sentences:
        return []

    torch = _import_torch()
    resolved_device = _resolve_device(device) if isinstance(device, str) else device
    _, _, pad_id, _ = resolve_special_ids(tokenizer)
    effective_max_len = resolve_effective_max_length(
        max_length, getattr(model, "config", None)
    )

    all_windows: list[SubwordWindow] = []
    for sent_idx, sentence in enumerate(sentences):
        all_windows.extend(
            encode_sentence_windows(
                sentence,
                sent_idx,
                tokenizer,
                max_length=effective_max_len,
                word_stride=word_stride,
                include_labels=False,
                use_phobert_underscores=use_phobert_underscores,
            )
        )

    per_sentence_windows: dict[
        int, list[tuple[Sequence[tuple[int, int]], list[list[float]]]]
    ] = defaultdict(list)

    was_training = bool(getattr(model, "training", False))
    model.eval()
    with torch.no_grad():
        for start in range(0, len(all_windows), batch_size):
            batch = all_windows[start : start + batch_size]
            input_ids, attention_mask, _ = _collate_windows(batch, pad_id, resolved_device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits_batch = _extract_logits(outputs).detach().cpu().tolist()
            for win, seq_logits in zip(batch, logits_batch, strict=True):
                valid_len = len(win.input_ids)
                per_sentence_windows[win.sentence_index].append(
                    (win.first_subword_positions, seq_logits[:valid_len])
                )
    if was_training:
        model.train()

    predictions: list[AnnotatedSentence] = []
    for sent_idx, sentence in enumerate(sentences):
        word_probs = merge_window_word_probs(
            len(sentence.tokens),
            per_sentence_windows.get(sent_idx, ()),
        )
        pred_tags = decode_word_probs(word_probs, mode=decode_mode)
        predictions.append(
            AnnotatedSentence(
                posting_id=sentence.posting_id,
                sentence_id=sentence.sentence_id,
                text=sentence.text,
                tokens=sentence.tokens,
                offsets=sentence.offsets,
                tags=tuple(pred_tags),
                source=sentence.source,
                role=sentence.role,
                language=sentence.language,
                annotation_status="predicted",
            )
        )
    return predictions


def _default_hf_builder(config: TrainConfig) -> tuple[Any, WordSubwordTokenizer]:
    AutoConfig, AutoModelForTokenClassification, AutoTokenizer = _import_transformers()
    hf_config = AutoConfig.from_pretrained(
        config.model_name,
        num_labels=len(BIO_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        config=hf_config,
    )
    return model, tokenizer


def _save_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    tokenizer: Any,
    config: TrainConfig,
    effective_max_length: int,
) -> None:
    torch = _import_torch()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    saved_hf = False
    if hasattr(model, "save_pretrained") and hasattr(tokenizer, "save_pretrained"):
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
        saved_hf = True
    else:
        torch.save(model.state_dict(), checkpoint_dir / "model_state.pt")

    meta = {
        "format": "huggingface" if saved_hf else "torch_state_dict",
        "labels": list(BIO_LABELS),
        "label_to_id": LABEL_TO_ID,
        "effective_max_length": effective_max_length,
        "train_config": asdict(config),
    }
    (checkpoint_dir / "skillmining_m2_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_checkpoint(
    checkpoint_dir: Path,
    *,
    custom_builder: Callable[[dict[str, Any]], tuple[Any, WordSubwordTokenizer]] | None = None,
    device: str = "auto",
) -> tuple[Any, WordSubwordTokenizer, TrainConfig]:
    """Load a saved M2 checkpoint, its tokenizer, and its persisted TrainConfig."""
    torch = _import_torch()
    meta_path = checkpoint_dir / "skillmining_m2_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing M2 checkpoint metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg_dict = dict(meta.get("train_config") or {})
    config = TrainConfig(**cfg_dict)
    resolved_device = _resolve_device(device)

    if custom_builder is not None:
        model, tokenizer = custom_builder(meta)
        state_path = checkpoint_dir / "model_state.pt"
        if state_path.is_file():
            state = torch.load(state_path, map_location=resolved_device, weights_only=True)
            model.load_state_dict(state)
    elif meta.get("format") == "huggingface":
        _, AutoModelForTokenClassification, AutoTokenizer = _import_transformers()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        model = AutoModelForTokenClassification.from_pretrained(checkpoint_dir)
    else:
        raise RuntimeError(
            f"Checkpoint {checkpoint_dir} uses custom torch_state_dict format "
            "and requires a custom_builder."
        )

    model.to(resolved_device)
    model.eval()
    return model, tokenizer, config


def _hash_sentences(sentences: Sequence[AnnotatedSentence]) -> str:
    digest = hashlib.sha256()
    for sent in sentences:
        payload = json.dumps(sent.to_dict(), sort_keys=True, ensure_ascii=False)
        digest.update(payload.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def train_phobert_classifier(
    train_sentences: Sequence[AnnotatedSentence],
    dev_sentences: Sequence[AnnotatedSentence],
    output_dir: Path,
    config: TrainConfig,
    *,
    test_sentences: Sequence[AnnotatedSentence] | None = None,
    eval_test: bool = False,
    allow_non_gold: bool = False,
    normalizer: SkillNormalizer | None = None,
    model_builder: Callable[[TrainConfig], tuple[Any, WordSubwordTokenizer]] | None = None,
) -> dict[str, Any]:
    """Fine-tune M2 on train_sentences, select on dev exact-span F1, and save artifacts."""
    config.validate()
    if not train_sentences:
        raise ValueError("train_sentences must not be empty.")
    if not dev_sentences:
        raise ValueError("dev_sentences must not be empty.")

    named_splits: list[tuple[str, Sequence[AnnotatedSentence]]] = [
        ("train", train_sentences),
        ("dev", dev_sentences),
    ]
    if test_sentences is not None:
        named_splits.append(("test", test_sentences))
    verify_disjoint_postings(named_splits)

    verify_gold_annotations(train_sentences, split_name="train", allow_non_gold=allow_non_gold)
    verify_gold_annotations(dev_sentences, split_name="dev", allow_non_gold=allow_non_gold)
    if test_sentences is not None and eval_test:
        verify_gold_annotations(test_sentences, split_name="test", allow_non_gold=allow_non_gold)

    torch = _import_torch()
    _set_reproducible_seed(config.seed)
    device = _resolve_device(config.device)

    builder = model_builder or _default_hf_builder
    model, tokenizer = builder(config)
    model.to(device)

    effective_max_len = resolve_effective_max_length(
        config.max_length, getattr(model, "config", None)
    )
    _, _, pad_id, _ = resolve_special_ids(tokenizer)

    use_underscores = config.resolved_phobert_underscores()
    train_windows: list[SubwordWindow] = []
    for idx, sent in enumerate(train_sentences):
        train_windows.extend(
            encode_sentence_windows(
                sent,
                idx,
                tokenizer,
                max_length=effective_max_len,
                word_stride=config.word_stride,
                subword_label_policy=config.subword_label_policy,
                include_labels=True,
                use_phobert_underscores=use_underscores,
            )
        )
    if not train_windows:
        raise ValueError("No training windows produced from train_sentences.")

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    decay_params = [
        param
        for name, param in model.named_parameters()
        if param.requires_grad and not any(nd in name for nd in no_decay)
    ]
    nodecay_params = [
        param
        for name, param in model.named_parameters()
        if param.requires_grad and any(nd in name for nd in no_decay)
    ]
    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        [group for group in param_groups if group["params"]],
        lr=config.learning_rate,
    )

    batches_per_epoch = math.ceil(len(train_windows) / config.batch_size)
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / config.grad_accum_steps))
    total_steps = max(1, steps_per_epoch * config.epochs)
    warmup_steps = int(round(total_steps * config.warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        remaining = max(0, total_steps - current_step)
        denom = max(1, total_steps - warmup_steps)
        return max(0.0, float(remaining) / float(denom))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    class_weights = torch.tensor(
        [1.0, config.skill_class_weight, config.skill_class_weight],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)

    use_amp = bool(config.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_model"
    best_dev_f1 = -1.0
    best_epoch = 0
    best_dev_preds: list[AnnotatedSentence] = []
    best_state_cpu: dict[str, Any] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    rng = random.Random(config.seed)

    for epoch in range(1, config.epochs + 1):
        model.train()
        shuffled = list(train_windows)
        rng.shuffle(shuffled)
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        num_batches = 0

        for b_idx, start in enumerate(range(0, len(shuffled), config.batch_size), start=1):
            batch = shuffled[start : start + config.batch_size]
            input_ids, attention_mask, labels = _collate_windows(batch, pad_id, device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = _extract_logits(outputs)
                raw_loss = loss_fn(logits.view(-1, len(BIO_LABELS)), labels.view(-1))
                scaled_loss = raw_loss / config.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            epoch_loss += float(raw_loss.detach().cpu().item())
            num_batches += 1

            is_last_batch = start + config.batch_size >= len(shuffled)
            if b_idx % config.grad_accum_steps == 0 or is_last_batch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        dev_preds = predict_sentences_with_model(
            model,
            tokenizer,
            dev_sentences,
            max_length=effective_max_len,
            word_stride=config.word_stride,
            decode_mode=config.decode_mode,
            batch_size=config.eval_batch_size,
            device=device,
            use_phobert_underscores=use_underscores,
        )
        dev_pairs = align_gold_and_predictions(dev_sentences, dev_preds)
        dev_exact, dev_overlap = compute_span_metrics(dev_pairs)
        mean_loss = epoch_loss / max(1, num_batches)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(mean_loss, 6),
            "dev_exact_precision": round(dev_exact.precision, 6),
            "dev_exact_recall": round(dev_exact.recall, 6),
            "dev_exact_f1": round(dev_exact.f1, 6),
            "dev_overlap_f1": round(dev_overlap.f1, 6),
        }
        history.append(epoch_record)

        if dev_exact.f1 > best_dev_f1:
            best_dev_f1 = dev_exact.f1
            best_epoch = epoch
            best_dev_preds = dev_preds
            best_state_cpu = {
                key: val.detach().cpu().clone()
                for key, val in model.state_dict().items()
            }
            _save_checkpoint(best_dir, model, tokenizer, config, effective_max_len)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    if best_state_cpu is not None:
        model.load_state_dict(best_state_cpu)
        model.to(device)
        model.eval()

    write_bio_jsonl(output_dir / "dev_predictions.jsonl", best_dev_preds)

    test_summary: dict[str, object] | None = None
    if test_sentences is not None and eval_test:
        test_preds = predict_sentences_with_model(
            model,
            tokenizer,
            test_sentences,
            max_length=effective_max_len,
            word_stride=config.word_stride,
            decode_mode=config.decode_mode,
            batch_size=config.eval_batch_size,
            device=device,
            use_phobert_underscores=use_underscores,
        )
        write_bio_jsonl(output_dir / "test_predictions.jsonl", test_preds)
        test_summary, _, _, _ = evaluate_predictions(
            config.display_name,
            test_sentences,
            test_preds,
            normalizer=normalizer,
        )

    manifest: dict[str, Any] = {
        "model": config.display_name,
        "paradigm": "supervised_transformer",
        "config": asdict(config),
        "effective_max_length": effective_max_len,
        "device": str(device),
        "splits": {
            "train": {
                "postings": len({s.posting_id for s in train_sentences}),
                "sentences": len(train_sentences),
                "windows": len(train_windows),
                "gold_spans": sum(len(s.spans()) for s in train_sentences),
                "sha256_prefix": _hash_sentences(train_sentences),
            },
            "dev": {
                "postings": len({s.posting_id for s in dev_sentences}),
                "sentences": len(dev_sentences),
                "gold_spans": sum(len(s.spans()) for s in dev_sentences),
                "sha256_prefix": _hash_sentences(dev_sentences),
            },
            **(
                {
                    "test": {
                        "postings": len({s.posting_id for s in test_sentences}),
                        "sentences": len(test_sentences),
                        "gold_spans": sum(len(s.spans()) for s in test_sentences),
                        "sha256_prefix": _hash_sentences(test_sentences),
                        "evaluated": bool(eval_test),
                    }
                }
                if test_sentences is not None
                else {}
            ),
        },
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


_MENTION_EXPORT_FIELDS = (
    "posting_id",
    "source",
    "role",
    "canonical",
    "alias",
    "category",
    "start",
    "end",
)

_UNMAPPED_FIELDS = (
    "normalized_surface",
    "example_surface",
    "posting_count",
    "mention_count",
)


def extract_postings_with_model(
    model: Any,
    tokenizer: WordSubwordTokenizer,
    postings_csv: Path,
    output_dir: Path,
    *,
    dictionary_csv: Path | None = None,
    roles_csv: Path | None = None,
    config: TrainConfig | None = None,
    include_unmapped: bool = False,
) -> tuple[int, int, int]:
    """Run M2 on postings.csv and write canonical mentions + unmapped candidate counts.

    Returns ``(posting_count, canonical_mention_count, unmapped_mention_count)``.
    """
    cfg = config or TrainConfig()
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
    sent_posting_offsets: list[int] = []
    seen_postings: set[str] = set()

    with postings_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or "posting_id" not in rows.fieldnames:
            raise ValueError("Postings CSV needs a posting_id column.")
        if "description" not in rows.fieldnames and "job_text" not in rows.fieldnames:
            raise ValueError("Postings CSV needs a description or job_text column.")
        for row in rows:
            pid = (row.get("posting_id") or "").strip()
            if not pid:
                continue
            if pid in seen_postings:
                raise ValueError(
                    f"Duplicate posting_id {pid!r}; deduplicate before M2 extraction."
                )
            seen_postings.add(pid)
            source = (row.get("source") or "unknown").strip() or "unknown"
            role = roles.get(pid, "unlabeled")
            text = (row.get("description") or "").strip() or (row.get("job_text") or "").strip()
            for s_idx, (sent_text, sent_start, _) in enumerate(
                split_sentences_with_offsets(text)
            ):
                toks = tokenize_with_offsets(
                    sent_text,
                    segment_vi_compounds=cfg.segment_vi_compounds,
                )
                if not toks:
                    continue
                sentences.append(
                    AnnotatedSentence(
                        posting_id=pid,
                        sentence_id=f"{pid}#s{s_idx}",
                        text=sent_text,
                        tokens=tuple(tok.text for tok in toks),
                        offsets=tuple((tok.start, tok.end) for tok in toks),
                        tags=tuple([OUTSIDE] * len(toks)),
                        source=source,
                        role=role,
                        language=detect_language(sent_text),
                        annotation_status="unannotated",
                    )
                )
                sent_posting_offsets.append(sent_start)

    predicted_sents = predict_sentences_with_model(
        model,
        tokenizer,
        sentences,
        max_length=cfg.max_length,
        word_stride=cfg.word_stride,
        decode_mode=cfg.decode_mode,
        batch_size=cfg.eval_batch_size,
        device=cfg.device,
        use_phobert_underscores=cfg.resolved_phobert_underscores(),
    )

    mentions: list[dict[str, object]] = []
    unmapped_mentions = 0
    unmapped_postings: dict[str, set[str]] = defaultdict(set)
    unmapped_counts: Counter[str] = Counter()
    unmapped_example: dict[str, str] = {}

    for pred_sent, base_offset in zip(predicted_sents, sent_posting_offsets, strict=True):
        for span in pred_sent.spans():
            start_char = base_offset + span.char_start
            end_char = base_offset + span.char_end
            resolved = normalizer.resolve(span.surface) if normalizer is not None else None
            if resolved is not None:
                canonical, category, _ = resolved
                mentions.append({
                    "posting_id": pred_sent.posting_id,
                    "source": pred_sent.source,
                    "role": pred_sent.role,
                    "canonical": canonical,
                    "alias": span.surface,
                    "category": category,
                    "start": start_char,
                    "end": end_char,
                })
            else:
                norm_key = normalize_alias_key(span.surface)
                if not norm_key:
                    continue
                unmapped_mentions += 1
                unmapped_counts[norm_key] += 1
                unmapped_postings[norm_key].add(pred_sent.posting_id)
                unmapped_example.setdefault(norm_key, span.surface)
                if include_unmapped:
                    mentions.append({
                        "posting_id": pred_sent.posting_id,
                        "source": pred_sent.source,
                        "role": pred_sent.role,
                        "canonical": f"UNMAPPED:{norm_key}",
                        "alias": span.surface,
                        "category": "unmapped",
                        "start": start_char,
                        "end": end_char,
                    })

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "skill_mentions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=_MENTION_EXPORT_FIELDS)
        writer.writeheader()
        writer.writerows(mentions)

    unmapped_rows = [
        {
            "normalized_surface": key,
            "example_surface": unmapped_example[key],
            "posting_count": len(unmapped_postings[key]),
            "mention_count": count,
        }
        for key, count in sorted(
            unmapped_counts.items(),
            key=lambda item: (-len(unmapped_postings[item[0]]), -item[1], item[0]),
        )
    ]
    with (output_dir / "unmapped_skill_candidates.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=_UNMAPPED_FIELDS)
        writer.writeheader()
        writer.writerows(unmapped_rows)

    return len(seen_postings), len(mentions), unmapped_mentions


def _cmd_prepare_data(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.from_postings is not None:
        matcher = (
            SkillMatcher(read_dictionary(args.dictionary))
            if args.dictionary is not None
            else None
        )
        drafts = sample_postings_for_annotation(
            args.from_postings,
            sample_size=args.sample_size,
            roles_csv=args.roles,
            matcher=matcher,
            segment_vi_compounds=not args.no_vi_compounds,
            seed=args.seed,
        )
        out_path = args.output_dir / "annotation_drafts.jsonl"
        write_bio_jsonl(out_path, drafts)
        print(
            f"Wrote {len(drafts):,} BIO draft sentences from "
            f"{len({d.posting_id for d in drafts}):,} sampled postings to {out_path}"
        )
        return

    if args.annotations is None:
        raise SystemExit("Provide either --from-postings or --annotations.")

    sentences = load_annotations(args.annotations)
    iaa_report: dict[str, float | int] | None = None
    if args.second_annotator is not None:
        second = load_annotations(args.second_annotator)
        iaa_report = compute_iaa(sentences, second)

    if args.kfold and args.kfold >= 2:
        folds = grouped_kfold_by_posting(sentences, n_splits=args.kfold, seed=args.seed)
        fold_meta: list[dict[str, int]] = []
        for idx, (tr, va) in enumerate(folds):
            fold_dir = args.output_dir / f"fold_{idx}"
            write_bio_jsonl(fold_dir / "train.jsonl", tr)
            write_bio_jsonl(fold_dir / "dev.jsonl", va)
            fold_meta.append({
                "fold": idx,
                "train_postings": len({s.posting_id for s in tr}),
                "dev_postings": len({s.posting_id for s in va}),
                "train_sentences": len(tr),
                "dev_sentences": len(va),
            })
        manifest: dict[str, Any] = {
            "mode": "grouped_kfold",
            "n_splits": args.kfold,
            "seed": args.seed,
            "folds": fold_meta,
            "iaa": iaa_report,
        }
    else:
        splits = split_by_posting(
            sentences,
            train_ratio=args.train_ratio,
            dev_ratio=args.dev_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        for name, items in splits.items():
            write_bio_jsonl(args.output_dir / f"{name}.jsonl", items)
        manifest = {
            "mode": "train_dev_test",
            "seed": args.seed,
            "ratios": {
                "train": args.train_ratio,
                "dev": args.dev_ratio,
                "test": args.test_ratio,
            },
            "counts": {
                name: {
                    "postings": len({s.posting_id for s in items}),
                    "sentences": len(items),
                    "gold_spans": sum(len(s.spans()) for s in items),
                }
                for name, items in splits.items()
            },
            "iaa": iaa_report,
        }

    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared BIO splits in: {args.output_dir.resolve()}")


def _cmd_train(args: argparse.Namespace) -> None:
    train_sents = load_annotations(args.train)
    dev_sents = load_annotations(args.dev)
    test_sents = load_annotations(args.test) if args.test is not None else None
    normalizer = (
        SkillNormalizer(read_dictionary(args.dictionary))
        if args.dictionary is not None
        else None
    )
    preset_defaults = dict(TRANSFORMER_PRESETS.get(args.preset or "", {}))
    model_name = args.model_name or str(preset_defaults.get("model_name", DEFAULT_MODEL_NAME))
    display_name = str(
        preset_defaults.get(
            "display_name",
            "M2_phobert" if infer_use_phobert_underscores(model_name) else "M4_transformer",
        )
    )
    max_len = (
        args.max_length
        if args.max_length is not None
        else int(preset_defaults.get("max_length", PHOBERT_SAFE_MAX_LENGTH))
    )
    lr = (
        args.learning_rate
        if args.learning_rate is not None
        else float(preset_defaults.get("learning_rate", 3e-5))
    )
    default_seg = infer_use_phobert_underscores(model_name)
    seg_vi = (
        False
        if args.no_vi_compounds
        else bool(preset_defaults.get("segment_vi_compounds", default_seg))
    )
    use_underscores = preset_defaults.get("use_phobert_underscores")

    config = TrainConfig(
        model_name=model_name,
        display_name=display_name,
        max_length=max_len,
        word_stride=args.word_stride,
        subword_label_policy=args.subword_label_policy,
        decode_mode=args.decode_mode,
        segment_vi_compounds=seg_vi,
        use_phobert_underscores=use_underscores,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        skill_class_weight=args.skill_class_weight,
        patience=args.patience,
        seed=args.seed,
        amp=args.amp,
        device=args.device,
    )
    manifest = train_phobert_classifier(
        train_sents,
        dev_sents,
        args.output_dir,
        config,
        test_sentences=test_sents,
        eval_test=args.eval_test,
        allow_non_gold=args.allow_non_gold,
        normalizer=normalizer,
    )
    print(
        f"Best epoch {manifest['best_epoch']}: "
        f"dev exact F1={manifest['best_dev_exact_f1']:.4f} "
        f"(saved to {(args.output_dir / 'best_model').resolve()})"
    )
    if manifest.get("test_summary") is not None:
        ts = manifest["test_summary"]
        print(
            f"Held-out test exact P={float(ts['exact_precision']):.4f} "
            f"R={float(ts['exact_recall']):.4f} F1={float(ts['exact_f1']):.4f}"
        )


def _cmd_predict(args: argparse.Namespace) -> None:
    model, tokenizer, saved_cfg = load_checkpoint(args.checkpoint, device=args.device)
    saved_cfg.device = args.device
    if args.decode_mode is not None:
        saved_cfg.decode_mode = args.decode_mode

    if args.input is not None:
        if args.output is None:
            raise SystemExit("--output (.jsonl) is required when predicting on --input.")
        sentences = load_annotations(args.input)
        preds = predict_sentences_with_model(
            model,
            tokenizer,
            sentences,
            max_length=saved_cfg.max_length,
            word_stride=saved_cfg.word_stride,
            decode_mode=saved_cfg.decode_mode,
            batch_size=saved_cfg.eval_batch_size,
            device=saved_cfg.device,
            use_phobert_underscores=saved_cfg.resolved_phobert_underscores(),
        )
        write_bio_jsonl(args.output, preds)
        print(f"Wrote {len(preds):,} predicted sentences to {args.output.resolve()}")
        return

    if args.postings is not None:
        if args.output_dir is None:
            raise SystemExit("--output-dir is required when extracting from --postings.")
        postings, mapped, unmapped = extract_postings_with_model(
            model,
            tokenizer,
            args.postings,
            args.output_dir,
            dictionary_csv=args.dictionary,
            roles_csv=args.roles,
            config=saved_cfg,
            include_unmapped=args.include_unmapped,
        )
        print(
            f"Processed {postings:,} postings: {mapped:,} mentions written, "
            f"{unmapped:,} unmapped span occurrences logged."
        )
        return

    raise SystemExit("Provide either --input (sentences) or --postings (corpus CSV).")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser(
        "prepare-data",
        help="sample postings into BIO drafts or split gold BIO data by posting_id",
    )
    prep.add_argument("--from-postings", type=Path, help="processed postings.csv to sample")
    prep.add_argument("--sample-size", type=int, default=250)
    prep.add_argument("--roles", type=Path, help="optional posting_id,role CSV")
    prep.add_argument("--dictionary", type=Path, help="optional dictionary for silver drafts")
    prep.add_argument("--annotations", type=Path, help="adjudicated BIO .jsonl or .conll")
    prep.add_argument("--second-annotator", type=Path, help="optional double-annotated file")
    prep.add_argument("--train-ratio", type=float, default=0.70)
    prep.add_argument("--dev-ratio", type=float, default=0.15)
    prep.add_argument("--test-ratio", type=float, default=0.15)
    prep.add_argument("--kfold", type=int, default=0, help="grouped K-fold count when >1")
    prep.add_argument("--no-vi-compounds", action="store_true")
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.set_defaults(func=_cmd_prepare_data)

    tr = sub.add_parser("train", help="fine-tune PhoBERT / XLM-R / ESCOXLM-R BIO classifier")
    tr.add_argument("--train", type=Path, required=True, help="train.jsonl or .conll")
    tr.add_argument("--dev", type=Path, required=True, help="dev.jsonl or .conll")
    tr.add_argument("--test", type=Path, help="optional held-out test.jsonl or .conll")
    tr.add_argument(
        "--eval-test",
        action="store_true",
        help="evaluate best dev checkpoint once on --test for final reporting",
    )
    tr.add_argument("--dictionary", type=Path, help="optional dictionary for canonical F1")
    tr.add_argument("--output-dir", type=Path, required=True)
    tr.add_argument(
        "--preset",
        choices=tuple(sorted(TRANSFORMER_PRESETS)),
        help="named transformer preset (PhoBERT-v2, XLM-R, or ESCOXLM-R)",
    )
    tr.add_argument("--model-name", help="Hugging Face checkpoint name (overrides --preset)")
    tr.add_argument(
        "--max-length",
        type=int,
        help="subword window length (preset default if omitted)",
    )
    tr.add_argument("--word-stride", type=int, default=16)
    tr.add_argument(
        "--subword-label-policy",
        choices=("first", "propagate"),
        default="first",
    )
    tr.add_argument("--decode-mode", choices=("viterbi", "greedy"), default="viterbi")
    tr.add_argument("--no-vi-compounds", action="store_true")
    tr.add_argument("--epochs", type=int, default=10)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--eval-batch-size", type=int, default=32)
    tr.add_argument("--grad-accum-steps", type=int, default=1)
    tr.add_argument("--learning-rate", type=float, help="AdamW lr (preset default if omitted)")
    tr.add_argument("--weight-decay", type=float, default=0.01)
    tr.add_argument("--warmup-ratio", type=float, default=0.10)
    tr.add_argument("--skill-class-weight", type=float, default=1.0)
    tr.add_argument("--patience", type=int, default=3)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--amp", action="store_true")
    tr.add_argument("--device", default="auto")
    tr.add_argument("--allow-non-gold", action="store_true")
    tr.set_defaults(func=_cmd_train)

    pr = sub.add_parser("predict", help="run saved M2 checkpoint on sentences or postings")
    pr.add_argument("--checkpoint", type=Path, required=True, help="path to best_model dir")
    pr.add_argument("--input", type=Path, help="BIO sentences (.jsonl or .conll) to tag")
    pr.add_argument("--output", type=Path, help="output .jsonl path for --input")
    pr.add_argument("--postings", type=Path, help="processed postings.csv for corpus mining")
    pr.add_argument("--dictionary", type=Path, help="skill dictionary CSV for normalization")
    pr.add_argument("--roles", type=Path, help="optional posting_id,role CSV")
    pr.add_argument("--output-dir", type=Path, help="output dir for --postings extraction")
    pr.add_argument("--include-unmapped", action="store_true")
    pr.add_argument("--decode-mode", choices=("viterbi", "greedy"))
    pr.add_argument("--device", default="auto")
    pr.set_defaults(func=_cmd_predict)

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
