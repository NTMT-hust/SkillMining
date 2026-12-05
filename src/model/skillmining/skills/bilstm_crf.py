"""Pre-transformer neural BiLSTM-CRF with Character CNN and fastText support.

Implements the BiLSTM-CRF sequence-labeling architecture from Section 5.5 of the
project proposal: word embeddings (random or initialized from pretrained fastText
``.vec`` files) concatenated with multi-width character-level CNN features, a
bidirectional LSTM encoder, and a neural linear-chain CRF decoding layer.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .bio import (
    BIO_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    OUTSIDE,
    AnnotatedSentence,
    detect_language,
    load_annotations,
    split_sentences_with_offsets,
    tokenize_with_offsets,
    write_bio_jsonl,
)
from .dictionary import SkillNormalizer, normalize_alias_key, read_dictionary
from .eval import align_gold_and_predictions, compute_span_metrics, evaluate_predictions
from .phobert import (
    _import_torch,
    _resolve_device,
    _set_reproducible_seed,
    verify_disjoint_postings,
    verify_gold_annotations,
)

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


@dataclass
class BiLstmCrfConfig:
    """Architecture and training configuration for the BiLSTM-CRF tagger."""

    word_dim: int = 128
    char_dim: int = 32
    char_filters: int = 32
    max_char_len: int = 24
    hidden_dim: int = 128
    lstm_layers: int = 1
    dropout: float = 0.30
    min_word_freq: int = 1
    segment_vi_compounds: bool = True
    epochs: int = 20
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_grad_norm: float = 5.0
    patience: int = 5
    seed: int = 42
    device: str = "auto"

    def validate(self) -> None:
        if self.word_dim < 4 or self.char_dim < 4 or self.char_filters < 4:
            raise ValueError("Embedding and filter dimensions must be >= 4.")
        if self.max_char_len < 4:
            raise ValueError("max_char_len must be >= 4.")
        if self.hidden_dim < 4 or self.lstm_layers < 1:
            raise ValueError("hidden_dim >= 4 and lstm_layers >= 1 required.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.epochs < 1 or self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("epochs and batch sizes must be >= 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")


@dataclass
class WordCharVocab:
    """Casefolded word vocabulary and case-preserving character vocabulary."""

    word_to_id: dict[str, int]
    char_to_id: dict[str, int]
    max_char_len: int = 24

    @classmethod
    def build(
        cls,
        sentences: Sequence[AnnotatedSentence],
        *,
        min_word_freq: int = 1,
        max_char_len: int = 24,
    ) -> WordCharVocab:
        word_counts: Counter[str] = Counter()
        chars: set[str] = set()
        for sent in sentences:
            for tok in sent.tokens:
                word_counts[tok.casefold()] += 1
                chars.update(tok)

        word_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for word, count in sorted(word_counts.items()):
            if count >= min_word_freq and word not in word_to_id:
                word_to_id[word] = len(word_to_id)

        char_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for ch in sorted(chars):
            if ch not in char_to_id:
                char_to_id[ch] = len(char_to_id)

        return cls(word_to_id=word_to_id, char_to_id=char_to_id, max_char_len=max_char_len)

    def encode_sentence(self, tokens: Sequence[str]) -> tuple[list[int], list[list[int]]]:
        w_unk = self.word_to_id[UNK_TOKEN]
        c_unk = self.char_to_id[UNK_TOKEN]
        w_ids: list[int] = []
        c_ids: list[list[int]] = []
        for tok in tokens:
            w_ids.append(self.word_to_id.get(tok.casefold(), w_unk))
            clipped = tok[: self.max_char_len]
            row = [self.char_to_id.get(ch, c_unk) for ch in clipped]
            if len(row) < self.max_char_len:
                row.extend([0] * (self.max_char_len - len(row)))
            c_ids.append(row)
        return w_ids, c_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "word_to_id": self.word_to_id,
            "char_to_id": self.char_to_id,
            "max_char_len": self.max_char_len,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> WordCharVocab:
        return cls(
            word_to_id={str(k): int(v) for k, v in payload["word_to_id"].items()},
            char_to_id={str(k): int(v) for k, v in payload["char_to_id"].items()},
            max_char_len=int(payload.get("max_char_len", 24)),
        )


def load_fasttext_embeddings(
    vec_path: Path,
    word_to_id: dict[str, int],
    *,
    seed: int = 42,
) -> tuple[Any, int, int]:
    """Load pretrained fastText .vec/.txt embeddings for vocabulary words.

    Returns ``(embedding_tensor, vector_dim, matched_word_count)``.
    """
    torch = _import_torch()
    raw_vectors: dict[str, list[float]] = {}
    inferred_dim: int | None = None

    with vec_path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for line_no, raw_line in enumerate(stream, start=1):
            parts = raw_line.rstrip().split(" ")
            if line_no == 1 and len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                inferred_dim = int(parts[1])
                continue
            if len(parts) < 5:
                continue
            word = parts[0]
            try:
                vec = [float(val) for val in parts[1:] if val]
            except ValueError:
                continue
            if inferred_dim is None:
                inferred_dim = len(vec)
            if len(vec) != inferred_dim:
                continue
            key = word.casefold()
            if key in word_to_id or key.replace(" ", "_") in word_to_id:
                raw_vectors.setdefault(key, vec)

    if inferred_dim is None or inferred_dim < 4:
        raise ValueError(f"Could not parse valid fastText vectors from {vec_path}.")

    rng = random.Random(seed)
    values_flat = [val for vec in raw_vectors.values() for val in vec]
    std = (
        math.sqrt(sum(v * v for v in values_flat) / len(values_flat))
        if values_flat
        else 0.1
    )
    matrix = [
        [0.0] * inferred_dim if idx == 0 else [rng.gauss(0.0, std) for _ in range(inferred_dim)]
        for idx in range(len(word_to_id))
    ]

    matched = 0
    for word, idx in word_to_id.items():
        if idx == 0:
            continue
        vec = raw_vectors.get(word) or raw_vectors.get(word.replace("_", " "))
        if vec is not None:
            matrix[idx] = vec
            matched += 1

    return torch.tensor(matrix, dtype=torch.float32), inferred_dim, matched


def _build_bilstm_crf_module(config: BiLstmCrfConfig, vocab: WordCharVocab) -> Any:
    torch = _import_torch()
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    neg_mask_val = -1e4
    num_tags = len(BIO_LABELS)

    class BiLstmCrfModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.word_embed = nn.Embedding(
                len(vocab.word_to_id), config.word_dim, padding_idx=0
            )
            self.char_embed = nn.Embedding(
                len(vocab.char_to_id), config.char_dim, padding_idx=0
            )
            self.char_convs = nn.ModuleList([
                nn.Conv1d(config.char_dim, config.char_filters, kernel_size=k, padding=k // 2)
                for k in (2, 3, 4)
            ])
            enc_in = config.word_dim + 3 * config.char_filters
            lstm_drop = config.dropout if config.lstm_layers > 1 else 0.0
            self.dropout = nn.Dropout(config.dropout)
            self.lstm = nn.LSTM(
                enc_in,
                config.hidden_dim,
                num_layers=config.lstm_layers,
                bidirectional=True,
                batch_first=True,
                dropout=lstm_drop,
            )
            self.hidden2tag = nn.Linear(config.hidden_dim * 2, num_tags)

            self.start_transitions = nn.Parameter(torch.zeros(num_tags))
            self.end_transitions = nn.Parameter(torch.zeros(num_tags))
            self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))

            start_valid = torch.tensor([True, True, False], dtype=torch.bool)
            trans_valid = torch.tensor(
                [
                    [True, True, False],
                    [True, True, True],
                    [True, True, True],
                ],
                dtype=torch.bool,
            )
            self.register_buffer("start_valid", start_valid, persistent=False)
            self.register_buffer("trans_valid", trans_valid, persistent=False)

        def emissions(self, word_ids: Any, char_ids: Any, mask: Any) -> Any:
            bsz, seq_len, char_len = char_ids.shape
            w_emb = self.word_embed(word_ids)

            flat_chars = char_ids.view(bsz * seq_len, char_len)
            c_emb = self.char_embed(flat_chars).transpose(1, 2)
            pooled = [
                torch.relu(conv(c_emb)).amax(dim=2)
                for conv in self.char_convs
            ]
            c_repr = torch.cat(pooled, dim=1).view(bsz, seq_len, -1)

            combined = self.dropout(torch.cat([w_emb, c_repr], dim=-1))
            lengths = mask.sum(dim=1).clamp(min=1).cpu()
            packed = pack_padded_sequence(
                combined, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=seq_len
            )
            return self.hidden2tag(self.dropout(lstm_out))

        def _masked_params(self) -> tuple[Any, Any]:
            start_t = self.start_transitions.masked_fill(~self.start_valid, neg_mask_val)
            trans_t = self.transitions.masked_fill(~self.trans_valid, neg_mask_val)
            return start_t, trans_t

        def neg_log_likelihood(
            self, word_ids: Any, char_ids: Any, mask: Any, tags: Any
        ) -> Any:
            feats = self.emissions(word_ids, char_ids, mask)
            start_t, trans_t = self._masked_params()
            bsz, seq_len, _ = feats.shape

            # Log-partition Z(x)
            alpha = start_t.unsqueeze(0) + feats[:, 0]
            for pos in range(1, seq_len):
                emit_t = feats[:, pos].unsqueeze(1)
                scores = alpha.unsqueeze(2) + trans_t.unsqueeze(0) + emit_t
                next_alpha = torch.logsumexp(scores, dim=1)
                valid = mask[:, pos].unsqueeze(1)
                alpha = torch.where(valid, next_alpha, alpha)
            log_z = torch.logsumexp(alpha + self.end_transitions.unsqueeze(0), dim=1)

            # Gold path score
            first_tags = tags[:, 0]
            batch_idx = torch.arange(bsz, device=feats.device)
            gold_score = start_t[first_tags] + feats[batch_idx, 0, first_tags]
            for pos in range(1, seq_len):
                valid_pos = mask[:, pos]
                prev_tags = tags[:, pos - 1]
                curr_tags = tags[:, pos]
                step_score = trans_t[prev_tags, curr_tags] + feats[batch_idx, pos, curr_tags]
                gold_score = gold_score + torch.where(
                    valid_pos, step_score, torch.zeros_like(step_score)
                )

            last_pos = mask.sum(dim=1).clamp(min=1) - 1
            last_tags = tags[batch_idx, last_pos]
            gold_score = gold_score + self.end_transitions[last_tags]
            return (log_z - gold_score).mean()

        def decode(self, word_ids: Any, char_ids: Any, mask: Any) -> list[list[str]]:
            feats = self.emissions(word_ids, char_ids, mask)
            start_t, trans_t = self._masked_params()
            feats_list = feats.detach().cpu().tolist()
            lengths = mask.sum(dim=1).detach().cpu().tolist()
            start_l = start_t.detach().cpu().tolist()
            end_l = self.end_transitions.detach().cpu().tolist()
            trans_l = trans_t.detach().cpu().tolist()

            decoded_all: list[list[str]] = []
            for seq_feats, length in zip(feats_list, lengths, strict=True):
                eff_len = int(length)
                if eff_len <= 0:
                    decoded_all.append([])
                    continue
                dp = [start_l[s] + seq_feats[0][s] for s in range(num_tags)]
                backpointers: list[list[int]] = []
                for pos in range(1, eff_len):
                    next_dp = [neg_mask_val] * num_tags
                    bp = [0] * num_tags
                    for curr in range(num_tags):
                        best_s = -1e18
                        best_p = 0
                        for prev in range(num_tags):
                            cand = dp[prev] + trans_l[prev][curr] + seq_feats[pos][curr]
                            if cand > best_s:
                                best_s = cand
                                best_p = prev
                        next_dp[curr] = best_s
                        bp[curr] = best_p
                    dp = next_dp
                    backpointers.append(bp)
                for s in range(num_tags):
                    dp[s] += end_l[s]
                best_last = max(range(num_tags), key=lambda s: dp[s])
                path = [best_last]
                for bp in reversed(backpointers):
                    path.append(bp[path[-1]])
                path.reverse()
                decoded_all.append([ID_TO_LABEL[s] for s in path])
            return decoded_all

    return BiLstmCrfModule()


def _collate_bilstm(
    items: Sequence[tuple[list[int], list[list[int]], list[int]]],
    max_char_len: int,
    device: Any,
) -> tuple[Any, Any, Any, Any]:
    torch = _import_torch()
    max_seq = max(len(w_ids) for w_ids, _, _ in items)
    pad_char = [0] * max_char_len
    w_batch: list[list[int]] = []
    c_batch: list[list[list[int]]] = []
    m_batch: list[list[bool]] = []
    t_batch: list[list[int]] = []

    for w_ids, c_ids, t_ids in items:
        pad_n = max_seq - len(w_ids)
        w_batch.append(w_ids + [0] * pad_n)
        c_batch.append(c_ids + [pad_char] * pad_n)
        m_batch.append([True] * len(w_ids) + [False] * pad_n)
        t_batch.append(t_ids + [0] * pad_n)

    return (
        torch.tensor(w_batch, dtype=torch.long, device=device),
        torch.tensor(c_batch, dtype=torch.long, device=device),
        torch.tensor(m_batch, dtype=torch.bool, device=device),
        torch.tensor(t_batch, dtype=torch.long, device=device),
    )


def predict_sentences_with_bilstm_crf(
    model: Any,
    vocab: WordCharVocab,
    sentences: Sequence[AnnotatedSentence],
    *,
    batch_size: int = 32,
    device: str | Any = "auto",
) -> list[AnnotatedSentence]:
    """Run batched BiLSTM-CRF inference on pre-tokenized sentences."""
    if not sentences:
        return []
    torch = _import_torch()
    resolved_device = _resolve_device(device) if isinstance(device, str) else device
    encoded = [
        (*vocab.encode_sentence(sent.tokens), [0] * len(sent.tokens))
        for sent in sentences
    ]

    was_training = bool(getattr(model, "training", False))
    model.eval()
    all_tags: list[list[str]] = []
    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            non_empty = [idx for idx, (w_ids, _, _) in enumerate(batch) if w_ids]
            batch_tags: list[list[str]] = [[] for _ in batch]
            if non_empty:
                sub = [batch[idx] for idx in non_empty]
                w_t, c_t, m_t, _ = _collate_bilstm(sub, vocab.max_char_len, resolved_device)
                decoded = model.decode(w_t, c_t, m_t)
                for idx, seq in zip(non_empty, decoded, strict=True):
                    batch_tags[idx] = seq
            all_tags.extend(batch_tags)
    if was_training:
        model.train()

    return [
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
        for sent, tags in zip(sentences, all_tags, strict=True)
    ]


def save_bilstm_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    vocab: WordCharVocab,
    config: BiLstmCrfConfig,
) -> None:
    torch = _import_torch()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_dir / "bilstm_crf.pt")
    meta = {
        "model_type": "bilstm_crf",
        "labels": list(BIO_LABELS),
        "config": asdict(config),
        "vocab": vocab.to_dict(),
    }
    (checkpoint_dir / "vocab_and_config.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_bilstm_checkpoint(
    checkpoint_dir: Path,
    *,
    device: str = "auto",
) -> tuple[Any, WordCharVocab, BiLstmCrfConfig]:
    torch = _import_torch()
    meta_path = checkpoint_dir / "vocab_and_config.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing BiLSTM-CRF metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    config = BiLstmCrfConfig(**dict(meta["config"]))
    vocab = WordCharVocab.from_dict(meta["vocab"])
    resolved_device = _resolve_device(device)
    model = _build_bilstm_crf_module(config, vocab)
    state = torch.load(
        checkpoint_dir / "bilstm_crf.pt",
        map_location=resolved_device,
        weights_only=True,
    )
    model.load_state_dict(state)
    model.to(resolved_device)
    model.eval()
    return model, vocab, config


def train_bilstm_crf_classifier(
    train_sentences: Sequence[AnnotatedSentence],
    dev_sentences: Sequence[AnnotatedSentence],
    output_dir: Path,
    config: BiLstmCrfConfig,
    *,
    pretrained_vectors: Path | None = None,
    test_sentences: Sequence[AnnotatedSentence] | None = None,
    eval_test: bool = False,
    allow_non_gold: bool = False,
    dictionary_csv: Path | None = None,
) -> dict[str, Any]:
    """Train BiLSTM-CRF, select best checkpoint on dev exact-span F1, and save."""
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

    torch = _import_torch()
    _set_reproducible_seed(config.seed)
    device = _resolve_device(config.device)

    vocab = WordCharVocab.build(
        train_sentences,
        min_word_freq=config.min_word_freq,
        max_char_len=config.max_char_len,
    )
    pretrained_matched = 0
    pretrained_matrix: Any = None
    if pretrained_vectors is not None:
        pretrained_matrix, inferred_dim, pretrained_matched = load_fasttext_embeddings(
            pretrained_vectors, vocab.word_to_id, seed=config.seed
        )
        config.word_dim = inferred_dim

    model = _build_bilstm_crf_module(config, vocab)
    if pretrained_matrix is not None:
        with torch.no_grad():
            model.word_embed.weight.copy_(pretrained_matrix)
    model.to(device)

    train_items = [
        (*vocab.encode_sentence(sent.tokens), [LABEL_TO_ID[t] for t in sent.tags])
        for sent in train_sentences
        if sent.tokens
    ]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    normalizer = (
        SkillNormalizer(read_dictionary(dictionary_csv))
        if dictionary_csv is not None
        else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_model"
    best_dev_f1 = -1.0
    best_epoch = 0
    best_dev_preds: list[AnnotatedSentence] = []
    best_state_cpu: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    rng = random.Random(config.seed)

    for epoch in range(1, config.epochs + 1):
        model.train()
        shuffled = list(train_items)
        rng.shuffle(shuffled)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, len(shuffled), config.batch_size):
            batch = shuffled[start : start + config.batch_size]
            w_t, c_t, m_t, y_t = _collate_bilstm(batch, vocab.max_char_len, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.neg_log_likelihood(w_t, c_t, m_t, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            total_loss += float(loss.detach().cpu().item())
            n_batches += 1

        dev_preds = predict_sentences_with_bilstm_crf(
            model, vocab, dev_sentences, batch_size=config.eval_batch_size, device=device
        )
        dev_exact, dev_overlap = compute_span_metrics(
            align_gold_and_predictions(dev_sentences, dev_preds)
        )
        history.append({
            "epoch": epoch,
            "train_nll": round(total_loss / max(1, n_batches), 6),
            "dev_exact_f1": round(dev_exact.f1, 6),
            "dev_overlap_f1": round(dev_overlap.f1, 6),
        })

        if dev_exact.f1 > best_dev_f1:
            best_dev_f1 = dev_exact.f1
            best_epoch = epoch
            best_dev_preds = dev_preds
            best_state_cpu = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            save_bilstm_checkpoint(best_dir, model, vocab, config)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config.patience:
                break

    if best_state_cpu is not None:
        model.load_state_dict(best_state_cpu)
        model.to(device)
        model.eval()

    write_bio_jsonl(output_dir / "dev_predictions.jsonl", best_dev_preds)

    test_summary: dict[str, object] | None = None
    if test_sentences is not None and eval_test:
        test_preds = predict_sentences_with_bilstm_crf(
            model, vocab, test_sentences, batch_size=config.eval_batch_size, device=device
        )
        write_bio_jsonl(output_dir / "test_predictions.jsonl", test_preds)
        test_summary, _, _, _ = evaluate_predictions(
            "BiLSTM_CRF",
            test_sentences,
            test_preds,
            normalizer=normalizer,
        )

    manifest = {
        "model": "BiLSTM_CRF",
        "paradigm": "supervised_neural",
        "config": asdict(config),
        "vocab_words": len(vocab.word_to_id),
        "vocab_chars": len(vocab.char_to_id),
        "pretrained_vectors": str(pretrained_vectors) if pretrained_vectors else None,
        "pretrained_words_matched": pretrained_matched,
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


def extract_postings_with_bilstm_crf(
    model: Any,
    vocab: WordCharVocab,
    postings_csv: Path,
    output_dir: Path,
    *,
    dictionary_csv: Path | None = None,
    roles_csv: Path | None = None,
    config: BiLstmCrfConfig | None = None,
    include_unmapped: bool = False,
) -> tuple[int, int, int]:
    """Run trained BiLSTM-CRF across postings.csv and write skill_mentions.csv."""
    cfg = config or BiLstmCrfConfig()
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

    predicted = predict_sentences_with_bilstm_crf(
        model, vocab, sentences, batch_size=cfg.eval_batch_size, device=cfg.device
    )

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

    tr = sub.add_parser("train", help="train neural BiLSTM-CRF tagger")
    tr.add_argument("--train", type=Path, required=True)
    tr.add_argument("--dev", type=Path, required=True)
    tr.add_argument("--test", type=Path)
    tr.add_argument("--eval-test", action="store_true")
    tr.add_argument("--pretrained-vectors", type=Path, help="optional fastText .vec file")
    tr.add_argument("--dictionary", type=Path)
    tr.add_argument("--no-vi-compounds", action="store_true")
    tr.add_argument("--word-dim", type=int, default=128)
    tr.add_argument("--char-dim", type=int, default=32)
    tr.add_argument("--char-filters", type=int, default=32)
    tr.add_argument("--hidden-dim", type=int, default=128)
    tr.add_argument("--lstm-layers", type=int, default=1)
    tr.add_argument("--dropout", type=float, default=0.30)
    tr.add_argument("--epochs", type=int, default=20)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--learning-rate", type=float, default=1e-3)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--patience", type=int, default=5)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--allow-non-gold", action="store_true")
    tr.add_argument("--output-dir", type=Path, required=True)

    pr = sub.add_parser("predict", help="run saved BiLSTM-CRF checkpoint")
    pr.add_argument("--checkpoint", type=Path, required=True, help="path to best_model dir")
    pr.add_argument("--input", type=Path)
    pr.add_argument("--output", type=Path)
    pr.add_argument("--postings", type=Path)
    pr.add_argument("--dictionary", type=Path)
    pr.add_argument("--roles", type=Path)
    pr.add_argument("--output-dir", type=Path)
    pr.add_argument("--include-unmapped", action="store_true")
    pr.add_argument("--device", default="auto")

    args = parser.parse_args()
    if args.command == "train":
        cfg = BiLstmCrfConfig(
            word_dim=args.word_dim,
            char_dim=args.char_dim,
            char_filters=args.char_filters,
            hidden_dim=args.hidden_dim,
            lstm_layers=args.lstm_layers,
            dropout=args.dropout,
            segment_vi_compounds=not args.no_vi_compounds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            patience=args.patience,
            seed=args.seed,
            device=args.device,
        )
        manifest = train_bilstm_crf_classifier(
            load_annotations(args.train),
            load_annotations(args.dev),
            args.output_dir,
            cfg,
            pretrained_vectors=args.pretrained_vectors,
            test_sentences=load_annotations(args.test) if args.test is not None else None,
            eval_test=args.eval_test,
            allow_non_gold=args.allow_non_gold,
            dictionary_csv=args.dictionary,
        )
        print(
            f"BiLSTM-CRF best epoch {manifest['best_epoch']}: "
            f"dev exact F1={manifest['best_dev_exact_f1']:.4f}"
        )
    else:
        model, vocab, saved_cfg = load_bilstm_checkpoint(args.checkpoint, device=args.device)
        saved_cfg.device = args.device
        if args.input is not None:
            if args.output is None:
                raise SystemExit("--output is required with --input.")
            preds = predict_sentences_with_bilstm_crf(
                model, vocab, load_annotations(args.input), device=args.device
            )
            write_bio_jsonl(args.output, preds)
            print(f"Wrote {len(preds):,} BiLSTM-CRF predictions to {args.output.resolve()}")
        elif args.postings is not None:
            if args.output_dir is None:
                raise SystemExit("--output-dir is required with --postings.")
            postings, mapped, unmapped = extract_postings_with_bilstm_crf(
                model,
                vocab,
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
