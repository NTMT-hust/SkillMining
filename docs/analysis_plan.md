# SkillMining: detailed analysis and implementation plan

This document turns the proposal (`report/proposal.tex`) into a complete,
cross-sectional study and maps every research question and model tier (M1–M5) to
implemented modules in `skillmining/skills/`. It keeps claims strictly grounded
in the collected postings rather than treating job-board captures as a census of
the Vietnamese labor market.

## 1. Study design and scope

Treat the eligible postings as one pooled snapshot corpus for describing skill
demand. Do not estimate longitudinal trends or interpret differences between
posting years: Wayback Machine capture density varies by board and period, so
`datePosted` is used only to enforce the eligibility window and audit retained
records.

For the primary analysis, retain valid, deduplicated postings dated 2025–2026
from ITviec and TopDev (the verified common window across both sources). Keep
`source` and collection wave/batch on every record, and report source-specific
tables alongside pooled tables because ITviec contributes the majority of IT
postings while TopDev includes targeted Business Analyst captures. Any change
to the frozen window must be logged in `docs/decisions.md` before modeling.

Raw HTML, posting text, sentence annotations, model checkpoints, and
record-level mention logs remain on the team's private drive (inside git-ignored
`data/`). Only code, schemas, synthetic examples, and disclosure-checked
aggregate tables belong in the repository.

## 2. Research questions, formulas, and outputs

| Question | Analysis & formula | Implemented output |
|---|---|---|
| **RQ1.** Which skills are most frequently requested in eligible IT and BA postings? | Unique-posting prevalence $\text{prev}_g(s) = \|D_g(s)\| / \|D_g\|$ overall, by role, by source, and by `role × source` | `skill_prevalence.csv` (`posting_count`, `group_postings`, `share`) + `corpus_profile.csv` |
| **RQ2.** Which skills appear together, and how do combinations differ between IT and BA? | Unordered within-posting skill pairs per group, with support $\|D_a \cap D_b\|$, Jaccard $\|D_a \cap D_b\| / \|D_a \cup D_b\|$, and lift $N \|D_a \cap D_b\| / (\|D_a\|\|D_b\|)$ | `skill_pairs.csv` (`posting_count`, `group_postings`, `jaccard`, `lift`) |
| **RQ3.** Where location coverage is adequate, how does observed skill demand differ across broad locations? | Posting prevalence across six canonical regions (`Hanoi`, `Ho Chi Minh City`, `Da Nang`, `Other/Multiple`, `Remote`, `Unknown`); compare only groups with $\|D_g\| \ge 30$ | `skill_location_prevalence.csv` with `eligible_for_comparison` (`yes`/`no`) |
| **RQ4.** How accurately do the rule-based, statistical, pre-transformer, transformer, and zero-shot models identify skill mentions? | Exact-span micro P/R/F1 (primary), one-to-one overlap P/R/F1 (secondary), canonical posting-level micro/macro F1, unseen-surface recall, and subgroup/error breakdowns | `eval_summary.csv`, `supervised_eval_summary.csv`, `zeroshot_eval_summary.csv`, `eval_breakdowns.csv`, `error_summary.csv` |

## 3. Data preparation, deduplication, and role labels

1. Build and verify `data/manifest.csv`; preserve `source`, `job_id`, `batch`,
   `url`, `captured_at`, and `posted_date` provenance.
2. Keep records marked `ok` and dated within `--from-year 2025 --to-year 2026`;
   record excluded counts in `data/processed/extraction_audit.csv`.
3. Deduplicate exact `posting_id` values first (all corpus extractors reject
   duplicate `posting_id` rows). Screen cross-board reposts using normalized
   title, company, location, and description similarity.
4. Normalize locations in `skillmining.skills.analyze.normalize_region` to
   `Hanoi`, `Ho Chi Minh City`, `Da Nang`, `Other/Multiple`, `Remote`, or
   `Unknown` without guessing missing values.
5. Label each posting in `data/private/role_labels_v1.csv` with one mutually
   exclusive label (`IT`, `BA`, `both`, `other`, `uncertain`) under explicit
   written rules for boundary titles (Data Analyst, Product Owner, Project
   Manager). Double-label $\ge 20\%$, adjudicate disagreements, and report
   agreement. Primary role comparisons include `IT` and `BA`; `corpus_profile.csv`
   documents excluded counts.

## 4. Bilingual skill dictionary and normalization

Maintain the dictionary in UTF-8 CSV (`canonical`, `aliases` separated by `|`,
`category`) under `data/private/skill_dictionary_v1.csv`.

- `SkillMatcher` (`skillmining/skills/dictionary.py`) rejects colliding aliases
  at load time and records exact character offsets `[start, end)`.
- `SkillNormalizer` maps surface spans extracted by any model (M1–M5) to their
  canonical label and category, handling case, whitespace, punctuation trim, and
  PhoBERT `_` compound joiners.
- Unmapped spans discovered by learned or zero-shot models are logged to
  `unmapped_skill_candidates.csv` with posting and mention support counts for
  auditable dictionary updates.

## 5. Extraction models (`skillmining/skills/`)

All supervised models use the exact same posting-disjoint `train` / `dev` /
`test` splits, select checkpoints strictly on `dev` exact-span F1, and touch
`test` once (`--eval-test`) at model freeze. Every model exports corpus
extractions in the identical `skill_mentions.csv` schema consumed by
`skillmining.skills.analyze --mentions`.

| Tier | Key / CLI | Paradigm | Architecture & implementation notes |
|---|---|---|---|
| **M1** | `m1_dictionary` (`dictionary.py`, `bio.py`) | `rule_based` | Boundary-aware regex alias matcher (`+`, `#`, `.` word guards), longest non-overlapping spans, projected onto sentence BIO tags via `predict_m1_on_sentences`. |
| **M2a** | `crf` (`crf.py`) | `supervised_statistical` | Pure-Python 3-state Linear-Chain CRF with orthographic, prefix/suffix, word-shape, punctuation, Vietnamese diacritic/compound, and $[-2,+2]$ context features; exact log-space Forward-Backward NLL, sparse AdamW + L2, constrained Viterbi decoding. |
| **M2b** | `bilstm_crf` (`bilstm_crf.py`) | `supervised_neural` | PyTorch word embeddings (random or initialized from pretrained fastText `.vec` files via `--pretrained-vectors`) + multi-width `(2,3,4)` character CNN + bidirectional LSTM + neural linear-chain CRF layer masking invalid `O -> I-SKILL` transitions. |
| **M3** | `phobert` (`phobert.py --preset phobert-base-v2`) | `supervised_transformer` | Primary DL model (`vinai/phobert-base-v2`). Deterministic word-by-word BPE alignment (compatible with slow `PhobertTokenizer`), `_` Vietnamese compound formatting, safe `256`-token word-boundary sliding windows, `IGNORE_INDEX = -100` masking, and constrained Viterbi decoding. |
| **M4** | `xlmr` (`phobert.py --preset xlm-roberta-large` or `xlm-roberta-base`) | `supervised_transformer` | Multilingual transformer comparison (`xlm-roberta-large` / `base`). Automatically strips PhoBERT `_` joiners back to natural spaces for SentencePiece tokenization (`max_length=512`) while keeping exact word-level span alignment on the shared gold set. |
| **M4-ext** | `esco_xlmr` (`phobert.py --preset esco-xlm-roberta-large`) | `supervised_transformer` | Domain-adapted `jjzha/esco-xlm-roberta-large` pre-trained on the ESCO taxonomy, testing job-market domain pre-training on bilingual postings. |
| **M5** | `gliner` (`gliner_probe.py`) | `zero_shot` | Read-only zero-shot span probe (`urchade/gliner_multi-v2.1`) prompted with `["skill"]`. Resolves non-overlapping spans above `--threshold 0.50`, projects to BIO, and writes to `zeroshot_eval_summary.csv` separately from supervised models. |

## 6. Annotation schema, agreement, splits, and evaluation

1. **Formats (`bio.py`):** UTF-8 `.jsonl` (`posting_id`, `sentence_id`,
   `source`, `role`, `language`, `annotation_status`, `text`, `tokens`,
   `offsets`, `tags`) and two-column `.conll` (including public **SkillSpan**
   files for implementation sanity checks).
2. **Double-label IAA (`compute_iaa`):** token-level Cohen's $\kappa$ and
   symmetrized exact-span F1 across $\ge 20\%$ double-annotated postings, saved
   in `split_manifest.json`.
3. **Splits (`split_by_posting` / `grouped_kfold_by_posting`):** `70/15/15`
   stratified by `(role, source)` with zero cross-split `posting_id` overlap, or
   grouped $K$-fold when `BA` support is small.
4. **Evaluation (`eval.py` & `benchmark.py`):** exact-span micro P/R/F1
   (primary), one-to-one overlap P/R/F1, canonical posting-level micro/macro F1,
   unseen-surface recall, subgroup breakdowns (`sufficient_support=yes` at
   $\ge 20$ gold spans), and error counts (`boundary_error`, `fn_known_alias`,
   `fn_unseen_surface`, `fp_short_or_ambiguous`, `fp_other`).

## 7. Deliverables and checkpoints

| Checkpoint | Deliverable |
|---|---|
| Data freeze (G2) | Eligibility rules, role taxonomy & agreement, `postings.csv`, `extraction_audit.csv`, `corpus_profile.csv` |
| Dictionary v1 (G2) | `skill_dictionary_v1.csv`, alias collision check, M1 baseline run |
| Gold freeze (G3) | Annotation guide, double-label IAA (`split_manifest.json`), frozen `train.jsonl` / `dev.jsonl` / `test.jsonl` |
| Model freeze (G4) | Multi-model benchmark (`eval_summary.csv`, `supervised_eval_summary.csv`, `zeroshot_eval_summary.csv`), frozen primary checkpoint, full-corpus extraction |
| Analysis freeze (G5) | RQ1 `skill_prevalence.csv`, RQ2 `skill_pairs.csv`, RQ3 `skill_location_prevalence.csv`, source/platform caveats |
| Submission (G6) | Reproducible CLI commands, final report, slides, README, and aggregate-only public tables |

## 8. Reproducible commands

### 8.1 Environment setup and fictional demo

```bash
pip install -e ".[ml]"        # BiLSTM-CRF, PhoBERT-v2, XLM-R, ESCOXLM-R
pip install -e ".[zeroshot]"  # optional: GLiNER zero-shot probe
python -m unittest -q         # run the full test suite
python -m skillmining.demo    # fictional M1 + statistical CRF demo
```

### 8.2 Extract 2025–2026 postings and run M1 corpus analysis

```bash
python src/data_preprocessing/extract_meaningfull.py --from-year 2025 --to-year 2026

python -m skillmining.skills.analyze \
  --postings data/processed/postings.csv \
  --dictionary data/private/skill_dictionary_v1.csv \
  --roles data/private/role_labels_v1.csv \
  --min-location-postings 30 \
  --output-dir data/processed/m1_analysis_v1
```

### 8.3 Prepare annotations, check IAA, and freeze splits

```bash
python -m skillmining.skills.phobert prepare-data \
  --from-postings data/processed/postings.csv \
  --roles data/private/role_labels_v1.csv \
  --dictionary data/private/skill_dictionary_v1.csv \
  --sample-size 250 \
  --seed 42 \
  --output-dir data/private/annotation_v1

python -m skillmining.skills.phobert prepare-data \
  --annotations data/private/annotation_v1/gold_adjudicated.jsonl \
  --second-annotator data/private/annotation_v1/double_annotator_b.jsonl \
  --seed 42 \
  --output-dir data/private/splits_v1
```

### 8.4 Run the unified multi-model RQ4 benchmark (or individual models)

```bash
# Run M1 + CRF + BiLSTM-CRF + PhoBERT + XLM-R + ESCOXLM-R + GLiNER on identical splits
python -m skillmining.skills.benchmark \
  --models m1_dictionary crf bilstm_crf phobert xlmr esco_xlmr gliner \
  --train data/private/splits_v1/train.jsonl \
  --dev data/private/splits_v1/dev.jsonl \
  --test data/private/splits_v1/test.jsonl \
  --eval-test \
  --dictionary data/private/skill_dictionary_v1.csv \
  --pretrained-vectors data/private/cc.vi.300.vec \
  --seed 42 \
  --output-dir data/private/benchmark_v1
```

Individual model CLIs can also be run standalone:

```bash
# M2a: Statistical Linear-Chain CRF (stdlib only)
python -m skillmining.skills.crf train --train data/private/splits_v1/train.jsonl --dev data/private/splits_v1/dev.jsonl --output-dir data/private/m2a_crf_v1

# M2b: Neural CharCNN + fastText + BiLSTM-CRF
python -m skillmining.skills.bilstm_crf train --train data/private/splits_v1/train.jsonl --dev data/private/splits_v1/dev.jsonl --pretrained-vectors data/private/cc.vi.300.vec --output-dir data/private/m2b_bilstm_v1

# M3 / M4 / M4-ext: PhoBERT-v2, XLM-RoBERTa, or ESCOXLM-R via --preset
python -m skillmining.skills.phobert train --preset phobert-base-v2 --train data/private/splits_v1/train.jsonl --dev data/private/splits_v1/dev.jsonl --output-dir data/private/m3_phobert_v1
python -m skillmining.skills.phobert train --preset xlm-roberta-large --train data/private/splits_v1/train.jsonl --dev data/private/splits_v1/dev.jsonl --output-dir data/private/m4_xlmr_v1
python -m skillmining.skills.phobert train --preset esco-xlm-roberta-large --train data/private/splits_v1/train.jsonl --dev data/private/splits_v1/dev.jsonl --output-dir data/private/m4_escoxlmr_v1

# M5: Read-only zero-shot GLiNER probe
python -m skillmining.skills.gliner_probe evaluate --gold data/private/splits_v1/test.jsonl --dictionary data/private/skill_dictionary_v1.csv --output-dir data/private/m5_gliner_v1
```

### 8.5 Extract full-corpus mentions with the chosen model and compute RQ1–RQ3

```bash
python -m skillmining.skills.phobert predict \
  --checkpoint data/private/m3_phobert_v1/best_model \
  --postings data/processed/postings.csv \
  --dictionary data/private/skill_dictionary_v1.csv \
  --roles data/private/role_labels_v1.csv \
  --output-dir data/processed/m3_mentions_v1

python -m skillmining.skills.analyze \
  --postings data/processed/postings.csv \
  --mentions data/processed/m3_mentions_v1/skill_mentions.csv \
  --roles data/private/role_labels_v1.csv \
  --min-location-postings 30 \
  --output-dir data/processed/m3_analysis_v1
```
