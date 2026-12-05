# SkillMining

Course project for Web Mining (IT4868), Hanoi University of Science and Technology,
semester 2026.1: skill demand in Vietnam's IT and Business Analyst job postings.

- Official proposal: `report/proposal.tex`
- Execution plan: `docs/project_plan.md`
- Data collection protocol: `docs/collection_protocol.md`
- Source register (terms of each job board): `docs/source_register.md`
- Decision log: `docs/decisions.md`
- Detailed analysis & multi-model plan: `docs/analysis_plan.md`

## Data

This repository contains no data. Raw HTML, posting text, BIO annotations, model
checkpoints, and mention-level logs live on the team's private drive; git ignores
the `data/` folder. The team publishes aggregate numbers only.

## Implemented extraction models (`skillmining/skills/`)

| Tier | Module | Method | Dependencies |
|---|---|---|---|
| **M1** | `skillmining.skills.dictionary` | Boundary-aware bilingual dictionary matcher | Python stdlib |
| **M2a** | `skillmining.skills.crf` | Feature-based Linear-Chain CRF | Python stdlib |
| **M2b** | `skillmining.skills.bilstm_crf` | CharCNN + fastText + BiLSTM-CRF | `.[ml]` (`torch`) |
| **M3** | `skillmining.skills.phobert` (`--preset phobert-base-v2`) | PhoBERT-v2 BIO token classifier | `.[ml]` (`torch`, `transformers`) |
| **M4 / ext.** | `skillmining.skills.phobert` (`--preset xlm-roberta-large` / `esco-xlm-roberta-large`) | XLM-RoBERTa & ESCOXLM-R BIO classifiers | `.[ml]` (`torch`, `transformers`) |
| **M5** | `skillmining.skills.gliner_probe` | Pretrained GLiNER zero-shot span NER probe | `.[zeroshot]` (`torch`, `gliner`) |

## Quick start

Python 3.11 or newer. Collection, M1 dictionary matching, M2a statistical CRF,
BIO data preparation, and RQ4 evaluation run on the Python standard library alone:

```bash
python -m unittest -q                           # run the test suite
python -m skillmining.collect --help            # the collection kit
python -m skillmining.demo                      # fictional M1 + CRF evaluation demo
python -m skillmining.skills.analyze --help     # RQ1-RQ3 corpus demand analysis
python -m skillmining.skills.crf --help         # M2a statistical Linear-Chain CRF
python -m skillmining.skills.bilstm_crf --help  # M2b neural CharCNN + BiLSTM-CRF
python -m skillmining.skills.phobert --help     # M3/M4 PhoBERT, XLM-R, ESCOXLM-R
python -m skillmining.skills.gliner_probe -h    # M5 zero-shot GLiNER probe
python -m skillmining.skills.benchmark --help   # unified multi-model benchmark
python -m skillmining.skills.eval --help        # RQ4 exact/overlap span evaluation
```

Install optional neural dependencies when running deep-learning or zero-shot models:

```bash
pip install -e ".[ml]"        # BiLSTM-CRF, PhoBERT-v2, XLM-RoBERTa, ESCOXLM-R
pip install -e ".[zeroshot]"  # GLiNER zero-shot span probe
```

See `docs/analysis_plan.md` for BIO schemas, posting-disjoint split rules,
model configurations, and reproducible commands for RQ1–RQ4.

For LLM-assisted span labeling (LLM decides labels; code handles input,
validation, BIO conversion, and output), see `docs/llm_annotation.md`.
