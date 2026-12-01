# SkillMining

Course project for Web Mining (IT4868), Hanoi University of Science and Technology,
semester 2026.1: skill demand in Vietnam's IT and Business Analyst job postings.

- Official proposal: `report/proposal.tex`
- Execution plan: `docs/project_plan.md`
- Data collection protocol: `docs/collection_protocol.md`
- Source register (terms of each job board): `docs/source_register.md`
- Decision log: `docs/decisions.md`

## Data

This repository contains no data. Raw HTML, posting text and the gold set live on the team's
private drive; git ignores the `data/` folder. The team publishes aggregate numbers only.

## Quick start

Python 3.11 or newer; nothing extra to install.

```bash
python -m unittest -q                      # run the tests
python -m skillmining.collect --help       # the collection kit
```

The collection commands never send a request to a job board: they only read pages that team
members saved themselves in a browser. Usage is described in `docs/collection_protocol.md`.
