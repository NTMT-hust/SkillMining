# SkillMining — Execution plan (summary of version 2.0)

Updated 2026-11-15. The full plan is the Claude Docs document (written in Vietnamese):
https://claude.ai/artifact/PosLj8hyDFcNC9zaVUvGfZ

This file only tells people who open the repo where the plan is. Version 1.0 (2026-10-27) is
superseded. When the two disagree, the Claude Docs document is correct.

## Summary

- **Scope:** the four research questions RQ1–RQ4 of `report/proposal.tex`. A snapshot study of
  late 2026; the 2020–2025 dimension is dropped.
- **Time:** 7 weeks, 2026-11-16 to 2027-01-03. The deadline is an assumption based on the
  proposal's 9-week schedule, pending the supervisor's confirmation.
- **Collection:** Tuan Anh collects alone with the `crawl` command (one request per 5 seconds):
  all IT postings on ITviec and TopDev. Steps are in `docs/collection_protocol.md`.
- **Sources:** ITviec and TopDev by script, plus Wayback Machine copies of their 2025–2026 postings (`archive` command, wave `archive`; decided 2026-11-16). VietnamWorks was dropped on 2026-11-16. CareerLink was tried and dropped (robot check and IP block on 2026-11-15). CareerViet
  (robots.txt) and TopCV (403) stay out.
- **Targets:** IT ≥ 1,200 and BA ≥ 150 unique postings (goals 2,000 and 250); a gold set of
  200–300 postings.
- **Data:** raw HTML, posting text and the gold set never go into this repository.

## Gates

| Gate | Date | Content |
|---|---|---|
| G1 | 2026-11-22 | Wave 1 collected and checked; collection report; supervisor's confirmation filed |
| G2 | 2026-12-06 | Data v1 frozen; role classification; skill dictionary v1.0 |
| G3 | 2026-12-13 | Gold set frozen |
| G4 | 2026-12-20 | Models frozen; extraction on all data |
| G5 | 2026-12-27 | Results for RQ1–RQ3 frozen |
| G6 | 2027-01-03 | Report, slides and README submitted |

## To finish in the week 16–22 November

- [ ] Trial crawl of 20 postings per site, then the main crawl of ITviec and TopDev (Tuan Anh, 20/11).
- [ ] Collection report: postings per site, IT and BA counts, field coverage (Tuan Anh, 22/11).
- [ ] Fix the public repo: make it private, or remove `Ref/sample_projects` and LaTeX build files (Tri, 17/11).
- [ ] Ask the supervisor for the deadline, grading format and report language (Tuan Anh, 19/11).
- [ ] Send the supervisor a note on the scope change, dropping "2020–2025" (Tuan Anh, 19/11).
- [ ] File the supervisor's written confirmation of the course approval in `docs/decisions.md` (Tuan Anh, 22/11).
- [ ] Decide whether Product Owner and Data Analyst count as BA, IT, or neither (An, 22/11).
- [ ] Everyone reports how many hours per week they can really work (whole team, 22/11).
