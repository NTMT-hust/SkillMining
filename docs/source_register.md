# Source register

Updated 2026-11-15. Owner: Tri (WP-1.2).

This register records what the team has read on each job board and what it concludes the team
may do. The proposal's rule: scripts only where the terms permit them; if unclear, treat it as
not allowed unless the supervisor or the site agrees in writing. The conclusions below are the
team's reading, not legal advice; the supervisor decides.

Update 2026-11-15: the team treats permission as settled for this course project (see `docs/decisions.md`). The rules below that are not about permission still hold: public pages only, no login, no CAPTCHA or rate-limit bypass, a delay of at least 5 seconds, stop on 403/429.

The pages were downloaded and read with a tool on 2026-11-15. Before the G1 meeting (22/11),
a team member must reopen every link in a browser and confirm the wording. The terms are in
Vietnamese except ITviec's; the quotes below are English translations of the original text.

## Summary

| Site | Saving pages by hand | Scripts | Still to do |
|---|---|---|---|
| TopDev | Allowed: reasonable number, internal use | Allowed under path B limits (course approval) | None |
| VietnamWorks | Not used | Not used: the result list needs JavaScript; dropped on 2026-11-16 as too complicated | None |
| ITviec | Allowed (course approval; robots.txt allows) | Allowed under path B limits (course approval) | None |
| CareerViet | Not used | No: robots.txt blocks `/vi/jobs/*`, terms forbid crawlers | Fallback source only |
| TopCV | No conclusion yet | No: the team does not bypass technical barriers | Read the terms in a browser |
| CareerLink | Not used | No: on 2026-11-15 the site answered the script with a robot check, then blocked the IP address | None: dropped |
| Wayback Machine (web.archive.org) | Not used | Allowed: public archive with no robots.txt; `archive` command, one request per 5 s, stops on 403/429 | State the source and its uneven coverage in reports |
| JobsGO | Not used | No: terms forbid robots and automatic devices without written permission | Only with JobsGO's written permission |

## TopDev

- Terms: https://topdev.vn/term-of-services (section on intellectual property rights).
- Content: users may "(iii) make and distribute a reasonable number of copies of the content,
  in whole or in part, in printed or electronic form, for internal use"; the source and URL
  must be kept; commercial exploitation is forbidden.
- robots.txt: allows job pages.
- No clause specifically about automated tools was found.
- Conclusion: manual saving within the team's own cap (1,500 pages) is internal use of a
  reasonable number of copies. Scripts: unclear, so permission is needed.
- Script trial 2026-11-15: listing pages (`/jobs/search?page=N`, 15 postings each, with the
  category of every posting) and posting pages are plain HTML with JSON-LD. The first
  listing pages are mostly IT postings, but the full listing read on the same day has only 87
  of 5,039 postings in the IT category (4,000 are in a sales and banking category).
- Note 2026-11-15: the site has widened to many industries under the name Saramin. The figure
  "5039 positions" on the listing page covers all industries. Salary is hidden behind a login.

## VietnamWorks

- Terms: https://www.vietnamworks.com/thoa-thuan-su-dung
- Content: the same clause (iii) as TopDev. Plus a section on misuse: "Any abuse and/or use of
  the VietnamWorks website that deviates from the purpose of recruitment and job seeking …
  may be considered a violation".
- robots.txt: no file (HTTP 404).
- No clause specifically about automated tools was found.
- Script trial 2026-11-15: posting pages carry their content in JavaScript data, not in the
  HTML, and the result list is loaded by JavaScript. The crawler does not support this site.
- Sitemap check 2026-11-15 (6 requests, 5 seconds apart): `/sitemap.xml`, `/sitemap_index.xml`
  and `/sitemap` all answer 404. A search page (`/viec-lam?q=...&page=2`) contains no posting
  links in its HTML; the home page links only about 100 featured postings. So there is no
  public list of posting addresses that a script could read.
- Script trial 2026-11-16 (6 requests in all, at least 5 seconds apart): a posting page answers the
  crawler's user agent with HTTP 200 and no robot check. It has no JSON-LD, but the data it
  carries for its scripts holds the whole posting (title, description, requirements, skills,
  location, dates, salary when shown). So postings are fetched by script once a person has
  saved the result pages that list them (see `docs/decisions.md`). The trial is too small to
  show whether the site blocks a longer run; the crawler stops at the first block page.
- Conclusion: on quantity, same as TopDev. Research is not job seeking, so the supervisor must
  confirm, or the site must agree, before the main wave. The 30-posting pilot still goes ahead.

## ITviec

- Terms: https://itviec.com/blog/terms-and-conditions/ (section 2.2);
  operating regulations: https://itviec.com/blog/quy-che-hoat-dong-cua-itviec/
- Content: "Other than insofar as necessary for reasonable personal use of the website, its
  content may not be retrieved, displayed, modified, copied, printed, sold, downloaded …
  or transmitted in any way without our prior written consent."
- robots.txt: allows, except `/subscriptions/new`.
- Script trial 2026-11-15: listing pages (`/it-jobs?page=N`, 20 postings each) and posting
  pages are plain HTML with JSON-LD.
- Conclusion: saving hundreds of pages for a dataset goes beyond personal use, so written
  consent is needed for both paths. Contact address in the operating regulations:
  itviec@itviec.com.

## CareerViet

- Terms: https://careerviet.vn/vi/jobseekers/use (the sections on use of site content and on
  specific restrictions were read in full on 2026-11-15).
- Content:
  - "The Company permits you to view and access a single copy of the content … solely for
    your personal, non-commercial use."
  - The site "may only be used for lawful purposes by individuals seeking jobs and career
    information and by businesses seeking candidates. The Company specifically prohibits use
    of this site for any other purpose".
  - Forbids using "data crawlers, robots" or similar tools to browse the site, other than the
    site's own search tools and ordinary web browsers.
- robots.txt: blocks `/vi/jobs/*` and `/api/*` for all bots.
- Conclusion: scripts are explicitly forbidden. Manually saving many pages also exceeds "a
  single copy", so it needs written consent. A fallback source, not part of wave 1.

## TopCV

- Terms: not read yet. The site answers non-browser access with HTTP 403.
- robots.txt: allows job pages; blocks CV and private paths.
- Conclusion: none yet. To do: read the terms in a browser (Tri, due 18/11). Because the site
  blocks automated access with a technical barrier, the team does not use scripts on TopCV.

## CareerLink

- Terms: https://www.careerlink.vn/thoa-thuan-su-dung (read with a tool on 2026-11-15).
- Content: copying, modifying, distributing or commercially exploiting CareerLink's interface,
  source code, editorial content, name and logo needs written consent. Unauthorised
  collection of other users' personal information is forbidden. No clause about automated
  tools was found.
- robots.txt: allows listing and posting pages; blocks account areas and `_rsc=` requests.
- Script trial 2026-11-15 (8 requests): listing pages are plain HTML, 50 postings each, with
  `?page=N`. "IT - software" (`/viec-lam/cntt-phan-mem/19`) has 418 postings, "IT - hardware /
  network" (`/viec-lam/it-phan-cung-mang/130`) has 190, and a search for "business analyst"
  returns 22. Posting pages (`/tim-viec-lam/<slug>/<id>`) carry JSON-LD with title, full
  description including requirements, location, dates and salary. Many employers are
  manufacturers, so some postings are factory IT or PLC roles.
- Added as the third scripted source on 2026-11-15, on the reading that its position is the
  same as ITviec's.
- Incident 2026-11-15, 22:01 to 22:58: the trial run (22 requests) passed. In the main run,
  after 14 listing pages and 6 postings (about 43 requests in 7 minutes in all), posting
  pages came back as a page titled "CareerLink" asking the visitor to confirm they are not a
  robot. After 51 of those, the site answered "access temporarily blocked: suspicious
  activity from your IP address". The crawler recognised neither page and went on for 41 more
  requests until it was stopped by hand. The script trial above used too few requests to
  meet the robot check.
- Conclusion: the site has a technical barrier against automated access at this volume.
  Requesting more slowly to stay under the barrier would be getting around a robot check,
  which the team does not do. CareerLink was dropped as a source the same day and its
  crawler removed (see `docs/decisions.md`).

## JobsGO

- Terms: https://jobsgo.vn/doc/terms (a PDF, version 2.0, read with a tool on 2026-11-15).
- Content: forbids "using robots, spiders and/or any automatic device, and/or manually
  monitoring and collecting the website's material for any reuse without the prior written
  permission of JobsGO".
- robots.txt: allows listing and posting pages.
- Script trial 2026-11-15 (3 requests): the IT listing
  (`/viec-lam-cong-nghe-thong-tin.html?page=N`, 50 postings each) shows 1,183 postings; posting
  pages are plain HTML with complete JSON-LD.
- Conclusion: technically the largest readable source, but the terms forbid it explicitly, as
  CareerViet's do. Not used unless JobsGO agrees in writing.

## Other boards checked on 2026-11-15

One robots.txt, one home page and at most three more pages were read on each site, 5 seconds
apart, with the crawler's user agent.

| Site | Finding | Usable by script |
|---|---|---|
| Joboko (vn.joboko.com) | Plain HTML with JSON-LD, but the terms forbid "bot/crawler/scrape" | No |
| ITNavi (itnavi.com.vn) | 485 IT postings; the list loads 10 at a time by JavaScript and posting pages have no JSON-LD | No |
| Vieclam24h (also MyWork, ViecTotNhat) | 317 IT software postings; the listing HTML has no posting links | No |
| Timviec365 | Plain HTML with JSON-LD, but descriptions are short and lack requirements; mixed quality | Not worth it |
| Devwork | About 100 postings, many for work in Japan | Not worth it |
| NodeFlair | robots.txt carries the signal `ai-train=no`; the project trains models | No |
| Glints | robots.txt blocks the job search pages | No |
| 123job | General board with no IT listing found | No |
| JobStreet Vietnam | Answered 403 to the first request | No |

