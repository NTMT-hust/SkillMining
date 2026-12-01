# Data collection protocol

Version 0.9, 2026-11-16. One person, Tuan Anh, collects all the data.

| Site | How | What |
|---|---|---|
| ITviec | `crawl` command | Every posting in the IT job list (597 in wave 1) |
| TopDev | `crawl` command | Postings in the IT category plus Business Analyst titles (89 of 5,039 in wave 1) |
| Wayback Machine (web.archive.org) | `archive` command | Copies of ITviec postings (all) and TopDev postings (Business Analyst titles) captured in 2025–2026 that are no longer on the boards |

CareerLink, VietnamWorks, CareerViet, TopCV, JobsGO and the other boards checked are not collected (see
`docs/source_register.md`).

## 1. Rules

The `crawl` command enforces these by itself:

- one request at a time, at least 5 seconds apart;
- a user agent that names the project;
- robots.txt is read first and obeyed;
- public listing and posting pages only: no login, no cookies;
- a 403, a 429, a server error or a block page stops the run at once.

Your part: when a run stops because the site refused a request, do not retry that day, and
write it down in `docs/decisions.md`. Never try another network, a VPN or a browser disguise.
Never put anything from `data/` on GitHub or in a chat; it goes to the team's private drive only.

## 2. Steps

Run every command from the root of the repository. Python 3.11 or newer is the only requirement
(`python` on Windows, `python3` on Linux and macOS).

**Step 1. Check the tools (once).**

```bash
python3 -m unittest -q
```

The last line must be `OK`.

**Step 2. Trial: 20 postings per site (about 5 minutes).**

```bash
python3 -m skillmining.collect crawl --source itviec --wave pilot --who tuananh --limit 20
python3 -m skillmining.collect crawl --source topdev --wave pilot --who tuananh --limit 20
python3 -m skillmining.collect manifest
python3 -m skillmining.collect probe
```

Go on only if `manifest` shows no errors and `probe` says `PASS` for every site.

**Step 3. Main run.**

```bash
python3 -m skillmining.collect crawl --source itviec --wave w1 --who tuananh    # about 1 hour
python3 -m skillmining.collect crawl --source topdev --wave w1 --who tuananh    # about 40 minutes
```

Keep the computer awake and online. `Ctrl+C` stops safely. Running the same command again
continues: it rereads the listing pages (28 minutes on TopDev) and fetches only the postings
that are not saved yet. The 40 trial postings are kept and not fetched again.

**Step 4. Check.**

```bash
python3 -m skillmining.collect manifest
python3 -m skillmining.collect probe
```

`manifest` writes `data/manifest.csv` (one row per page) and `data/collection_log.csv` (one row
per run). Expect no errors, and in `probe` at least 95% for title, description and location.

**Step 5. Upload** the whole `data/raw` folder and the two CSV files to the team drive.

**Step 6. Second wave (14 December).** Run the two commands of step 3 with `--wave w2`. Only
postings that appeared after the first wave are fetched. Then repeat steps 4 and 5.

## 3. When a run stops early

The command prints `STOPPED EARLY` and the reason. What was saved stays saved. A line starting with `NOTE:` means the listing showed clearly fewer postings than the site says it has; run the same command again later.

| Reason | What to do |
|---|---|
| `HTTP 403` or `HTTP 429` | The site refused. Stop for the day, note it in `docs/decisions.md`, try again the next day |
| `block page` | The site showed a robot check or a blocked-access page. Do not run the command on that site again: note it in `docs/decisions.md` and tell the team. The team does not get around robot checks |
| `posting pages in a row carried no job data` | The site served something else in place of postings. Open one of the listed addresses in a browser; if it shows a robot check, treat it as `block page` |
| `HTTP 5xx` | The site has a problem. Run the same command again an hour later |
| `listing page N came back without postings` | The site served an empty list for a while (seen on TopDev). The postings found before that are saved. Run the same command again an hour later |
| `network error` | Check your connection, then run the same command again |
| `robots.txt does not allow` | The site changed its rules. Do not collect it; tell the team |
| `interrupted by the user` | You pressed `Ctrl+C`. Run the same command again to continue |

## 4. What ends up in `data/`

```
data/
  manifest.csv              one row per saved page
  collection_log.csv        one row per run
  raw/<site>/<wave>/census/tuananh-01/
      <posting id>.html     the page exactly as the server sent it
      _frame-page-001.html  the listing pages that were read
      _index.csv            every posting seen on the listing, and whether it was wanted
      _fetch_log.jsonl      URL and time of every saved page
      _batch.json           settings of the run
```

Main columns of `manifest.csv`: `source`, `source_job_id`, `wave` (the key of a posting), `file`,
`sha256`, `url`, `saved_at`, `method` (`script` or `manual-singlefile`), `status` (`ok`,
`duplicate` or `error`). Both CSV files are rebuilt from `data/raw` on every run; nobody edits
them by hand.

## 5. Postings from the Wayback Machine

A board lists open postings only. To cover 2025–2026, postings that have left the boards are
read from the Internet Archive's copies. The requests go to web.archive.org, not to the boards,
under the same rules: one at a time, 5 seconds apart.

```bash
python3 -m skillmining.collect archive --source topdev --who tuananh --from-year 2025 --to-year 2026   # about 40 minutes
python3 -m skillmining.collect archive --source itviec --who tuananh --from-year 2025 --to-year 2026   # about 11 hours
```

Run one command at a time. The command reads the archive's index for each year (kept in the
batch folder as `_frame-index-<year>.txt`), then saves the earliest copy of every posting that
is not in `data/raw` yet, Business Analyst titles first. `Ctrl+C` stops safely and the same
command continues. When the archive answers 503 or drops the connection, the command waits
and asks again up to 3 times, then stops; run it again later. A 429 stops it at once. A 403 on one copy means the archive does not serve that copy: it is
skipped. Three 403 answers in a row stop the run.

These pages go to the wave `archive`. In `manifest.csv` their `method` is `archive` and
`saved_at` is the time the archive captured the page, not the time of the download.

Limits to state in every report that uses this wave:

- The archive holds the pages it happened to visit, not every posting of a period. Coverage
  differs a lot between months, so counts per month do not measure demand over time.
- The capture date is not the posting date, and a copy can show a posting that had already
  expired. Use `datePosted` from the page and keep only 2025–2026.
- For TopDev only Business Analyst titles are taken, because the category of a posting is
  not in its address and most of the board is not IT.

## 6. Sources that are not collected

CareerLink, VietnamWorks, CareerViet, TopCV, JobsGO and the other boards checked are not
collected (see `docs/source_register.md`). If ITviec and TopDev together give fewer than 150
Business Analyst postings, the team reports the shortfall as a limit of the study.

## 7. Known limits

- The waves `w1` and `w2` hold only postings that are online on the days of collection. Older
  postings come from the Wayback Machine (section 5), with uneven coverage.
- The listing can shift while the crawler reads it, so a few postings may be missed in one run;
  running the command again picks them up.
- TopDev's category comes from the listing page. A posting in another category is collected
  only when its title is a Business Analyst title.
- ITviec's posting ID is the slug in the URL, because the site shows no separate number.
- Salary is often hidden: in wave 1 about 20% of the postings on ITviec and on TopDev show a
  numeric salary, below the 40% needed to describe it.
- CareerLink was tried and dropped on 2026-11-15: after about 43 requests in 7 minutes the
  site answered with a robot check and then blocked the IP address. The crawler for it was
  removed. What was saved (27 postings and 92 block pages) is outside the dataset, in
  `data/quarantine/careerlink-dropped/`.
- TopDev is now a general job board: only 87 of its 5,039 postings were in the IT category on
  2026-11-15, so nearly all IT postings in the data come from ITviec.
- TopDev leaves the responsibilities and requirements out of its JSON-LD description.
  The parser reads them from the page body, so `probe` shows the full description length.
- Business Analyst postings: about 48 in wave 1, below the minimum of 150. With the
  `archive` wave there are 727 with a Business Analyst title among 8,128 postings dated
  2025–2026 (2026-11-17).
