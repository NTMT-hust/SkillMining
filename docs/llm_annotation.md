# LLM-assisted skill annotation

This tool uses an LLM only to decide which character spans in a posting are
skills. Python code reads the CSV, splits text into sentences, calls the model,
checks returned spans against the exact input, tokenizes, creates BIO tags, and
writes JSONL plus an audit log. The generated records are marked
`annotation_status: "silver_llm"`; they are not gold labels.

## 1. Choose an approved endpoint

The adapter supports three provider APIs using Python's standard library:

| CLI provider | API / credential | Default model | Local key file |
|---|---|---|---|
| `openai` | OpenAI API key | `gpt-4.1-mini` | `data/private/openai_api_key.txt` |
| `antigravity` | Gemini API key from Google AI Studio | `gemini-3.5-flash-lite` | `data/private/antigravity_api_key.txt` |
| `claude-code` | Anthropic Developer API key | `claude-haiku-5-5` | `data/private/claude_code_api_key.txt` |

Here, “Antigravity key” means a Gemini API key used with Google's Gemini API;
it is not an Antigravity IDE OAuth session. “Claude Code key” means an
Anthropic Developer API key. A Claude Code subscription sign-in is a different
credential and is not read from a key file by this API adapter. The names above
are defaults; override the model with `--model` if your account uses another
model. No posting text is sent anywhere except the selected provider. For
private postings, confirm the service is approved by your team/institution
before running it. Do not commit keys or send raw postings to an unapproved
service.

Create the local-only key files under `data/private/`. The entire `data/`
directory is ignored by Git. Put each provider's key on one line, without
quotes. Open the relevant file locally to paste a key:

```powershell
New-Item -ItemType Directory -Force data/private | Out-Null
New-Item -ItemType File -Force data/private/openai_api_key.txt | Out-Null
New-Item -ItemType File -Force data/private/antigravity_api_key.txt | Out-Null
New-Item -ItemType File -Force data/private/claude_code_api_key.txt | Out-Null
notepad data/private/openai_api_key.txt
```

Choose the provider when running. The annotator reads the matching key file if
its environment variable is not set: `OPENAI_API_KEY`, `GEMINI_API_KEY`, or
`ANTHROPIC_API_KEY`. Environment configuration overrides the file. The OpenAI
key is sent as a Bearer token, the Gemini key in `x-goog-api-key`, and the
Anthropic key in `x-api-key`; keys are never printed or written to outputs.

## 2. Create role labels first (no LLM)

Before the skill-label pilot, classify roles from the posting titles with the
deterministic title rules. This writes `IT`, `BA`, `both`, `other`, or
`uncertain`, along with the matched cues, to a private CSV:

```powershell
$env:PYTHONPATH = "src/model"
python -m skillmining.skills.role_rules `
  --postings data/postings.csv `
  --output data/private/role_labels_rules_v1.csv
```

The rules deliberately leave boundary titles such as Data Analyst, Product
Owner, and Project Manager uncertain. Review the output before using it for
role comparisons. These labels are provisional, not human-adjudicated gold.

## 3. Run a pilot

From the repository root, first make the source package importable in the
current PowerShell session, then label a few postings:

```powershell
$env:PYTHONPATH = "src/model"
python -m skillmining.skills.llm_annotate --provider antigravity `
  --postings data/postings.csv `
  --roles data/private/role_labels_rules_v1.csv `
  --output-dir data/private/llm_annotation_pilot `
  --max-postings 20
```

Use `--provider antigravity` or `--provider claude-code` to use the other key
files. Each provider has its own default model and native API request format.
Use `--model MODEL_ID` to choose another model. The code makes one labeling API
request per posting, so pilot first and check provider usage/billing before
processing the full corpus.

Inspect `llm_annotations.jsonl` against the source postings. Check missed spans,
false positives, exact boundaries, Vietnamese/English text, and multiword
skills. Adjust the prompt in `src/model/skillmining/skills/llm_annotate.py` if
the team changes the definition of a skill. Only after the pilot looks
acceptable, run the full corpus with a new output directory and without
`--max-postings`.

## 4. Outputs

- `llm_annotations.jsonl`: one sentence per line in the project's BIO schema;
  the text is included because offsets and labels must be auditable.
- `llm_annotation_audit.jsonl`: one record per processed posting with row
  number, status, sentence/span counts, and any error. It does not duplicate
  posting text.

Invalid offsets (out of range or whose substring differs from the model's
claimed text) are discarded in code. Overlapping spans are resolved
deterministically. Failed postings are recorded in the audit and processing
continues. Review failures and a sample of successful outputs before analysis.

The JSONL is deliberately marked `silver_llm`. Human review and adjudication
are required before relabeling records as `gold` or using them for supervised
evaluation. Keep the machine output and reviewed gold file separate.

## 5. Resume and pilot options

`--max-postings N` limits a run to N postings for a pilot. To continue after a
stopped run, use `--start-row N`, where N is the zero-based data-row index (the
header is not counted), and reuse the same output directory; the tool appends
to its output files when `--start-row` is nonzero. Use the last audited
`input_row` plus one as the next start row. Do not resume from an earlier row,
or duplicate records will be appended.

Override the provider's endpoint and model without editing code (the custom
endpoint must accept that provider's native request format):

```powershell
$env:SKILLMINING_LLM_ENDPOINT = "https://approved.example/v1/chat/completions"
$env:SKILLMINING_LLM_MODEL = "approved-model-name"
$env:SKILLMINING_LLM_API_KEY = "..."
```

The command also accepts `--api-key-file` and `--api-key-env` if you keep a key
elsewhere or use a different environment variable. Never add a key to source
code, examples, or version control.

## 6. Scope and limits

The LLM decides span labels only. It does not assign canonical taxonomy IDs,
change source text, select postings, or write files. This first version asks
for a single `skill` span type, so it does not distinguish hard skills from
soft skills. The prompt is a labeling policy and should be reviewed by the
team. A reviewed representative gold sample is still needed to estimate
quality.

### Add role labels to an existing BIO file

To add the rule-based roles to an existing BIO JSONL without making new LLM
calls, pass both annotation paths. The original is preserved and the enriched
copy goes to a new file:

```powershell
python -m skillmining.skills.role_rules `
  --postings data/postings.csv `
  --output data/private/role_labels_rules_v1.csv `
  --annotations data/private/llm_annotation_pilot/llm_annotations.jsonl `
  --annotations-output data/private/llm_annotation_pilot/llm_annotations_with_title_roles.jsonl
```

Use the generated mapping with `--roles` for future annotation runs.
