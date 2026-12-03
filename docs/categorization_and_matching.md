# LLM Job Archetype Classifier and Application Matching

Technical documentation for `categorize_job_postings_w_llm.py` — Windows / Visual Studio Code.

## 1. Workflow overview

The script assigns each job posting exactly one of eight data science and AI role archetypes using the OpenAI Responses API and structured JSON output. It evaluates functional accountability, advertised title, seniority, management responsibilities and direct reports. Ambiguous cases receive automated review and, where necessary, adjudication. The classifier output is an Excel-compatible CSV with separate functional and management evidence. By default, a local two-pass matching engine enriches `data/Job Applications (2026) - Applications.csv`, retaining rows with nonblank Date, Company, and Position Name and adding classification and link evidence.

The execution order is: load `.env` and configured defaults, parse and validate
runtime options, merge postings, parse the combined input, then either reuse
saved classifications for matching or classify with the SQLite cache. Completed
classification results are written to CSV before matching against the configured tracker.

## 2. Requirements

- Python available in the selected environment; examples use PowerShell. VS Code is optional.
- Python 3.9 or newer (a currently supported Python release is recommended).
- The `openai` Python package (classification), `python-dotenv` (loading `.env`), `pypdf` and `python-docx` (automatic merge), `rapidfuzz`, `scipy` and `numpy` (matching), internet access and an API account with billing and access to a compatible model supporting Responses API structured outputs.
- An OpenAI API key stored as `OPENAI_API_KEY` in the project-root `.env` file. A ChatGPT subscription alone does not provide API credits.

## 3. Startup configuration and project files

Use the existing project environment and run commands from the project root. The merger generates the combined input in `data/` automatically; no manual source-file assembly is required.

```text
Job Search/
  categorize_job_postings_w_llm.py
  extract_txt_from_job_postings.py
  docs/categorization_and_matching.md
  data/company_aliases.json                       # supplied; required for matching
  data/cache/job_classification_cache.sqlite      # saved categorization cache
  .env                                             # local OpenAI API credentials
  .gitignore
  data/job_archetypes_llm.csv                      # generated
  data/combined_job_descriptions.txt
  data/Job Applications (2026) - Applications.csv
  data/tracked_jobs_enriched.csv                   # generated
```

The project environment can be reused as configured. On a fresh environment,
install the workflow dependencies once:

```powershell
python -m pip install openai python-dotenv pypdf python-docx rapidfuzz scipy numpy
```

### API credentials in `.env`

The API key is stored in the `.env` file beside
`categorize_job_postings_w_llm.py` in the project root. Its format is:

```dotenv
OPENAI_API_KEY=your_key_here
```

The script already loads this file automatically at startup using
`python-dotenv`, before creating the OpenAI client. It locates `.env` relative
to the script, regardless of the terminal's working directory. The OpenAI SDK
then reads `OPENAI_API_KEY` from the loaded environment. No script edits or
manual key entry in each PowerShell session are required.

An existing `OPENAI_API_KEY` environment variable takes precedence over the
value in `.env`. If authentication uses an unexpected key, check that variable
as well as the file. Optionally include `OPENAI_BASE_URL` in `.env` when using
a trusted compatible endpoint; otherwise omit it to use the SDK default.

Keep `.env` out of version control; it is listed in `.gitignore`. The example
above is a placeholder, not the stored key.

### File defaults

The filename constants at the top of the classifier define the combined input,
classifier output, SQLite cache, aliases, and tracker paths. Relative
paths are resolved from the working directory. `COMBINED_JOB_POSTINGS_FILE`
is both the default merger destination and classifier input. `TRACKER_FILE` defaults to
`data/Job Applications (2026) - Applications.csv`, enabling matching after
classification. Set it to `None` to disable matching. `CLASSIFICATIONS_FILE`
remains disabled by default (`None`).

### Models and reasoning defaults

The defaults below match the constants at the top of the classifier:

| Stage | Model constant | Model | Reasoning effort |
|---|---|---|---|
| Initial classification | `INITIAL_MODEL` | `gpt-6-luna` | `low` |
| Independent review | `REVIEW_MODEL` | `gpt-6.2-sol` | `medium` |
| Adjudication | `ADJUDICATION_MODEL` | `gpt-6.2-astra` | `high` |

The script requires three distinct model IDs. Edit the model constants or
use `--model`, `--review-model`, and `--adjudication-model` to override them.
The current defaults are used automatically; no model variables need to be set.

Keep model and reasoning settings consistent across runs when reusing cached
results or comparing classifications.

### Reasoning effort

Each API request sets `reasoning.effort` explicitly, using the constants at the
top of the script. Reasoning levels are configured through these constants;
there are currently no command-line options for reasoning effort:

| Stage | Constant | Default |
|---|---|---|
| Initial classification | `INITIAL_REASONING_EFFORT` | `low` |
| Independent review | `REVIEW_REASONING_EFFORT` | `medium` |
| Adjudication | `ADJUDICATION_REASONING_EFFORT` | `high` |

These settings are included in the cache key, so changing an effort level
causes classifications to be recomputed for that configuration. See the
[OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning).

## 4. Runtime options and execution

Run commands from the project folder. Input/output filenames, models, and reasoning effort are already configured in the constants. Command-line options are needed only to override defaults or enable optional workflows.

### Command-line reference

| Argument | Default | Purpose |
|---|---|---|
| `source` | `data/combined_job_descriptions.txt` | Input text file |
| `-o`, `--output` | `data/job_archetypes_llm.csv` | Output CSV path |
| `--model` | `gpt-6-luna` | Primary model ID |
| `--review-model` | `gpt-6.2-sol` | Independent review model ID |
| `--adjudication-model` | `gpt-6.2-astra` | Adjudication model ID |
| `--threshold` | 85 | Review when initial confidence is below this value (0–100) |
| `--review-all` | Off | Independently review every posting |
| `--refresh` | Off | Bypass cache reads and replace cached results |
| `--cache` | `data/cache/job_classification_cache.sqlite` | SQLite cache path |
| `--limit` | All | Process first N postings; N must be positive |
| `--dry-run` | Off | Merge and parse without API calls or CSV generation |
| `--skip-merge` | Off | Reuse existing combined source without merging |
| `--merge-folder` | Merger default | Override the posting directory for the merge step |
| `--tracker` | `data/Job Applications (2026) - Applications.csv` | Original application tracker CSV; matching enabled by default |
| `--tracker-output` | `data/tracked_jobs_enriched.csv` | Enriched tracker destination |
| `--aliases` | `data/company_aliases.json` | Company alias groups loaded exclusively from JSON |
| `--classifications` | None | Existing classifier CSV; requires tracker and skips API calls |
| `-h`, `--help` | — | Display command help |

Source, output and cache paths must be distinct. Parent directories must already exist, except the cache directory, which is created automatically. A limited run writes only the selected postings, so use a separate test output filename.

### Test ten postings

```powershell
python categorize_job_postings_w_llm.py --limit 10 --review-all -o data/test_classifications.csv --tracker-output data/test_tracked_jobs_enriched.csv
```

This limited run writes both test classification and test enriched-tracker CSVs, leaving the full-run outputs untouched. Inspect management status, evidence and uncertainty. This is a paid API test. Using `--review-all` here allows reuse of the ten results in the baseline below.

### Full baseline and subsequent updates

```powershell
python categorize_job_postings_w_llm.py --review-all
```

The recommended baseline independently reviews every posting. After appending new postings, rerun exactly the same command. Close the output CSV in Excel before running. The script rewrites `data/job_archetypes_llm.csv` and `data/tracked_jobs_enriched.csv`, using cached classifications where available.

For lower-cost ambiguity-only review, omit `--review-all`; note that this changes the cache key and will cause previously reviewed postings to be classified again under the new settings.

## 5. Merge postings and validate input

`COMBINED_JOB_POSTINGS_FILE` at the top of the classifier defaults to
`data/combined_job_descriptions.txt`. It sets both the merge function's default
output and the classifier's default input; the positional `source` argument
overrides this path at runtime.

Before reading the source, the classifier checks whether posting inputs have
changed. It runs `extract_txt_from_job_postings.py` only when needed, including during
dry runs and matching-only runs. The merger writes to
the classifier's selected source path. It uses its configured posting directory
unless you pass `--merge-folder "path/to/postings"`.

To reuse the current combined text without merging, pass `--skip-merge`:

```powershell
python categorize_job_postings_w_llm.py --skip-merge --dry-run
```

Text-extraction warnings are printed and recorded in the combined file, but
classification continues. Review these warnings for potentially incomplete
posting text. Extraction failures, unsupported files, and other merger errors
still stop the classifier before API requests. Use `--skip-merge` when you
explicitly want to reuse an existing combined source.

### Incremental merge checks

A successful merge saves `data/combined_job_descriptions.txt.merge-state.json`
beside the combined file (custom output paths get their own sidecar). The check
compares input names, content hashes, modification/creation timestamps, and the
merger implementation. Added, edited, renamed, or deleted files trigger a merge.
Unchanged inputs reuse the existing combined file without extraction. Missing
or invalid state, or missing/modified combined output, triggers a rebuild.
The first run after this change rebuilds once to establish the state.

State is saved only after a successful merge with stable inputs. Warnings do
not prevent saving state; failures do. `--skip-merge` bypasses both the check and
extraction. Delete the sidecar to force extraction on the next normal run.
The original posting folder is still needed to check for changes.

### Combined input format

The parser expects UTF-8 (with or without BOM), numbered blocks, matching BEGIN/END IDs and an 80-hyphen separator between metadata and description. Example:

```text
BEGIN JOB DESCRIPTION 0354
Company: Example Company
Job title: Director of Data Science
Application date: 2026-11-27
Source file: Example Company - Director of Data Science.txt
--------------------------------------------------------------------------------
Lead multiple data science teams and own the functional strategy.
Hire and develop managers and scientists.
END JOB DESCRIPTION 0354
```

The merger generates numbered blocks. When using a manually supplied file with `--skip-merge`, keep IDs unique. Missing metadata fields become blank. Duplicate IDs, incomplete blocks and missing separators cause an error. The parser does not validate every metadata field or detect all stray text outside blocks.

### Validate input without API calls

```powershell
python categorize_job_postings_w_llm.py --dry-run
```

## 6. Classification, independent review, and adjudication

1. Check posting files and merge only if needed, unless `--skip-merge` is supplied, then parse source blocks and check the cache.
2. Send the title and full description to the primary model. Require one archetype and structured evidence, rationale, confidence and management fields.
3. Trigger independent review if `--review-all` is enabled, initial confidence is below the threshold, the model flags ambiguity, functional evidence is missing, evidence is not found in the description, management is inferred, or confirmed management lacks quotes.
4. Use a third call to adjudicate if the two assessments disagree on archetype or management status, or if the second assessment is ambiguous or contains ungrounded quotes. Otherwise use the second assessment.
5. Verify quoted evidence by case-insensitive, whitespace-normalized substring matching. Remove unsupported quotes and record uncertainty. Downgrade confirmed management or explicit IC status to unspecified when the required supporting quotes are missing. Clear direct-report information for inferred or unspecified management.
6. Retain initial/review assessments, model identifiers, agreement indicators, and adjudication details in the audit columns. Cache each completed result immediately. Once all selected postings are complete, atomically replace the output CSV and print archetype counts and token usage.

The review model receives the posting independently on the second call; the third call receives both assessments. No manual review queue is required. A final best-fit archetype is returned even if uncertainty remains.

### Archetype taxonomy

| Archetype | Primary accountability |
|---|---|
| Data Science & Analytics Individual Contributor | Internal hands-on statistics, experimentation, forecasting, analytics or modeling; includes technical leads without formal staff ownership. |
| Analytics Leader | Business analytics, BI, measurement, insights or decision support function or team. |
| Data Science Manager | Data science team delivery and first-line management or equivalent team accountability. |
| Director / Head of Data Science & Data | Broad functional ownership, multiple teams, portfolio, strategy or organizational resources. |
| AI/ML Leader | AI/ML engineering, applied AI, production ML or AI adoption team or function. |
| Client-facing AI & Data Consulting | External advisory, consulting delivery, presales or commercial solution development. |
| AI/ML Technical Specialist | Hands-on AI engineering, applied science, LLM systems or production ML without formal team accountability. |
| AI & Data Product Leadership | AI/data product vision, roadmap, prioritization and product outcomes. |

Actual responsibilities outweigh titles and qualifications. Prior management experience, mentoring and project leadership do not establish direct reports. Explicit IC wording overrides title-based inference. Consulting and product ownership take precedence when they are the primary outcomes. Director titles alone do not establish broad functional ownership.

### Model workflow and selection rationale

The classification workflow uses progressively more capable models to balance classification accuracy, independent judgment, and API costs.

```mermaid
flowchart TD
    A[Job posting description] --> B["Stage 1 — Initial classification<br/>GPT-6 Luna<br/>Reasoning effort: Low"]
    B --> R{Independent review required?}
    R -->|Yes| C["Stage 2 — Independent review<br/>GPT-6.2 Sol<br/>Reasoning effort: Medium"]
    R -->|No| G
    C --> D{Assess agreement,<br/>ambiguity, and quote grounding}
    D -->|Agree and supported| E[Accept classification]
    D -->|Disagree or uncertain| F["Stage 3 — Adjudication<br/>GPT-6.2 Astra<br/>Reasoning effort: High"]
    E --> G[Final classification and supporting evidence]
    F --> G

    style B fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style C fill:#e0e7ff,stroke:#4f46e5,color:#312e81
    style D fill:#fef3c7,stroke:#d97706,color:#78350f
    style E fill:#dcfce7,stroke:#16a34a,color:#14532d
    style F fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    style G fill:#d1fae5,stroke:#059669,color:#064e3b
```

| Stage | Model | Reasoning effort | Selection rationale |
|---|---|---|---|
| Initial classification | `gpt-6-luna` | Low | Cost-efficient classification and evidence extraction. |
| Independent review | `gpt-6.2-sol` | Medium | Stronger contextual reasoning and interpretation of ambiguous responsibilities. |
| Adjudication | `gpt-6.2-astra` | High | Advanced reasoning reserved for resolving classification disagreements. |

The independent reviewer receives the original job description without seeing the initial classification, reducing anchoring bias. The adjudication model evaluates both classifications and their supporting evidence when disagreements arise.

This configuration represents the recommended model selection, rather than empirically validated performance on the job posting dataset.

## 7. Cache lookup, persistence, and recovery

The current `CLASSIFICATION_SCHEMA_VERSION` is `"2"`, reflecting the audit-column output. Cached rows from earlier schema versions are not reused; regenerate the CSV to populate the new columns. Existing CSV files are not modified until a successful classification run writes a replacement.

The SQLite cache stores completed output rows. Its deterministic key includes all three model IDs and reasoning efforts, `CLASSIFIER_VERSION`, `PROMPT_VERSION`, `CLASSIFICATION_SCHEMA_VERSION`, the prompt text and schema content, threshold, review-all setting, endpoint, metadata, and description. Changing any of these selects a new cache entry; unchanged postings with identical settings are reused. Old entries remain available if the previous configuration is restored. Bump the relevant version for semantic or supplementary prompt changes. Existing entries from the previous key format are retained but will not be reused. Output filename and posting limit do not affect the key.

A fresh posting normally requires one to three successful classification calls. Review-all requires at least two. API retries may add requests. Actual costs depend on model pricing and token counts; see [API pricing](https://platform.openai.com/pricing/). The terminal reports tokens for successful requests made during the current completed run, excluding cached results; it is not a complete billing statement.

If interrupted or an API request fails, rerun without `--refresh` using the same settings. Completed rows are committed individually; the existing CSV is not replaced until processing completes. The SDK is configured for up to four retries and a 180-second timeout. Keep the cache between runs; back it up if needed. Avoid concurrent runs writing the same output.

## 8. Classifier CSV and audit trail

The classifier CSV contains 28 columns in the order below: 16 existing result
columns followed by 12 audit columns. Confidence values are subjective scores
from 0 to 100, not calibrated probabilities.

| Column | Description |
|---|---|
| Posting ID | Numeric source identifier |
| Company | Source employer metadata |
| Job title | Advertised title |
| Application date | Source application date |
| Role archetype | Final archetype from the eight-category taxonomy |
| Classification evidence | Verified functional excerpts, separated by semicolons |
| Management evidence status | Final status: confirmed management, inferred management, explicit IC, or unspecified |
| Management phrases | Verified management-related description excerpts |
| Explicit IC wording | Verified description excerpt supporting IC status, when present |
| Title level | Advertised seniority; does not establish actual direct reports |
| Direct reports | Model-extracted explicit count/range or textual status |
| Classification rationale | Rationale from the final assessment |
| Confidence | Confidence from the final assessment |
| Uncertainty | Missing/conflicting information and evidence-validation notes |
| Review method | Initial, Independent review, or Adjudicated |
| Model | Model actually used for the final assessment |
| Initial classification | Original initial archetype, captured before review and evidence cleanup |
| Initial confidence | Confidence from the initial assessment |
| Independent review classification | Independent review archetype, captured before adjudication; blank if skipped |
| Independent review confidence | Confidence from independent review; blank if skipped |
| Initial model | Model actually used for initial classification |
| Review model | Model actually used for independent review; blank if skipped |
| Archetype agreement | Yes/No comparing the initial and independent review archetypes; blank if review skipped |
| Management evidence agreement | Yes/No comparing initial and independent review management evidence statuses; blank if review skipped |
| Adjudication model | Model actually used for adjudication; blank if skipped |
| Adjudication rationale | Original rationale from adjudication; blank if skipped |
| Final classification | Same final archetype as Role archetype |
| Final confidence | Same final confidence as Confidence |

### Interpreting the audit trail

Initial and independent review values remain available when adjudication
replaces the final assessment. Agreement indicators compare those two original
assessments before adjudication and evidence cleanup. Management evidence
agreement compares the categorical status, not whether the models selected
identical quotes. Agreement does not establish that either assessment is correct.

A blank review or adjudication field means that stage did not run. A blank
agreement field therefore differs from `No`, which records an actual disagreement.
When initial and review results agree but review is ambiguous or contains
ungrounded evidence, adjudication can still run.

For example, an initial Analytics Leader assessment at confidence 80 and an
independent Data Science Manager assessment at confidence 90 produce archetype
agreement `No`. If adjudication selects Analytics Leader at confidence 88, the
CSV retains both earlier assessments and records Analytics Leader / 88 as the
final values, together with the adjudication model and rationale.

The CSV uses UTF-8 with BOM for Excel compatibility. The existing final-result
columns remain available alongside the explicit final audit columns.

## 9. Application matching (enabled by default)

The tracker must be a UTF-8 CSV (BOM accepted) with the exact headers `Company`, `Position Name`, `Date`, `Job ID`, and `Job Posting`. Other columns, including outcomes, are retained. Only rows with nonblank `Date`, `Company`, and `Position Name` are retained and eligible for matching. Empty, whitespace-only, or missing values in any of those fields exclude a row before matching. Retained rows keep their original order and values; the input tracker is unchanged. A nonblank date need not be parseable to pass this filter. Use the original tracker, not a previously enriched CSV. The source block's optional `Source file:` metadata enables filename matching; `Posting ID` is a local block identifier, not the employer's requisition ID.

### Full classification and matching

The configured tracker enables matching by default. Paths, models, and the
aliases file use their configured defaults:

```powershell
python categorize_job_postings_w_llm.py --review-all
```

This merges the postings and writes both classifier and enriched-tracker CSVs.
The input tracker is `data/Job Applications (2026) - Applications.csv` and the
enriched output is `data/tracked_jobs_enriched.csv`. No `--tracker` argument is
needed for this default. Use `--tracker "path/to/other.csv"` to select another
tracker, or set `TRACKER_FILE = None` in the script to disable matching.

### Matching only (no API key or API charges)

Reuse the existing combined input and classification CSV without merging:

```powershell
python categorize_job_postings_w_llm.py --skip-merge --classifications "data/job_archetypes_llm.csv"
```

This writes only the enriched tracker. It requires matching source posting IDs,
company, title, and application-date metadata. Missing optional classifier
fields are exported blank. The script does not verify unchanged descriptions;
rerun classification after editing them. Keep input and output paths distinct.
`--dry-run` checks posting parsing, not tracker headers or links. Avoid `--limit`
for production matching because it limits the eligible postings.

### Automatic matching in the dashboard

The dashboard checks the current application CSV at startup and every 15 seconds
while a viewer has the app open. A changed file triggers local matching against
saved postings and saved categorization results, then reloads the charts using
the new enriched file. Replacing a CSV with different contents is detected even
when its filename is unchanged. Unchanged inputs reuse the current output.

This path uses `match_job_application_to_job_posting.py` and `job_application_data_refresh.py`,
which contain no API clients or categorization code. It never merges postings,
requests new categorizations, or spends tokens. Missing or incompatible saved
results stop the refresh rather than falling back to an API request. The input
CSV and saved categorizations are not modified.

Updates are locked across sessions and processes. Matching writes a temporary
output and publishes it only after success and a second check that the inputs
have not changed. Failed or interrupted updates preserve the previous enriched
file; unfinished updates are retried when appropriate. A content-based cache key
prevents the dashboard from continuing to display an older version of the CSV.
When the app is closed, the next startup performs the check.

### Company aliases

The supplied `data/company_aliases.json` in the data folder is loaded automatically
whenever matching runs. It is the sole source of aliases; there are no built-in
alias groups. No `--aliases` argument is needed unless using a different file.
A missing or invalid file stops matching.

To maintain aliases, edit the existing JSON array of company-name arrays. The
first name in each group is canonical. Adding or removing a group changes the
aliases used on the next matching run. Rerun matching-only mode after edits.
Avoid overlapping or unverified groups; parent companies, subsidiaries, and
recruiter/client annotations do not necessarily identify the same employer.

### Matching rules and confidence

The engine uses normalized company names, title abbreviations, character and token similarities (RapidFuzz), dates, employer requisition IDs and source filenames. It accepts dates in `YYYY.MM.DD`, `YYYY-MM-DD` or `MM/DD/YYYY` format. Unparseable dates cannot support date-based rules. Company normalization removes common corporate suffixes; parenthetical and `via` annotations can indicate recruiter/client relationships. Title normalization expands abbreviations such as Sr, Mgr, Dir, DS, ML, AI and VP. Seniority conflicts block fuzzy and semantic rules, but not identifier or filename rules.

Rules are evaluated in the order below for each candidate pair. C is company similarity, T is the maximum of character and token-sort title similarity, S is the maximum of T and 0.96 times token-set similarity, and D is absolute date difference in days. Similarities range from 0 to 100.

| Rule | Eligibility | Tier | Link confidence |
|---|---|---|---|
| Job ID + corroboration | Tracker ID at least 4 characters found as a bounded token anywhere in source block; C ≥ 75 and T ≥ 50, or filename match | 1 | 99 |
| Exact source filename + corroboration | Normalized basename match; C ≥ 75 or T ≥ 65 | 1 if C ≥ 75, otherwise 2 | 97 |
| Exact company/title/date | C = 100, T = 100, D = 0 | 1 | 95 |
| Company/title + nearby date | C ≥ 96, T = 100, D ≤ 7 | 1 | 93 − D |
| Fuzzy company/title/date | C ≥ 85, T ≥ 78, D ≤ 3, no seniority conflict | 1 | round(80 + 0.2(C − 85) + 0.3(T − 78) − D) |
| Alias/recruiter + semantic title/date | C ≥ 96, S ≥ 86, D ≤ 7, no seniority conflict | 2 | round(82 + 0.4(S − 86) − 0.5D) |

The first tier is assigned using SciPy maximum-weight bipartite assignment; the second tier considers only remaining postings and applications. Each application and posting can be used at most once. A selected pair is rejected if a competing candidate in the same tier scores within two points or higher on either side. The engine does not rerun optimization within that tier after rejecting a pair. Interview outcomes are not used for matching.

Confidence is a heuristic strength score on a 1–100 scale, not a calibrated probability or the LLM classification confidence. Unmatched or ambiguous rows have blank link scores. Semantic matching here means normalized token similarity, not LLM or embedding-based reasoning. An ID found in description text is not independently verified as the actual requisition ID.

### Duplicate detection

For each unmatched posting, compare it with linked postings having company similarity ≥ 96 and token-sort title similarity ≥ 90. Description similarity ≥ 90 is flagged on the linked tracker row. Potential duplicates are not merged or assigned a second outcome. The engine does not search all possible duplicate pairs, and similar descriptions may represent different requisitions.

## 10. Enriched tracker CSV

`data/tracked_jobs_enriched.csv` retains only rows with nonblank `Date`, `Company`, and `Position Name`, preserving their original headers, order, and values, then appends eight link fields and 28 prefixed classifier fields (36 new columns). Both outputs use UTF-8 with BOM. The enriched CSV is atomically replaced after matching completes; the two output files are not committed as a single transaction.

| Link column | Meaning |
|---|---|
| Link status | Matched; Unmatched; Ambiguous / competing candidate |
| Link method | Accepted rule from section 9 |
| Link confidence | Integer heuristic strength of accepted link, blank otherwise |
| Link evidence | Company relationship, title and semantic similarities, date difference, ID/filename evidence when present |
| Link date difference days | Absolute date difference; blank if unavailable |
| Link company similarity | Company similarity (0–100) |
| Link title similarity | T, the character/token-sort title similarity (0–100) |
| Link duplicate candidate | Potential unmatched duplicate posting IDs and description similarity |

The classifier fields are exactly those in section 8, with `Posting ` prepended: `Posting Posting ID`, `Posting Company`, `Posting Job title`, `Posting Application date`, `Posting Role archetype`, `Posting Classification evidence`, `Posting Management evidence status`, `Posting Management phrases`, `Posting Explicit IC wording`, `Posting Title level`, `Posting Direct reports`, `Posting Classification rationale`, `Posting Confidence`, `Posting Uncertainty`, `Posting Review method`, and `Posting Model`, followed by the twelve audit fields listed above, each with the same `Posting ` prefix.

Unlinked rows retain blank posting fields. Do not interpret missing classification or link confidence as failed interviews. For archetype-specific conversion rates use matched applications with appropriate outcome denominators, and report coverage separately. The classifier CSV remains the source for overall posting distribution.

### Validation baseline and limitations

The prior integrated matching test reported 308 links from 353 postings (87.3%), 461 eligible applications and all 1,012 tracker rows retained. The earlier contextual matching exercise reported 312 links; the automated rules do not reproduce every contextual decision. The example enriched output used existing rule-based classifications, not live LLM results. These historical results predate the required-field filter; current runs exclude incomplete rows. They are not guarantees for future datasets. Link scores are uncalibrated, and ambiguous candidates may remain unresolved. No API-based matching is performed.

If matching fails with missing dependencies, install `rapidfuzz scipy numpy` in the selected interpreter. For missing tracker headers, use the original export with the exact required names. If enrichment columns already exist, use the original tracker. If classification IDs or metadata differ, regenerate the classifier CSV from the current source. Close output files in Excel before rerunning.

## 11. Troubleshooting

| Symptom | Action |
|---|---|
| Python not found | Install Python and select the virtual environment interpreter. |
| `ModuleNotFoundError: openai` | Install using the same interpreter that runs the script. |
| Authentication error | Check `OPENAI_API_KEY` in `.env` beside the script, any overriding environment variable, and API project access. |
| Model not found / unsupported schema | Choose an available Responses API model supporting structured JSON output for all three stages. |
| Rate limit / quota error | Check API billing, limits and quota; resume after resolving. |
| Missing, incomplete or duplicate blocks | Check BEGIN/END IDs, separators and source formatting. |
| File not found | Check working directory and quote filenames containing spaces or parentheses. |
| Permission error writing CSV | Close Excel and verify destination permissions. |
| Unexpected reclassification | Check classifier/prompt/schema versions, all model IDs and reasoning efforts, threshold, review-all setting, endpoint, and cache location. |

## 12. Privacy and limitations

Matching runs locally and does not transmit tracker outcomes to the API. Titles and full descriptions are transmitted to the configured API endpoint; company and application-date metadata are not separately sent, though they may appear in the description. The script sets `store=False`, which is not a guarantee of zero provider retention. Remove confidential information before processing and use only trusted endpoints. The cache and CSV contain job metadata and extracted excerpts; protect them as appropriate.

Automated review improves the opportunity to resolve ambiguity but does not guarantee correctness. Quote matching verifies presence, not interpretation. Direct-report counts, rationales and confidence are model-generated and are not independently fact-checked. A final adjudicated result can still be uncertain. Live API classification accuracy and model availability have not been validated in the supplied environment. Test a representative sample before relying on the full report for job-search funnel analysis.

## 13. Maintenance checklist

- Add new posting documents to the configured merger source folder.
- Run `--dry-run` to validate the source.
- Keep model and review settings stable for comparable results.
- Rerun the baseline command and retain the SQLite cache.
- Inspect uncertainty and evidence fields when interpreting aggregate results.
- Preserve dated CSV snapshots if tracking changes over time.

- Maintain the existing `data/company_aliases.json`; matching loads it automatically.
- When only tracker outcomes or aliases change, use matching-only mode.
- When postings change, rerun the full workflow with stable model settings.
- Check link status, confidence and duplicate flags before funnel analysis.


## 14. Validation

Regression tests live in `tests/`. From the project root, run:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -t .
```

VS Code test discovery uses the same folder. Matching tests use local fixtures and do not make API calls.
