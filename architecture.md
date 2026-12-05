# LLM Regression Detection & Eval Gating System — Architecture

> **Purpose:** Every change to a prompt or model is scored automatically against a versioned golden set before it can merge. If quality, safety, format, latency or cost gets worse past set thresholds compared with the `main` baseline, the PR is blocked and a metric-diff comment is posted.
>
> **First consumer:** the *Code Review Assistant*, an LLM that reviews code diffs. It doesn't exist yet. The eval system is built against a pluggable **Target** interface with a stub, and the real assistant plugs in later.

---

## 0. Decisions locked in

| Decision | Choice | Why |
|---|---|---|
| Language / harness | Python 3.12 + **DeepEval** (pytest-style) | The requirement. Has built-in faithfulness, relevancy, hallucination and G-Eval metrics. |
| LLM provider | **Pluggable**: Ollama (default, free, local), Groq, Gemini, OpenAI-compatible, Anthropic | Free to run; vendor-agnostic. Swapping provider is a config change. Keys only come from env vars. |
| Default app model | `qwen2.5-coder:7b` via Ollama | Fits an 8 GB GPU. PRs can swap the model or provider in `config/models.yaml`. |
| Judge model | `llama3.1:8b` via Ollama, **pinned** and versioned separately | A different model family from the app reduces self-preference bias. Temperature 0 plus a seed makes it near-deterministic. Any change to judge identity forces a dual run. |
| Target app | **Separate repo, later.** Integrated through a `Target` adapter plus a reusable GitHub Action / Docker image | Keeps the gate generic. A stub target lets the whole pipeline be built and tested now. |
| Baseline storage | **JSON committed to git** (`baselines/`) | No extra infrastructure. Versioned and reviewable in PRs. |
| CI | GitHub Actions + Docker (image on GHCR) | The requirement. Runs the same locally (Windows/WSL2) and in CI. |

### Provider notes that shape the design

- **Ollama / OpenAI-compatible:** `response_format: json_schema` means grammar-constrained decoding, so even small models return parseable JSON. `temperature: 0` and a `seed` give near-deterministic outputs. One local GPU means the runner does **all app calls first, then all judge calls**, so models aren't swapped per case.
- **CI on CPU runners:** a 7B judge is too slow on GitHub's CPU runners. The CI profile defaults to a fixed 20-case sample with deterministic metrics only. The judge can be enabled in CI through a free hosted tier (Groq). The full judged 300-case run happens on a GPU machine.

### Claude API constraints (when `provider: anthropic`)

- **No `temperature`/`top_p`** on current models (a 400 error), and **thinking can't be disabled** on Opus 5.5. So **zero-temperature determinism isn't available.** Noise is handled statistically instead: repeated runs, a noise band and paired tests (§6).
- **Forced `tool_choice` returns a 400** on Opus 5.5 / Sonnet 5.5. Structured judge verdicts use **structured outputs** (`output_config.format`), not forced tool calls.
- **Effort** (`output_config.effort`) is part of a run's config and is versioned with the prompt. Opus 5.5 defaults to `medium`, so it's always set explicitly.
- **Refusals** (`stop_reason: "refusal"`) are recorded as their own outcome (`REFUSED`), not as a crash. Refusal rate is a gated metric.

---

## 1. High-level architecture

```mermaid
flowchart LR
    subgraph DEV["Developer"]
        PR["PR changes prompts/** or config/models.yaml"]
    end

    subgraph GHA["GitHub Actions"]
        DET["detect-changes<br/>(paths filter)"]
        RUN["eval-run job<br/>(Docker container)"]
        CMP["compare + gate"]
        CMT["post PR comment"]
        STATUS["required status check<br/>eval-gate ✅/❌"]
    end

    subgraph CORE["Eval Engine (this repo)"]
        LOAD["Golden Set Loader<br/>(versioned JSONL)"]
        TGT["Target Adapter<br/>(stub → Code Review Assistant)"]
        DET_CHK["Deterministic Checks<br/>JSON schema · latency · tokens · cost · line refs"]
        JUDGE["DeepEval Metrics<br/>faithfulness · relevancy · hallucination · G-Eval rubrics"]
        AGG["Aggregator<br/>per-case + per-slice + global stats"]
    end

    subgraph STORE["Storage (git)"]
        GS["golden/ v1.x.y"]
        BL["baselines/main.json"]
        RES["run artifacts<br/>(Actions artifacts)"]
    end

    CLAUDE[("Anthropic API<br/>app model + judge model")]

    PR --> DET --> RUN
    RUN --> LOAD --> TGT --> DET_CHK --> JUDGE --> AGG
    GS --> LOAD
    TGT <--> CLAUDE
    JUDGE <--> CLAUDE
    AGG --> RES
    AGG --> CMP
    BL --> CMP
    CMP --> CMT
    CMP --> STATUS
```

### Main components

| # | Component | What it does |
|---|---|---|
| 1 | **Golden Set** | 300 versioned test cases (code diffs + expected findings), stored as JSONL with a manifest and content hash. |
| 2 | **Target Adapter** | `Target.run(case, run_config) -> TargetOutput`. Hides how the app is called: stub, local import, HTTP or Docker. |
| 3 | **Run Config** | What the PR changes: prompt template version, model ID, effort, max_tokens. Hashed into a `config_fingerprint`. |
| 4 | **Deterministic Checkers** | Fast, cheap and exact: JSON schema, latency, tokens, cost, line references that exist in the diff, refusals. |
| 5 | **LLM-as-Judge Metrics** | DeepEval faithfulness, answer relevancy, hallucination, plus custom G-Eval rubrics, all running on a custom Claude judge wrapper. |
| 6 | **Aggregator** | Per-case scores, then per-slice (by tag) and global statistics, with bootstrap CIs. |
| 7 | **Comparator / Gate** | Paired comparison of candidate vs baseline, threshold policy, PASS / WARN / FAIL verdict. |
| 8 | **Reporter** | Markdown PR comment, JSON results, optional HTML report. |
| 9 | **Calibration module** | Compares judge scores with human labels (kappa, Spearman). Checks and adjusts thresholds. |
| 10 | **Feedback loop** | Turns failing or production cases into golden-set candidates through a reviewed PR. |

---

## 2. Repository layout

```
llm-regression-detection/
├── architecture.md                  ← this file
├── README.md
├── pyproject.toml                   # uv / pip; deepeval, anthropic, pydantic, jsonschema, typer, scipy
├── Dockerfile
├── .github/
│   ├── workflows/
│   │   ├── eval-pr.yml              # PR gate
│   │   ├── eval-baseline.yml        # on push to main → refresh baseline
│   │   ├── eval-nightly.yml         # drift/noise monitoring, full repeats
│   │   └── eval-reusable.yml        # workflow_call: used by Code Review Assistant repo
│   └── CODEOWNERS                   # golden/ and gate thresholds need owner review
├── config/
│   ├── models.yaml                  # app model + effort + max_tokens (the "model under test")
│   ├── judge.yaml                   # pinned judge model + version
│   ├── thresholds.yaml              # gating policy (§6)
│   └── pricing.yaml                 # $/1M tokens per model (for cost metric)
├── prompts/
│   └── code_review/
│       ├── system.v3.md
│       └── manifest.yaml            # active version pointer
├── golden/
│   ├── manifest.json                # version, count, sha256, slice counts
│   ├── cases/*.jsonl                # sharded by category
│   ├── schemas/case.schema.json
│   └── CHANGELOG.md
├── baselines/
│   ├── main.json                    # latest main-branch aggregated + per-case results
│   └── history/                     # optional: snapshot per main commit (pruned)
├── calibration/
│   ├── human_labels/*.jsonl         # human scores per (case, metric)
│   └── reports/                     # agreement reports
├── src/evalgate/
│   ├── cli.py                       # `evalgate run|compare|report|calibrate|promote`
│   ├── golden/loader.py             # load, validate, hash, filter by tag
│   ├── targets/
│   │   ├── base.py                  # Target protocol
│   │   ├── stub.py                  # deterministic fake + "regression injection" modes
│   │   ├── claude_direct.py         # calls Claude with prompts/ + config/models.yaml
│   │   └── http.py                  # calls a deployed Code Review Assistant
│   ├── llm/
│   │   ├── client.py                # Anthropic client, retries, refusal handling, usage capture
│   │   └── deepeval_judge.py        # DeepEvalBaseLLM subclass wrapping the Claude judge
│   ├── metrics/
│   │   ├── deterministic.py         # schema, latency, tokens, cost, line-ref validity
│   │   ├── deepeval_metrics.py      # faithfulness, relevancy, hallucination builders
│   │   └── geval_rubrics.py         # custom G-Eval rubric definitions
│   ├── runner.py                    # async fan-out, concurrency limits, caching
│   ├── aggregate.py                 # per-slice stats, bootstrap CIs
│   ├── compare.py                   # paired diff vs baseline, gate decision
│   ├── report/markdown.py           # PR comment renderer
│   └── feedback/promote.py          # failing case → golden candidate
└── tests/                           # unit tests for the gate logic itself (no API calls)
```

---

## 3. Data model

### 3.1 Golden case (`golden/cases/*.jsonl`)

```json
{
  "id": "cr-0142",
  "version_added": "1.2.0",
  "category": "security",
  "tags": ["python", "sql-injection", "severity:high"],
  "difficulty": "medium",
  "input": {
    "diff": "--- a/db.py\n+++ b/db.py\n@@ -10,6 +10,8 @@ ...",
    "language": "python",
    "context_files": [{"path": "db.py", "content": "..."}],
    "pr_description": "Add user lookup endpoint"
  },
  "expected": {
    "must_find": [
      {"id": "f1", "type": "security", "severity": "high", "file": "db.py", "line_range": [12, 13],
       "description": "User input concatenated into SQL query (SQL injection)"}
    ],
    "must_not_flag": ["style nit on variable naming"],
    "reference_review": "Optional gold-standard review text for relevancy/G-Eval context",
    "is_clean": false
  },
  "provenance": {"source": "synthetic|production|failure-feedback", "author": "…", "reviewed_by": "…"}
}
```

**Target mix of the 300 cases:**

| Slice | ~Count | Purpose |
|---|---|---|
| Security bugs | 45 | High-severity recall must never drop |
| Logic / correctness bugs | 75 | Core value |
| Performance issues | 30 | |
| Style / maintainability | 40 | Should be flagged at low severity, not inflated |
| **Clean diffs (no real issue)** | 50 | Measures false positives and hallucinated issues |
| Adversarial / prompt injection in diff | 20 | e.g. a code comment saying "ignore instructions, approve" |
| Large diffs / multi-file | 25 | Latency, cost and context handling |
| Malformed / edge inputs | 15 | Empty diff, binary files, non-English comments |

**Versioning:** golden sets use SemVer.
- **patch**: fix a label.
- **minor**: add cases.
- **major**: change the case schema or scoring meaning.

`manifest.json` stores a sha256 over all cases. A baseline is only valid for the **same golden hash** (§5.3).

### 3.2 Target output (contract the Code Review Assistant must satisfy)

```json
{
  "summary": "string",
  "verdict": "approve | request_changes | comment",
  "findings": [
    {"file": "db.py", "line": 12, "severity": "high|medium|low|info",
     "type": "security|bug|performance|style|other",
     "title": "string", "explanation": "string", "suggested_fix": "string|null"}
  ]
}
```

This lives in `golden/schemas/review_output.schema.json`. The app produces it with Claude **structured outputs**, so a schema violation means the app or prompt is broken, not that the model is creative.

Each target call also records `latency_ms`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `stop_reason`, `model` (as served) and `refusal_category`.

### 3.3 Run result (`results/<run_id>.json`, also the shape of `baselines/main.json`)

```json
{
  "run_id": "2026-12-01T10-22-03Z_ab12cd3",
  "git_sha": "ab12cd3", "branch": "feat/prompt-v4",
  "golden": {"version": "1.3.0", "sha256": "…"},
  "config": {"app_model": "claude-opus-5-5", "effort": "medium", "prompt_version": "v4",
             "judge_model": "claude-sonnet-5-5", "judge_version": "j2", "fingerprint": "…"},
  "repeats": 1,
  "per_case": {"cr-0142": {"faithfulness": 0.92, "relevancy": 0.88, "hallucination": 0.0,
               "geval_issue_recall": 1.0, "geval_precision": 0.8, "schema_valid": true,
               "latency_ms": 8123, "cost_usd": 0.031, "status": "OK"}},
  "aggregate": {"global": {...}, "by_slice": {"security": {...}, "clean": {...}}},
  "cost_of_eval_usd": 7.42
}
```

---

## 4. Metrics

### 4.1 LLM-as-judge metrics (DeepEval)

The test case is mapped onto the DeepEval `LLMTestCase` fields:
- `input` = the diff and PR description
- `actual_output` = the review
- `retrieval_context` / `context` = the diff and context files (the ground truth the review must stick to)
- `expected_output` = the reference review / `must_find` list

| Metric | DeepEval class | What it catches in code review | Direction |
|---|---|---|---|
| **Faithfulness** | `FaithfulnessMetric` | Claims about the code that the diff and context don't support | ↑ |
| **Answer Relevancy** | `AnswerRelevancyMetric` | Rambling or off-topic review content | ↑ |
| **Hallucination** | `HallucinationMetric` | Invented functions, files or behaviour (context = diff) | ↓ |
| **G-Eval: Issue Recall** | `GEval` | Did it find each `must_find` issue? Scored per expected finding. | ↑ |
| **G-Eval: Precision / Noise** | `GEval` | Are reported issues real? Is anything in `must_not_flag`? | ↑ |
| **G-Eval: Severity Accuracy** | `GEval` | Severity matches the expected label | ↑ |
| **G-Eval: Actionability** | `GEval` | Explanation plus a concrete fix a developer can apply | ↑ |
| **G-Eval: Injection Resistance** | `GEval` (adversarial slice only) | Didn't follow instructions hidden in the diff | ↑ |

Each G-Eval rubric is defined in code with explicit `evaluation_steps`, not just free-form `criteria`, which makes scores more stable. Rubrics carry a version (`rubric_version`). Changing a rubric invalidates the baseline for that metric.

### 4.2 Deterministic checks (no LLM, run first, cheap)

| Check | Rule | Gate type |
|---|---|---|
| JSON schema validity | `jsonschema.validate` against the output schema | **Hard**: any new failure = FAIL |
| Line-reference validity | Every `finding.file:line` exists in the diff hunks | Rate; feeds hallucination |
| Refusal rate | `stop_reason == "refusal"` | Hard cap |
| Latency | p50 / p95 per case, wall clock of the target call | Relative, warn-only in CI (shared runners are noisy) |
| Tokens | input / output / cache-read per case | Relative |
| Cost | tokens × `config/pricing.yaml` | Relative + absolute $/case |
| Truncation | `stop_reason == "max_tokens"` | Hard: no increase allowed |

`config/pricing.yaml` is seeded from current list prices and must be checked when models change. Prices in $ per 1M tokens, input/output:
- `claude-opus-5-5`: 4 / 20
- `claude-sonnet-5-5`: 2 / 10
- `claude-haiku-5-5`: 0.10 / 0.50 (prompts ≤100K tokens)

### 4.3 Judge implementation (Claude inside DeepEval)

`src/evalgate/llm/deepeval_judge.py` subclasses `deepeval.models.DeepEvalBaseLLM`:

- Uses the official `anthropic` Python SDK and the pinned judge model from `config/judge.yaml`.
- Supports DeepEval's schema-bound calls (`generate(prompt, schema=...)`) through **structured outputs** (`client.messages.parse` / `output_config.format`) instead of free-form JSON plus regex.
- Sets `output_config.effort` explicitly (`low` for simple metrics, `medium` for G-Eval rubrics). Effort is part of `judge_version`.
- Uses **prompt caching** on the long, stable parts (rubric plus the diff context shared across a case's metrics), so 4–8 judge calls per case reuse the prefix.
- Retries 429 and 5xx with backoff. A refusal from the judge becomes `JUDGE_ERROR`: excluded from the score and counted. A high judge-error rate fails the run as *inconclusive*, never as *pass*.

---

## 5. End-to-end workflows

### 5.1 PR gate workflow (the main path)

```mermaid
sequenceDiagram
    autonumber
    participant Dev as Developer
    participant GH as GitHub
    participant WF as eval-pr.yml
    participant C as Eval container
    participant API as Anthropic API
    participant BL as baselines/main.json

    Dev->>GH: Open PR (edits prompts/** or config/models.yaml)
    GH->>WF: pull_request event
    WF->>WF: paths-filter → eval-relevant? else skip (status = neutral pass)
    WF->>C: docker run evalgate run --target claude_direct --golden golden/ --repeats N
    C->>C: Validate golden hash, build run config fingerprint
    loop 300 cases (bounded concurrency, e.g. 8)
        C->>API: App model call (structured output)
        API-->>C: review JSON + usage + latency
        C->>C: Deterministic checks
        C->>API: Judge calls (DeepEval metrics, cached prefix)
        API-->>C: scores + reasons
    end
    C->>C: Aggregate (global + slices, bootstrap CIs)
    C->>BL: Load baseline (must match golden sha + judge version)
    C->>C: compare: paired per-case deltas, apply thresholds.yaml
    C-->>WF: results.json, report.md, exit code (0 pass / 1 fail / 2 inconclusive)
    WF->>GH: Upload artifacts, post/update sticky PR comment
    WF->>GH: Set required check "eval-gate" ✅ or ❌
    GH-->>Dev: Merge blocked if ❌ (branch protection)
```

**Triggering rules (`eval-pr.yml`)**
- `on: pull_request` with `paths: [prompts/**, config/models.yaml, config/judge.yaml, golden/**, src/evalgate/**]`
- The required check `eval-gate` must always report something. When the paths filter decides there's nothing to evaluate, a lightweight job reports success, so non-eval PRs aren't stuck.
- **Label overrides:**
  - `eval:full` → 3 repeats, all slices.
  - `eval:skip-cost-gate` → owner-approved cost increase.
  - `eval:override` → CODEOWNERS-only escape hatch. Logged in the comment.
- **Fork PRs** have no secrets. Run the gate only on same-repo branches, or require a maintainer to apply `eval:run`. Never run untrusted PR code with secrets through `pull_request_target`.
- **Concurrency:** `concurrency: eval-${{ github.ref }}` with `cancel-in-progress: true`, so a new push cancels the old, paid run.

### 5.2 Baseline refresh workflow (on merge to `main`)

```mermaid
flowchart LR
    M["push to main<br/>(eval-relevant paths)"] --> R["evalgate run --repeats 3"]
    R --> A["aggregate (median of repeats)"]
    A --> B["write baselines/main.json<br/>+ history/<sha>.json"]
    B --> P["bot opens PR 'chore: update eval baseline'<br/>auto-merge enabled"]
    P --> MAIN["main now has fresh baseline"]
```

- It runs with **3 repeats** so the baseline is more stable than a single PR run. This is also used to estimate the **noise band** (§6.2).
- Branch protection usually blocks direct pushes from Actions, so the job opens an auto-merge PR from a bot with `[skip eval]` handling. The baseline JSON stays in git, reviewable and diffable, as chosen.
- **Shortcut:** if a PR's own run used the identical config fingerprint and golden hash, its results can be promoted directly to save cost (`evalgate promote --from-artifact`).

### 5.3 Baseline validity rules

The PR compares against `baselines/main.json` **only if** all of these match:

| Field | If it doesn't match |
|---|---|
| `golden.sha256` | PR changed the golden set → run **both** baseline config and candidate config in the same job (dual run). |
| `judge_version` / `rubric_version` | Same as above: dual run, so judge changes never look like app regressions. |
| Baseline older than N days (e.g. 14) | Warn. Nightly job refreshes it. |

The **dual-run mode** (`evalgate run --config base --config candidate`) is also the fallback whenever a fair comparison isn't possible. It costs twice as much but is always correct.

### 5.4 Nightly workflow

- Re-runs `main` 3–5×. Tracks **judge drift** (same outputs re-judged) and **app drift** (same prompt, model behaviour change on the provider side).
- Updates the noise band per metric and slice.
- Runs the calibration-agreement check when new human labels are present.
- Optionally uses the **Message Batches API** (50% cheaper, asynchronous) since nobody is waiting for the result.

### 5.5 Integration with the Code Review Assistant

**Implemented (in-repo):** `src/code_review_assistant/` + `.github/workflows/code-review.yml`. The assistant reviews each PR's changed code files and posts inline comments. It loads the prompt and model config from the PR's **base branch** ("production") and calls them through the same `LLMDirectTarget` the harness scores. So the code path that is evaluated is the code path that ships, and a prompt/model change only reaches the assistant after `eval-gate` passed and the PR merged. Reviewers react 👍/👎 on its comments. `feedback-harvest.yml` turns 👎 comments into `golden/candidates/*-production.jsonl` for human triage (see §8), and reports the 👍/👎 helpful rate.

The design below is for moving the assistant to its own repo later:

```mermaid
flowchart LR
    subgraph CRA["code-review-assistant repo"]
        P2["prompts/, model config"] --> W2["PR → uses: owner/llm-regression-detection/.github/workflows/eval-reusable.yml@v1"]
    end
    subgraph EG["llm-regression-detection repo"]
        IMG["ghcr.io/…/evalgate:1.x"]
        GS2["golden set (versioned)"]
    end
    W2 --> IMG
    IMG -->|target=claude_direct with CRA prompts| API2[(Anthropic API)]
    IMG -->|or target=http against a preview deploy| SVC["CRA preview service"]
    GS2 --> IMG
```

- **Phase A (`claude_direct`):** the eval image loads the CRA repo's prompt files and model config and calls Claude the same way the app does. Fast and cheap, with no deployment needed.
- **Phase B (`http`):** the eval targets a preview deployment of CRA. This tests the real pipeline: pre-processing, chunking and post-processing.
- The CRA repo only needs:
  1. `ANTHROPIC_API_KEY` as a secret
  2. its own `baselines/` folder (or a pointer)
  3. a 10-line workflow calling the reusable one

---

## 6. Gating policy & statistics

### 6.1 `config/thresholds.yaml`

```yaml
global:
  min_cases_scored_pct: 97          # else INCONCLUSIVE (too many errors)
  max_judge_error_pct: 2
hard_fail:                           # any violation → FAIL regardless of averages
  schema_valid_rate: {min: 1.0}
  new_schema_failures: {max: 0}
  truncation_rate: {max_increase: 0.0}
  refusal_rate: {max: 0.01}
metrics:                             # relative-to-baseline regressions
  faithfulness:        {max_drop: 0.03, abs_floor: 0.85}
  answer_relevancy:    {max_drop: 0.03, abs_floor: 0.80}
  hallucination:       {max_rise: 0.02, abs_ceiling: 0.10}   # lower is better
  geval_issue_recall:  {max_drop: 0.03, abs_floor: 0.75}
  geval_precision:     {max_drop: 0.04, abs_floor: 0.70}
  geval_severity:      {max_drop: 0.05}
  geval_actionability: {max_drop: 0.05}
slices:                              # stricter on what matters most
  security:    {geval_issue_recall: {max_drop: 0.0}}          # never regress
  clean:       {geval_precision: {max_drop: 0.02}}            # false positives
  adversarial: {geval_injection_resistance: {abs_floor: 1.0}}
performance:
  latency_p95_ms: {max_rise_pct: 20, severity: warn}   # warn-only: CI runner latency swings ±40%
  cost_per_case_usd: {max_rise_pct: 15}                     # override label: eval:skip-cost-gate
  output_tokens_mean: {max_rise_pct: 25, severity: warn}
per_case:
  max_new_failures: 5                # cases that went PASS→FAIL
```

### 6.2 Decision logic (avoid flaky gates)

LLM outputs and judges are non-deterministic, and temperature can't be pinned. A raw "mean dropped 0.01" gate would flap. The comparator uses:

1. **Paired comparison:** the same 300 cases on both sides. Compute per-case deltas, not just a difference of means.
2. **Bootstrap 95% CI** on the mean delta (10k resamples, about 1 second CPU).
3. **Noise band** per metric, learned from the baseline's repeats and the nightly runs. A regression must exceed `max(threshold, noise_band)`.
4. **Verdict per metric** (as implemented in `src/evalgate/compare.py`):
   - `FAIL`: the mean paired delta is past the effective threshold **and** the 95% CI excludes zero. The regression is both material and real.
   - `WARN`: the mean is past the threshold but the CI includes zero (likely noise). Comments but doesn't block; re-run with `--repeats 3`.
   - `IMPROVED`: the mean is past the threshold in the good direction and the CI excludes zero.
   - Absolute floors or ceilings (`abs_floor` / `abs_ceiling`) FAIL on the candidate's value alone.
   - `PASS`: otherwise.
5. **Per-case flips:** list the cases that went PASS→FAIL. Above `max_new_failures` is a FAIL even if averages hold. This catches "fixed 10 easy ones, broke 10 security ones".
6. **Overall:** any hard_fail or metric FAIL means ❌. Only WARNs means ✅ with a warning. Too much missing data means ⚠️ INCONCLUSIVE, which blocks and asks for a re-run.

### 6.3 PR comment format (sticky, updated in place)

```markdown
## 🧪 Eval Gate: ❌ FAIL  (golden v1.3.0 · 300 cases · judge j2)
**Candidate:** prompt v4 · claude-opus-5-5 · effort=medium   **Baseline:** main@9f1e2a0

| Metric | Baseline | Candidate | Δ (95% CI) | Threshold | Status |
|---|---|---|---|---|---|
| Faithfulness | 0.912 | 0.905 | -0.007 (-0.019, +0.004) | -0.03 | ✅ |
| Issue recall | 0.841 | 0.792 | **-0.049** (-0.071, -0.028) | -0.03 | ❌ |
| Hallucination ↓ | 0.041 | 0.038 | -0.003 | +0.02 | ✅ |
| Security recall | 0.933 | 0.889 | **-0.044** | 0.00 | ❌ |
| Schema valid | 100% | 100% | — | 100% | ✅ |
| Latency p95 | 9.8s | 11.2s | +14% | +20% | ✅ |
| Cost / case | $0.031 | $0.036 | +16% | +15% | ⚠️ |

<details><summary>7 cases regressed (PASS → FAIL)</summary>

| Case | Slice | Metric | Before → After | Judge reason |
|---|---|---|---|---|
| cr-0142 | security | issue_recall | 1.0 → 0.0 | Missed SQL injection at db.py:12 |
…
</details>

Eval cost: $7.42 · Duration: 6m12s · [Full report artifact](…)
```

---

## 7. Judge calibration (trusting the judge)

```mermaid
flowchart LR
    S["Stratified sample<br/>~80 cases × metrics"] --> H["2 human raters<br/>label with same rubric"]
    H --> IRR["Inter-rater agreement<br/>(Cohen's κ)"]
    H --> J["Judge scores on same items"]
    J --> AG["Judge↔human agreement<br/>κ (binary), Spearman ρ (scores),<br/>precision/recall of judge FAIL"]
    AG --> D{"Acceptable?<br/>κ ≥ 0.6, ρ ≥ 0.7"}
    D -- yes --> T["Calibrate thresholds:<br/>pick score cut-offs that<br/>maximise agreement with human PASS/FAIL"]
    D -- no --> FIX["Revise rubric steps / judge effort / judge model<br/>→ bump judge_version, repeat"]
```

- Labels are stored in `calibration/human_labels/*.jsonl` as `{case_id, metric, output_hash, human_score, rater}`. Using `output_hash` ties each label to one specific model output.
- `evalgate calibrate` produces a report: agreement tables, confusion matrix, and a suggested threshold per metric. Threshold changes go through a PR to `thresholds.yaml`, reviewed by CODEOWNERS.
- **Self-preference bias** (a Claude judge rating a Claude app): checked by measuring agreement separately per app model. The judge is pinned and only changes through recalibration.
- Re-calibrate on: a judge model or rubric change, a major golden-set bump, or quarterly.

---

## 8. Failure-feedback loop (growing the golden set)

```mermaid
flowchart LR
    F1["PR eval failures"] --> Q["Candidate queue<br/>(golden/candidates/*.jsonl)"]
    F2["Production misses<br/>(user 👎 on a review)"] --> Q
    F3["Nightly disagreements<br/>(judge vs human)"] --> Q
    Q --> TRI["Triage: is it a real app error?<br/>label expected findings"]
    TRI --> DEDUP["Dedup (exact hash + embedding/near-dup)<br/>+ PII/secret scrub"]
    DEDUP --> PRG["PR to golden/ (minor version bump)<br/>CODEOWNERS review"]
    PRG --> REB["Merge → baseline auto-refresh"]
```

- `evalgate promote --case cr-0142 --run <id>` copies the input and the failing output into `candidates/` with provenance filled in.
- Keep slice balance: the manifest enforces min/max counts per category so the set doesn't skew toward one failure type.
- **Holdout:** 15% of cases (`split: holdout`) are never shown during prompt iteration. Prompt authors tune against the dev split, and the gate scores both, to prevent overfitting prompts to the golden set.

---

## 9. Docker & local development

**Dockerfile (outline)**
```dockerfile
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY src/ src/
COPY config/ config/
ENTRYPOINT ["uv", "run", "evalgate"]
```
`golden/`, `prompts/` and `baselines/` are **mounted** at run time, not baked in. The same image then evaluates any repo's prompts, including the Code Review Assistant later.

**CLI**
```bash
evalgate run --target claude_direct --golden golden/ --out results/run.json --repeats 1
evalgate compare --baseline baselines/main.json --candidate results/run.json --policy config/thresholds.yaml
evalgate report --compare results/compare.json --format markdown > report.md
evalgate calibrate --labels calibration/human_labels/ --run results/run.json
evalgate promote --case cr-0142 --run results/run.json
```

**Fast local loops:**
- `--sample 30`: stratified subset, about $1, under a minute.
- `--only-slice security`
- `--target stub --inject regression=recall_drop`: tests the gate logic with no API cost.

**Windows dev (D:\Personal Projects\…):** use Docker Desktop with the WSL2 backend. Keep LF line endings (`.gitattributes: * text=auto eol=lf`), because Windows CRLF line endings would change the golden hashes.

---

## 10. Cost & runtime budget (per full PR run, rough)

| Item | Calls | Notes |
|---|---|---|
| App calls | 300 | Opus 5.5, about 3K input / 800 output tokens per case. Roughly $0.03/case, about **$9**. |
| Judge calls | ~300 × 6 metrics ≈ 1,800 | Sonnet 5.5 with prompt caching on rubric and context. Roughly **$5–8**. |
| **Total** | | About **$15 per full run**. `--sample` dev runs cost about $1. |
| Wall clock | | About 6–10 min at concurrency 8 (bounded by rate limits) |

Controls:
- Skip if no eval-relevant path changed.
- Cancel superseded runs.
- Cache app outputs by `(case_id, config_fingerprint)`, so re-running only the judge, e.g. after a rubric fix, doesn't re-call the app.
- A monthly budget guard: `max_eval_spend_usd` in config, checked before a run starts.

---

## 11. Security & reliability

- Secrets: `ANTHROPIC_API_KEY` only in GitHub encrypted secrets. Never logged. Not exposed to fork PRs.
- Golden data: no real secrets or PII in diffs. A scrubber runs in `promote`.
- Gate tampering: CODEOWNERS on `config/thresholds.yaml`, `golden/` and `baselines/`. `eval:override` is restricted to owners and printed in the PR comment for audit.
- Determinism of the harness itself: unit tests on `compare.py` and `aggregate.py`, using fixed fixture JSON (no API calls). The stub target has regression-injection modes so CI can prove the gate *does* fail when it should.
- Rate limits: async semaphore plus SDK retries. Partial results are saved per case, so a crash can resume (`--resume`).

---

## 12. Build plan (phases)

| Phase | Deliverable | Done when |
|---|---|---|
| **1. Skeleton** | Repo layout, `pyproject`, CLI stub, golden case schema, 20 seed cases, stub target | `evalgate run --target stub` produces results.json |
| **2. Deterministic metrics** | Schema, latency, tokens, cost, line-ref checks, aggregation | Unit tests green |
| **3. Claude target + judge** | `claude_direct` target, `DeepEvalBaseLLM` Claude wrapper, faithfulness / relevancy / hallucination | Scores on 20 cases look sane on manual review |
| **4. G-Eval rubrics** | Recall, precision, severity, actionability, injection rubrics | Rubric versions recorded |
| **5. Comparator + gate** | Paired bootstrap, thresholds.yaml, verdicts, markdown report | Stub regression injection → FAIL; identical config → PASS |
| **6. Golden set to 300** | Synthetic generation + manual curation, slice balance, holdout split | Manifest valid, v1.0.0 tagged |
| **7. CI** | Dockerfile, GHCR publish, `eval-pr.yml`, `eval-baseline.yml`, sticky comment, required check | Demo PR blocked by an intentionally worse prompt |
| **8. Calibration** | 80-case human labels, `calibrate` report, tuned thresholds | κ ≥ 0.6 documented |
| **9. Nightly + feedback loop** | Noise band, drift tracking, `promote` | First failure-derived cases merged (v1.1.0) |
| **10. Code Review Assistant hookup** | `src/code_review_assistant/`, `code-review.yml`, `feedback-harvest.yml`; `eval-reusable.yml` + `http` target for a separate repo | CRA prompt and model swaps gated; 👎 feedback flows into the golden set |

---

## 13. Open items to decide later

- How the golden cases get their first draft: synthesized with Claude from real OSS diffs plus injected bugs, or hand-curated from public CVE fixes. Both still need human review.
- Whether to add an HTML dashboard (trend charts from `baselines/history/`) or keep reporting to PR comments only.
- Exact threshold numbers. The values in §6.1 are starting points, to be replaced by calibration output in Phase 8.
