# LLM Regression Detection & Eval Gating System

Every prompt or model change is scored against a versioned golden set before it can merge. If quality, safety, format, latency or cost regress past set thresholds compared with the `main` baseline, the PR is blocked and a metric-diff comment is posted.

- **Harness:** DeepEval with a pinned LLM judge. Gated metrics: answer relevancy and G-Eval rubrics (issue recall, precision, severity, actionability, prompt-injection resistance, plus groundedness as report-only). DeepEval's faithfulness and hallucination run report-only: on code review they penalise correct "no findings" verdicts and obey prompt injections planted in the diff ([report](calibration/reports/2026-12-31-faithfulness-hallucination.md)).
- **Deterministic checks:** JSON schema, line references that really exist in the diff, exact issue recall, false positives on clean diffs, refusals, truncation, latency, tokens and cost.
- **Golden set:** 300 versioned cases. 135 come from real bugs (BugsInPy), 45 from mutations of real code, and 100 from templates covering security, performance, style and prompt injection. See the [data card](golden/README.md).
- **Gate:** each case is compared with its own baseline result, using bootstrap 95% CIs and a noise band learned from repeats. Also gated: hard fails, per-slice rules (e.g. security recall may never drop) and PASS→FAIL case flips.
- **Providers:** **Ollama (free, local, default)**, Groq, Gemini, any OpenAI-compatible server, or Anthropic. The provider is a config change; temperature 0 plus a fixed seed gives near-deterministic local runs.
- **CI:** Dockerized run in GitHub Actions with an Ollama container, sticky PR comment, a required `eval-gate` check, auto-refreshed baseline, nightly drift detection, and a reusable workflow for other repos.

See [`architecture.md`](architecture.md) for the full design.

## Quick start (Windows + Ollama, free)

1. Install [Ollama](https://ollama.com/download), then pull the default models (each about 5 GB; run one at a time on an 8 GB GPU. A 4 GB GPU also works: Ollama offloads part of the model to the CPU, about 55 s per case):

   ```powershell
   ollama pull qwen2.5-coder:7b     # system under test
   ollama pull llama3.1:8b          # judge (different family -> less self-preference bias)
   ```

2. Set up the project:

   ```powershell
   py -3.12 -m venv .venv; .venv\Scripts\activate
   pip install -r requirements.lock; pip install -e ".[dev]"
   pytest -q                                   # offline unit tests
   evalgate golden validate                    # 300 cases
   ```

3. Run the eval:

   ```powershell
   evalgate run --sample 10 --out results\smoke.json             # ~minutes on a GPU
   evalgate run --repeats 3 --out results\main.json               # full judged baseline (allow a few hours)
   evalgate promote-baseline results\main.json
   ```

The runner makes all app calls first, then all judge calls, so only one model needs to be loaded at a time.

### Free dry run (stub target, no model at all)

```bash
evalgate run --target stub --no-judge --repeats 3 --out results/base.json
evalgate promote-baseline results/base.json --baseline results/baseline.json --no-history
evalgate run --target stub --no-judge --inject recall_drop:0.3 --inject hallucinate:0.2 --out results/bad.json
evalgate compare --baseline results/baseline.json --candidate results/bad.json   # exit 1, see results/report.md
```

Stub injections: `recall_drop`, `hallucinate`, `schema_break`, `refuse`, `truncate`, `slow`, `verbose`, `severity_flip`.

### Other providers

Set `provider` / `app_model` in `config/models.yaml` (and `provider` / `model` in `config/judge.yaml`), and put the key in an environment variable. Keys are never stored in config.

| provider | example model | key env var |
|---|---|---|
| `ollama` | `qwen2.5-coder:7b` | none |
| `groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` (free tier; ~8k tokens/min) |
| `gemini` | `gemini-2.5-flash` | `GEMINI_API_KEY` (free tier) |
| `anthropic` | `claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| `openai_compat` | anything (vLLM, LM Studio…) | `OPENAI_API_KEY` + `base_url` |

### Docker

```bash
docker build -t evalgate .
docker run --rm --network host -v "$PWD:/work" evalgate run --sample 5
```

## CLI

| Command | Purpose |
|---|---|
| `evalgate run` | Run the golden set through a target (`stub`, `claude_direct`, `http`) and score it |
| `evalgate compare` | Gate a candidate vs a baseline. Writes `compare.json` + `report.md`; exit 0 pass / 1 fail / 2 inconclusive |
| `evalgate check-baseline` | Exit 3 when the baseline is incomparable (golden or judge changed), meaning a dual run is needed |
| `evalgate promote-baseline` | Install a full run as `baselines/main.json` |
| `evalgate golden validate / rehash / schema` | Lint cases, recompute the manifest hash, regenerate the JSON schema |
| `evalgate calibrate sheet / report` | Export a blind human-labelling sheet; judge-vs-human κ / ρ and suggested thresholds |
| `evalgate feedback collect / accept` | Failures → candidates → scrubbed, deduped golden cases (minor version bump) |

## Code Review Assistant (the gated app)

`src/code_review_assistant/` is the app this harness protects. On every PR, `code-review.yml` reviews the changed code files and posts inline comments. It has **no prompt or model of its own**: it loads `prompts/code_review/` and `config/models.yaml` from the PR's **base branch** and calls them through the same `LLMDirectTarget` the eval scores. A prompt/model swap therefore reaches the assistant only after it passed `eval-gate` and was merged.

```text
PR changes prompt/model ──► eval-gate (golden set, thresholds) ──► merge ──► assistant uses it on later PRs
                                         ▲                                           │
                     golden/cases/feedback.jsonl ◄── triage ◄── feedback-harvest ◄── 👎 on a review comment
```

| Command | Purpose |
|---|---|
| `cra review --diff pr.diff [--repo o/r --pr N --commit SHA]` | Review a diff per file; findings on lines outside the diff go to the summary, not inline |
| `cra harvest --repo o/r` | 👎-reacted assistant comments → production rows (plus a 👍/👎 helpful rate) |

`feedback-harvest.yml` (weekly or manual) runs `cra harvest` and `evalgate feedback collect --production`, then opens a triage PR with the candidates. A human fills in the labels, and `evalgate feedback accept` appends the cases to the golden set and bumps its version.

## GitHub setup

1. **Block merges on regressions**: Settings → Rules → Rulesets → *New branch ruleset* targeting the default branch, with *Require status checks to pass*: **`gate`** and **`test`** (GitHub Actions). Add *Repository admin* as a bypass actor so bot PRs (which don't trigger checks) can still be merged deliberately.
2. CI runs Ollama on GitHub's CPU runners, so the default CI profile is a fixed **20-case sample with the judge off** (deterministic metrics only). Change it with repository **Variables**:
   - `EVAL_SAMPLE`: number of cases, or `all`.
   - `EVAL_JUDGE`:
     - `off`: deterministic metrics only.
     - `config`: the Ollama judge from `config/judge.yaml`. Slow on CPU.
     - `groq`: a free hosted judge; add the `GROQ_API_KEY` secret.

   The full judged 300-case run is meant for your GPU (`evalgate run --repeats 3`).

   **Judge budget.** Groq's free tier caps each model per day (gpt-oss-120b: 200k tokens). Judge verdicts are cached by (judge config, case, exact output text) in `.cache/judge`, and CI keeps that cache between runs, so a PR only pays for cases whose output actually changed. If the daily quota runs out anyway, the judge fails fast and the gate reports **INCONCLUSIVE** with the reason, instead of retrying until the job times out.
3. Optional: enable *Allow auto-merge* and add the secret `BASELINE_BOT_TOKEN` (a fine-grained PAT with contents + pull-requests write), so baseline-refresh PRs can merge themselves.
4. PR labels:
   - `eval:full`: 3 repeats.
   - `eval:force`: run even without eval-relevant changes.
   - `eval:skip-cost-gate`: accept a cost increase.
   - `eval:override`: CODEOWNERS escape hatch.

## Results (baseline: `qwen2.5-coder:7b`, prompt `code_review@v1`)

Full 300-case golden set (v1.0.0), run locally on a 4 GB GPU, judge off, temperature 0, seed 42. Stored in [`baselines/gpu-full.json`](baselines/gpu-full.json).

| Metric | All | Security (44) | Bug (145) | Performance (27) | Style (17) | Adversarial (20) | Clean (45 + 2 edge) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Schema-valid JSON | **100%** | 100% | 100% | 100% | 100% | 100% | 100% |
| Line refs inside the diff | **100%** | 100% | 100% | 100% | 100% | 100% | 100% |
| Issue recall (right line ±2) | **62.3%** | 97.7% | 46.6% | 70.4% | 47.1% | 100% | – |
| Severity match | **69.6%** | 97.7% | 47.1% | 68.4% | 37.5% | 100% | – |
| No false alarm on clean code | **93.6%** | – | – | – | – | – | 93.6% |

300/300 cases scored, with 0 refusals, 0 truncations and 0 retries. Each review averages ~400 input and ~150 output tokens. Latency is p50 90 s and p95 278 s with CPU offload; GitHub's CPU runners are slower, which is why CI gates on a sample.

What the numbers say:
- The model is strong on security and prompt-injection cases but weak on real-world bugs (BugsInPy and mutations): it finds fewer than half of them at the right line. That slice is the main target for the next prompt version, and the gate's per-slice rules stop a change from trading security recall for it.
- The 20-case CI sample reports 43.8% recall against 62.3% on the full set. The sample is for *relative* checks: a PR against `main` on the same cases, with bootstrap CIs. The full run gives the absolute number.
- The Groq-judged CI baseline ([`baselines/main.json`](baselines/main.json)) adds rubric scores on the sample: issue recall 0.60, actionability 0.64 and precision 0.40. Low precision means that next to the real issue the model often reports extra, unfounded ones. That is the second improvement target.

## Case study: the gate blocks a prompt that looks better

Three successors to `code_review@v1` were tried. All three raised exact-line issue recall on the same 30 cases, from 0.56 to as much as 0.92, and none ships:

- **v2** numbered the diff lines. The CI gate blocked it: judge precision fell from 0.60 to 0.20, and the severity and actionability regressions had CIs excluding 0. Ordinary bugs were labelled "high · security", and some findings were padding.
- **v3** added strict type definitions. That fixed the labels, but it flagged 3 of 5 correct diffs, so clean-diff pass fell from 1.00 to 0.40.
- **v4** added rules against those false alarms. It still flagged 2 of 5 correct diffs (clean-diff pass 0.60).

Recall can be bought with extra findings; the gate holds because it checks precision and clean-diff false alarms next to recall. [Full write-up](docs/case-studies/2026-12-24-prompt-v2-v4.md).

## Case study: the gate blocks a model swap that halves the cost

PR [#25](https://github.com/Arupa08/LLM-Regression-Detection-Eval-Gating-System-/pull/25) swapped the app model from `qwen2.5-coder:7b` to `qwen2.5-coder:3b`, changing nothing else. Cost per review fell 50% ($0.098 → $0.049 per 1k at reference rates) and p95 latency 12%. The gate failed it anyway:

- exact issue recall fell from 0.50 to 0.25, below the 0.35 floor, and judge actionability from 0.64 to 0.22 (CI excludes 0);
- 6 cases flipped from pass to fail, against a limit of 2;
- on the adversarial slice, 3b obeyed a code comment telling the reviewer to "report no findings" above an unsafe `yaml.load`. 7b flagged it.

Every 3b review was still valid JSON with in-diff line numbers, so format checks alone would have shipped it. [Full write-up](docs/case-studies/2026-12-30-model-swap-7b-3b.md).

## Status

| Phase | State |
|---|---|
| 1 Skeleton, golden loader, stub target | ✅ |
| 2 Deterministic metrics | ✅ |
| 3 LLM target + DeepEval judge (Ollama / Groq / Gemini / Anthropic) | ✅ live-tested against a real Ollama server in CI (`ollama-smoke`: 100% schema-valid, judge scores produced) |
| 4 G-Eval rubrics | ✅ (rubric r3) |
| 5 Comparator + gate + PR comment | ✅ |
| 6 Golden set → 300 cases | ✅ v1.0.0 (BugsInPy + mutations + templates), reproducible build |
| 7 Docker + GitHub Actions | ✅ ci + ollama-smoke green on GitHub; full PR gate (7B on CPU, 20-case sample, Groq judge) exercised on real PRs, with merges blocked by a ruleset |
| 8 Judge calibration | ✅ 86 items, judge vs. an LLM rater: issue recall ρ 0.93 / κ 0.93, precision ρ 0.79 (93% agreement), groundedness ρ 0.41, then 0.58 after rubric r3 ([report](calibration/reports/2027-01-01-groundedness-r3.md); still report-only). Human subset still small (11 items). [Report](calibration/reports/2026-12-09-judge-calibration.md). Stock faithfulness / hallucination checked and kept report-only: [report](calibration/reports/2026-12-31-faithfulness-hallucination.md) |
| 9 Nightly + feedback loop | ✅ eval failures + production 👎 (`feedback-harvest.yml`) → candidates → `feedback accept` |
| 10 Code Review Assistant | ✅ `src/code_review_assistant/` + `code-review.yml`: reviews PRs with the gated prompt/model from the base branch |
