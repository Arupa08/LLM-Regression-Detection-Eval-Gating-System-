# LLM Regression Detection & Eval Gating System

Every prompt or model change is scored against a versioned golden set before it can merge. If quality, safety, format, latency or cost regress past set thresholds compared with the `main` baseline, the PR is blocked and a metric-diff comment is posted.

- **Harness:** DeepEval with a pinned LLM judge. Metrics: faithfulness, answer relevancy, hallucination rate, and five G-Eval rubrics (issue recall, precision, severity, actionability, prompt-injection resistance).
- **Deterministic checks:** JSON schema, line references that really exist in the diff, exact issue recall, false positives on clean diffs, refusals, truncation, latency, tokens and cost.
- **Golden set:** 300 versioned cases. 135 come from real bugs (BugsInPy), 45 from mutations of real code, and 100 from templates covering security, performance, style and prompt injection. See the [data card](golden/README.md).
- **Gate:** each case is compared with its own baseline result, using bootstrap 95% CIs and a noise band learned from repeats. Also gated: hard fails, per-slice rules (e.g. security recall may never drop) and PASS→FAIL case flips.
- **Providers:** **Ollama (free, local, default)**, Groq, Gemini, any OpenAI-compatible server, or Anthropic. The provider is a config change; temperature 0 plus a fixed seed gives near-deterministic local runs.
- **CI:** Dockerized run in GitHub Actions with an Ollama container, sticky PR comment, a required `eval-gate` check, auto-refreshed baseline, nightly drift detection, and a reusable workflow for other repos.

See [`architecture.md`](architecture.md) for the full design.

## Quick start (Windows + Ollama, free)

1. Install [Ollama](https://ollama.com/download), then pull the default models (each about 5 GB; run one at a time on an 8 GB GPU):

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

## GitHub setup

1. In branch protection for `main`, require the checks **`eval-gate / gate`** and **`ci / test`**.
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

## Status

| Phase | State |
|---|---|
| 1 Skeleton, golden loader, stub target | ✅ |
| 2 Deterministic metrics | ✅ |
| 3 LLM target + DeepEval judge (Ollama / Groq / Gemini / Anthropic) | ✅ live-tested against a real Ollama server in CI (`ollama-smoke`: 100% schema-valid, judge scores produced) |
| 4 G-Eval rubrics | ✅ (rubric r1) |
| 5 Comparator + gate + PR comment | ✅ |
| 6 Golden set → 300 cases | ✅ v1.0.0 (BugsInPy + mutations + templates), reproducible build |
| 7 Docker + GitHub Actions | ✅ ci + ollama-smoke green on GitHub; full PR gate (7B on CPU, 20-case sample) not yet exercised by a real PR |
| 8 Judge calibration | ✅ tooling; needs ~80 human-labelled items |
| 9 Nightly + feedback loop | ✅ tooling |
| 10 Code Review Assistant hookup | ✅ `eval-reusable.yml` + `http` target; waiting on the assistant |
