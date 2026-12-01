# LLM Regression Detection & Eval Gating System

Every prompt or model change is scored against a versioned golden set before it can merge. If quality, safety, format, latency or cost regress past set thresholds compared with the `main` baseline, the PR is blocked and a metric-diff comment is posted.

- **Harness:** DeepEval with a pinned Claude judge. Metrics: faithfulness, answer relevancy, hallucination rate, and five G-Eval rubrics (issue recall, precision, severity, actionability, prompt-injection resistance).
- **Deterministic checks:** JSON schema, line references that really exist in the diff, exact issue recall, false positives on clean diffs, refusals, truncation, latency, tokens and cost.
- **Gate:** each case is compared with its own baseline result, using bootstrap 95% CIs and a noise band learned from repeats. Also gated: hard fails, per-slice rules (e.g. security recall may never drop) and PASS→FAIL case flips.
- **CI:** Dockerized run in GitHub Actions, sticky PR comment, a required `eval-gate` check, auto-refreshed baseline, nightly drift detection, and a reusable workflow for other repos.

See [`architecture.md`](architecture.md) for the full design.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.lock && pip install -e ".[dev]"
pytest -q                                            # 43 offline tests, no API calls
evalgate golden validate
```

### Free dry run (stub target, no API key)

```bash
evalgate run --target stub --no-judge --repeats 3 --out results/base.json
evalgate promote-baseline results/base.json --baseline results/baseline.json --no-history
evalgate run --target stub --no-judge --inject recall_drop:0.3 --inject hallucinate:0.2 --out results/bad.json
evalgate compare --baseline results/baseline.json --candidate results/bad.json   # exit 1, see results/report.md
```

Stub injections: `recall_drop`, `hallucinate`, `schema_break`, `refuse`, `truncate`, `slow`, `verbose`, `severity_flip`. Format: `kind:rate[@slice,slice]` or `kind:factor=1.5`.

### Real run (Claude)

```bash
export ANTHROPIC_API_KEY=...                          # PowerShell: $env:ANTHROPIC_API_KEY="..."
evalgate run --sample 5 --out results/smoke.json      # cheap smoke test first
evalgate run --repeats 3 --out results/main.json      # full baseline
evalgate promote-baseline results/main.json           # writes baselines/main.json
```

Config lives in `config/`:
- `models.yaml`: the system under test (model, effort, prompt).
- `judge.yaml`: the pinned judge.
- `thresholds.yaml`: the gate policy.
- `pricing.yaml`: $ per 1M tokens.

Prompts are versioned in `prompts/code_review/`. To change one, add `system.v2.md`, point `manifest.yaml` → `active: v2`, and open a PR.

### Docker

```bash
docker build -t evalgate .
docker run --rm -v "$PWD:/work" -e ANTHROPIC_API_KEY evalgate run --sample 5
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

1. Add the repository secret `ANTHROPIC_API_KEY`.
2. In branch protection for `main`, require the checks **`eval-gate / gate`** and **`ci / test`**.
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
| 3 Claude target + DeepEval judge | ✅ code + offline tests; needs an API key for live runs |
| 4 G-Eval rubrics | ✅ (rubric r1) |
| 5 Comparator + gate + PR comment | ✅ |
| 6 Golden set → 300 cases | ⏳ 20 seed cases; generator in `scripts/build_seed_cases.py` |
| 7 Docker + GitHub Actions | ✅ (actionlint-clean; Docker flow tested locally) |
| 8 Judge calibration | ✅ tooling; needs ~80 human-labelled items |
| 9 Nightly + feedback loop | ✅ tooling |
| 10 Code Review Assistant hookup | ✅ `eval-reusable.yml` + `http` target; waiting on the assistant |
