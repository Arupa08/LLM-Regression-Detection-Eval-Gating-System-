# Judge calibration, 2026-12-09

**Question:** does the CI judge (Groq `openai/gpt-oss-120b`, judge j2 / rubric r2) score reviews the way a careful reviewer would?

**Setup**
- **Reviews:** 30 golden cases, stratified by slice and reviewed by the system under test (`qwen2.5-coder:7b`, prompt `code_review@v1`, local GPU). Run `2026-12-09T11-19-01Z_a13e7f3`.
- **Judge:** all 30 reviews scored on the three gated rubrics: issue recall, precision and groundedness. 29 cases have at least one of them, giving 86 items.
- **Raters:** each rater scored the same 86 items on a 0 / 0.25 / 0.5 / 0.75 / 1 scale in the labelling desk (`calibration/labeler/`), blind to the judge's scores.
  - **`claude-opus-5-5`:** an LLM rater, all 86 items, in `calibration/llm_labels/`. This is **not** a human rater, and the results below are labelled accordingly.
  - **`human-1`:** a human rater, 11 items from the first 4 cases, in `calibration/human_labels/`. Too few to support conclusions; reported for completeness.

## Results

### Judge vs. LLM rater (n = 28–29 per metric)

| Metric | ρ | MAE | pass/fail agreement | κ | Status |
|---|---:|---:|---:|---:|---|
| Issue recall | 0.93 | 0.03 | 97% | 0.93 | OK |
| Precision | 0.79 | 0.06 | 93% | n/a | OK |
| Groundedness | 0.41 | 0.11 | 93% | n/a | NEEDS_WORK |

κ is "n/a" where every rater label falls on the same side of the 0.5 pass threshold. In that case κ is 0 by construction whenever the judge disagrees even once, so it says nothing about the judge. The report falls back to raw agreement and MAE (`AGREEMENT_OK = 0.8`, `MAE_OK = 0.15`). This fix to `evalgate calibrate report` is part of the same change.

### Judge vs. human rater (n = 3–4 per metric; indicative only)

| Metric | n | ρ | MAE | agreement |
|---|---:|---:|---:|---:|
| Issue recall | 4 | 1.00 | 0.00 | 100% |
| Precision | 4 | 0.27 | 0.19 | 75% |
| Groundedness | 3 | 1.00 | 0.17 | 67% |

## What the disagreements show

**Issue recall is trustworthy.** It agrees with the rater on 28 of 29 cases. The one miss is `cr-3104`: the review flags the re-read JSON file as "opening a file in each call" rather than per key. The rater counted that as the expected issue, and the judge did not.

**Groundedness is not, and it fails in both directions:**
- **Too lenient on invented explanations.** The judge gave 1.0 to reviews whose findings point at the right line but explain it wrongly:
  - `cr-1104`: claims a `TypeError` and an "attacker could exploit" security hole for a lambda that just returns `False`.
  - `cr-2016`: says `init()` will run on every call, when actually it never runs on first use.
  - `cr-1107`: calls a time-zone regression a high-severity security issue.
- **Too harsh on line numbers.** It gave 0.0 to correct findings that sit one line off. In `cr-3304` the unsafe `yaml.load` is flagged on the comment line above it. The deterministic metrics already cover line accuracy (`det_line_ref_validity`, `det_issue_recall`), so groundedness should not.

The same line-number effect appears once in precision (`cr-3008`, judge 0.0 vs. rater 1).

## Recommendations

- **Keep gating on the judge's issue recall** at the current threshold of 0.5; κ is 0.93 at both the current and suggested thresholds.
- **Precision:** keep it gated. Agreement is 93% and MAE is 0.06.
- **Groundedness:** make it **report-only** until the rubric is revised. This is a follow-up: metric rules in `config/thresholds.yaml` don't support `severity: warn` yet, so this PR leaves the gate unchanged. The next rubric (r3) should say:
  - judge whether each claim about the code is true, not where the comment sits;
  - severity or type inflation, such as calling a bug "security", counts as an ungrounded claim.
  Then re-run this calibration.
- **Next calibration round:** the human subset should reach at least 30 items, so the headline numbers are human-vs-judge rather than LLM-vs-judge.

## Reproduce

```powershell
evalgate run --sample 30 --no-judge --concurrency 1 --out results/calib-app.json
evalgate run --sample 30 --cache --judge --judge-provider groq --judge-model openai/gpt-oss-120b --concurrency 1 --out results/calib-judged.json
evalgate calibrate sheet --run results/calib-judged.json --sample 200 --metric geval_issue_recall --metric geval_precision --metric geval_groundedness
evalgate calibrate report --run results/calib-judged.json --labels calibration/llm_labels --out-dir calibration/reports/llm
evalgate calibrate report --run results/calib-judged.json --labels calibration/human_labels --out-dir calibration/reports/human
```
