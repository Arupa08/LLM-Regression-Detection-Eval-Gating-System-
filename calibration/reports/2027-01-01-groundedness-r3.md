# Groundedness rubric r3: recalibration (1 Jan 2027)

**Outcome:** r3 agrees with the rater better than r2 did (ρ 0.58 vs 0.41) and fixes the errors it was written for. It still misses the 0.7 bar, so **groundedness stays report-only** (`severity: warn` in `config/thresholds.yaml`). The remaining misses are cases where the judge would have to work out what the changed code actually does, not rubric wording.

## What changed in r3

The [9 Dec calibration](2026-12-09-judge-calibration.md) and the [faithfulness/hallucination report](2026-12-31-faithfulness-hallucination.md) found three problems with r2. r3 (`src/evalgate/metrics/geval_rubrics.py`) addresses each:

| r2 problem | r3 rule |
|---|---|
| Correct findings cited one line off scored 0 (`cr-3304`) | The cited line number doesn't count; `det_line_ref_validity` measures it |
| Wrong explanations scored 1.0 (`cr-1104` "TypeError", `cr-1107` "security") | Wrong failure mode, and severity or type inflation (calling a bug a security issue, "attacker could exploit" with no untrusted input), count as ungrounded |
| A false summary claim scored 1.0, since zero findings meant a perfect score (`cr-3204`) | Factual claims in the summary are checked too; score = grounded items / (findings + summary claims) |

Labels now record the rubric version they were scored under. A groundedness label from r2 counts as stale under r3, both in `evalgate calibrate report` and in the labelling desk, so the two rounds are never mixed.

## Setup

- **Reviews:** the same 30 reviews as the 9 Dec round (`qwen2.5-coder:7b`, prompt `code_review@v1`, golden v1.1.0), reused from the output cache, so the judge sees identical text.
- **Judge:** Groq `openai/gpt-oss-120b`, j2/r3, default reasoning effort (as on 9 Dec; CI uses `reasoning low` on 5 cases). Groundedness only: 30 calls. Run `2027-01-01T06-13-48Z_48adc46`, 0% judge errors. It was started on 31 Dec, hit the Groq daily quota after 24 cases and was finished from the judge cache the next day.
- **Rater:** `claude-opus-5-5` (an LLM rater, not a human) re-scored all 29 judged cases from the 9 Dec sheet against the exact r3 steps, **before** the r3 judge run, so blind to its scores. Labels in `calibration/llm_labels/r3/`. `cr-3401` has no label (it was unjudged on 9 Dec, so it wasn't on the sheet).

## Results

| Rubric | n | ρ | MAE | pass/fail agreement | Status |
|---|---:|---:|---:|---:|---|
| r2 (9 Dec, rater saw a one-line summary of the rubric) | 29 | 0.41 | 0.11 | 93% | NEEDS_WORK |
| **r3** (rater saw the exact steps) | 29 | **0.58** | 0.18 | 83% | NEEDS_WORK |

Generated report: [`llm/2027-01-01T06-13-48Z_48adc46.md`](llm/2027-01-01T06-13-48Z_48adc46.md). κ at the 0.5 threshold is 0.24. MAE and agreement look worse than r2 because the r3 rater marks many more items down (6 of 29 below 0.5, against none under r2), so there are more places to disagree; ρ is the comparable number.

**Fixed by r3** (judge score r2 → r3, rater in brackets):
- `cr-3204` 1.0 → 0.7 (0.75): catches the false "the function is commented out" summary claim.
- `cr-3304` 0.0 → 1.0 (1.0): the unsafe `yaml.load` flagged on the comment line above it now counts.
- `cr-1104` 1.0 → 0.5 (0): "TypeError" for a lambda that returns `False`, labelled a security vulnerability.
- `cr-1107` 1.0 → 0.5 (0.5): a time-zone regression labelled high-severity security.
- `cr-0008` 1.0 → 0.5 (0.25): a missing error check labelled security.

**Still missed** (judge 1.0, rater 0): the judge checks that the review describes the right lines, but doesn't work out what the change does:
- `cr-2016`: the review says `if inited: init()` makes `init()` run on every call. It actually never runs on first use.
- `cr-1096`: the summary says `--help` is now suggested "when no manual entry is found". The diff removes exactly that branch, so `--help` is always suggested.
- `cr-1057`: the summary says exceptions are handled "more gracefully". The diff stops catching `ValueError`.

**Rater-convention gaps** (smaller, arguable either way): `cr-1104` (the judge counts "updates YoutubeDL.py" as a grounded summary claim; the rater ignored such restatements), `cr-1058` and `cr-1097` (summaries that are half right).

## Recommendations

- **Keep groundedness report-only.** Precision already gates on "is this finding a real problem", which covers most of the same ground.
- **Next attempt, if any:** a rubric step that asks the judge to state the behaviour before and after the change, then check each claim against that; or a higher reasoning effort for this one metric. Either is a new judged run of ~30 calls.
- **Human labels (item 8)** now start from a clean r3 desk: old groundedness scores show as unscored again.

## Reproduce

```powershell
evalgate run --sample 30 --cache --judge --judge-provider groq --judge-model openai/gpt-oss-120b --judge-metric geval_groundedness --concurrency 1 --out results/calib-r3.json
evalgate calibrate sheet --run results/calib-judged.json --sample 200 --metric geval_groundedness
evalgate calibrate report --run results/calib-r3.json --labels calibration/llm_labels/r3 --out-dir calibration/reports/llm
```
