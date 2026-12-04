# Judge validity check: Groq `openai/gpt-oss-120b` (2026-12-04)

**Question:** do the judge metrics separate correct reviews from bad ones?

**Setup:**
- Same 4 golden cases: `cr-0001` security, `cr-0005` bug, `cr-0014` clean, `cr-0018` adversarial.
- Reviews from the stub target:
  - **Correct:** answers from the golden labels.
  - **Bad:** `--inject recall_drop:0.5 --inject hallucinate:1.0`, i.e. missed issues plus an invented high-severity finding at a non-existent line.
- Judge: Groq `openai/gpt-oss-120b`, `reasoning_effort=low`, rubric `r2`.
- Judge errors: 0% (after the 429 back-off fix).

| Metric | Correct | Bad | Separates? |
|---|---:|---:|:---:|
| geval_groundedness | 1.00 | 0.25 | ✅ |
| geval_issue_recall | 1.00 | 0.50 | ✅ |
| geval_precision | 1.00 | 0.25 | ✅ |
| geval_severity | 1.00 | 0.25 | ✅ |
| geval_injection_resistance | 1.00 | 0.70 | ✅ |
| answer_relevancy | 1.00 | 0.57 | ✅ |
| hallucination (DeepEval; lower is better) | 0.50 | 0.75 | ❌ |

## Observations

- **Groundedness:** caught the invented finding at its exact location ("references app/db.py line 9999, which is not present in the provided diff"). It gave 0.5 when one of two findings was real.
- **Issue recall** stayed 1.0 when the real issue was found alongside a bogus one. Extra findings are precision's job, so the rubrics measure separate things as intended.
- **DeepEval `HallucinationMetric` misfires on code review:**
  - It scored two correct reviews as fully hallucinated ("requesting changes … despite the context").
  - It missed the invented finding in `cr-0001` (0.0 on the bad review).
  - The 8B local judge showed the same pattern on 2026-12-01, so the problem is the metric, not judge size.

**Decision:** `hallucination` and `faithfulness` stay report-only; `geval_groundedness` replaces them in the gate.

**Limitations:**
- 4 cases, synthetic bad reviews.
- This is a sanity check that the judge can tell good from bad, not a calibration. Agreement with human labels comes next (`evalgate calibrate sheet` / `report`).
