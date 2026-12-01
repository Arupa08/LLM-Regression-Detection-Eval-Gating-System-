#!/usr/bin/env bash
# Runs the PR eval: pick a comparable baseline (or do a dual run), run the candidate,
# compare, and expose the gate exit code. Used by .github/workflows/eval-pr.yml and
# runnable locally:  EG=evalgate BASE_DIR=../main-checkout scripts/ci_eval.sh
set -euo pipefail

EG=${EG:-evalgate}                       # command prefix, e.g. "docker run ... evalgate:pr"
REPEATS=${REPEATS:-1}
LABELS=${LABELS:-}
BASE_DIR=${BASE_DIR:-}                   # checkout of the PR base, used for a dual run
BASELINE=${BASELINE:-baselines/main.json}
EXTRA_ARGS=${EXTRA_ARGS:-}               # both runs, e.g. "--sample 20" for the CI profile
JUDGE_ARGS=${JUDGE_ARGS:-}               # judge selection, e.g. "--no-judge" or "--judge-provider groq --judge-model ..."
CAND_ARGS=${CAND_ARGS:-}                 # candidate only, e.g. "--models-config target/config/models.yaml --prompts-dir target/prompts"
MODELS_REL=${MODELS_REL:-config/models.yaml}   # paths inside BASE_DIR for the dual run
PROMPTS_REL=${PROMPTS_REL:-prompts}

mkdir -p results

write_failure_report() {
  cat > results/report.md <<MD
<!-- evalgate-report -->
## 🧪 Eval Gate: ❔ INCONCLUSIVE

The $1 eval run failed before it could be scored (see the workflow log: model server down, missing key,
unpullable model, or too many errors).

If this PR changes the provider/model and \`main\` has no stored baseline, the base config may not be
runnable here. Review manually, merge, and let **eval-baseline** create \`baselines/main.json\` on main.
MD
  if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "exit_code=2" >> "$GITHUB_OUTPUT"; fi
  exit 0
}

# shellcheck disable=SC2086
if $EG check-baseline --baseline "$BASELINE" $JUDGE_ARGS; then
  base_file="$BASELINE"
elif [ -n "$BASE_DIR" ] && [ -f "$BASE_DIR/$MODELS_REL" ]; then
  echo "::notice::Committed baseline is not comparable -> dual run (base prompt/model on the current golden set and judge)"
  # shellcheck disable=SC2086
  $EG run --quiet --repeats "$REPEATS" $EXTRA_ARGS $JUDGE_ARGS \
    --models-config "$BASE_DIR/$MODELS_REL" --prompts-dir "$BASE_DIR/$PROMPTS_REL" \
    --out results/base.json || base_failed=1
  base_file=results/base.json
  if [ "${base_failed:-0}" = "1" ]; then
    if [ -f "$BASELINE" ]; then
      write_failure_report baseline   # a baseline exists but can't be reproduced: don't guess
    fi
    echo "::warning::No committed baseline and the base branch config can't run (bootstrap PR): comparing the candidate with itself"
    base_file=results/run.json
  fi
else
  echo "::warning::No baseline and no base checkout: first run, comparing the candidate with itself"
  base_file=results/run.json
fi

# shellcheck disable=SC2086
$EG run --quiet --repeats "$REPEATS" $EXTRA_ARGS $JUDGE_ARGS $CAND_ARGS --out results/run.json \
  || write_failure_report candidate

set +e
$EG compare --baseline "$base_file" --candidate results/run.json --labels "$LABELS" \
  --out results/compare.json --report results/report.md
code=$?
set -e
echo "gate exit code: $code"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "exit_code=$code" >> "$GITHUB_OUTPUT"; fi
exit 0
