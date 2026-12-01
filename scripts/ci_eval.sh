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
EXTRA_ARGS=${EXTRA_ARGS:-}               # both runs, e.g. "--sample 30" for a cheap smoke gate
CAND_ARGS=${CAND_ARGS:-}                 # candidate only, e.g. "--models-config target/config/models.yaml --prompts-dir target/prompts"
MODELS_REL=${MODELS_REL:-config/models.yaml}   # paths inside BASE_DIR for the dual run
PROMPTS_REL=${PROMPTS_REL:-prompts}

mkdir -p results

if $EG check-baseline --baseline "$BASELINE"; then
  base_file="$BASELINE"
elif [ -n "$BASE_DIR" ] && [ -f "$BASE_DIR/$MODELS_REL" ]; then
  echo "::notice::Committed baseline is not comparable -> dual run (base prompt/model on the current golden set and judge)"
  # shellcheck disable=SC2086
  $EG run --quiet --repeats "$REPEATS" $EXTRA_ARGS \
    --models-config "$BASE_DIR/$MODELS_REL" --prompts-dir "$BASE_DIR/$PROMPTS_REL" \
    --out results/base.json
  base_file=results/base.json
else
  echo "::warning::No baseline and no base checkout: first run, comparing the candidate with itself"
  base_file=results/run.json
fi

# shellcheck disable=SC2086
$EG run --quiet --repeats "$REPEATS" $EXTRA_ARGS $CAND_ARGS --out results/run.json

set +e
$EG compare --baseline "$base_file" --candidate results/run.json --labels "$LABELS" \
  --out results/compare.json --report results/report.md
code=$?
set -e
echo "gate exit code: $code"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "exit_code=$code" >> "$GITHUB_OUTPUT"; fi
exit 0
