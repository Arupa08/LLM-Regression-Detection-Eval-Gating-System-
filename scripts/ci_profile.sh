#!/usr/bin/env bash
# Translate the CI profile (EVAL_SAMPLE / EVAL_JUDGE / EVAL_JUDGE_MODEL) into evalgate args.
# Shared by the PR gate, baseline refresh and nightly workflows so they always match.
set -euo pipefail

EVAL_SAMPLE=${EVAL_SAMPLE:-20}
EVAL_JUDGE=${EVAL_JUDGE:-off}
EVAL_JUDGE_MODEL=${EVAL_JUDGE_MODEL:-openai/gpt-oss-120b}
EVAL_JUDGE_SAMPLE=${EVAL_JUDGE_SAMPLE:-5}   # judged subset: Groq free tier is ~8k tokens/min

extra_args=""
promote_args=""
if [ "$EVAL_SAMPLE" != "all" ]; then
  extra_args="--sample $EVAL_SAMPLE"
  promote_args="--allow-sampled"
fi

judge_cfg=""
case "$EVAL_JUDGE" in
  off)    judge_args="--no-judge" ;;
  config) judge_args="--judge"; judge_cfg="config/judge.yaml" ;;
  groq)   judge_args="--judge --judge-provider groq --judge-model $EVAL_JUDGE_MODEL --judge-sample $EVAL_JUDGE_SAMPLE --judge-reasoning low" ;;
  *) echo "::error::EVAL_JUDGE must be off | config | groq (got '$EVAL_JUDGE')"; exit 1 ;;
esac

echo "profile: sample=$EVAL_SAMPLE judge=$EVAL_JUDGE"
{
  echo "extra_args=$extra_args"
  echo "judge_args=$judge_args"
  echo "judge_cfg=$judge_cfg"
  echo "promote_args=$promote_args"
} >> "${GITHUB_OUTPUT:-/dev/stdout}"
