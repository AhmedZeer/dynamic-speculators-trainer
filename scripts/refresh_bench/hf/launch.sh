#!/usr/bin/env bash
# Launch one refresh-benchmark job on HF Jobs.
#
#   export HF_TOKEN=...        # compute account: pays for the job, owns the bucket
#   export THINK_HF_TOKEN=...  # account with read access to the thinking release
#   export SHORT_HF_TOKEN=...  # account with read access to the short-test release
#   RB_BUCKET=<ns>/<bucket> scripts/refresh_bench/hf/launch.sh JOB [FLAVOR] [TIMEOUT]
#
# JOB: smoke | prep | last | train | routers | eval | evalall | oracle | overfit | ttscal | tts
# Optional env passed through: RBARGS (extra run.py flags), ARMS, EVAL_ARMS,
# WANDB_API_KEY (as a secret), WANDB_PROJECT, WANDB_ENTITY.
# The job clones this repo at RB_SHA (default HEAD, must be pushed).
set -euo pipefail
JOB=$1
FLAVOR=${2:-rtx-pro-6000}
TIMEOUT=${3:-6h}
: "${RB_BUCKET:?set RB_BUCKET=<namespace>/<bucket>}"
: "${HF_TOKEN:?}" "${THINK_HF_TOKEN:?}" "${SHORT_HF_TOKEN:?}"
HF=${HF_CLI:-hf}
SHA=${RB_SHA:-$(git rev-parse HEAD)}
IMAGE=${RB_IMAGE:-vllm/vllm-openai:v0.31.0}
URL=https://github.com/AhmedZeer/dynamic-speculators-trainer
git fetch -q origin && git merge-base --is-ancestor "$SHA" "$(git rev-parse '@{u}')" \
  || { echo "commit $SHA is not pushed"; exit 1; }
# wandb: the key goes as a secret, project/entity as plain settings, when set.
WANDB=()
[ -n "${WANDB_API_KEY:-}" ] && WANDB+=(--secrets WANDB_API_KEY)
[ -n "${WANDB_PROJECT:-}" ] && WANDB+=(-e WANDB_PROJECT="$WANDB_PROJECT")
[ -n "${WANDB_ENTITY:-}" ] && WANDB+=(-e WANDB_ENTITY="$WANDB_ENTITY")
exec $HF jobs run --flavor "$FLAVOR" --timeout "$TIMEOUT" --detach \
  --name "rb-$JOB" --label refresh-bench \
  --secrets HF_TOKEN --secrets THINK_HF_TOKEN --secrets SHORT_HF_TOKEN \
  -e RB_BUCKET="$RB_BUCKET" -e RB_SHA="$SHA" -e RB_IMAGE="$IMAGE" \
  -e RBARGS="${RBARGS:-}" -e ARMS="${ARMS:-}" -e EVAL_ARMS="${EVAL_ARMS:-}" "${WANDB[@]}" \
  "$IMAGE" bash -c "set -e; command -v git >/dev/null || \
(apt-get update -qq && apt-get install -y -qq git >/dev/null); git clone -q $URL /repo; cd /repo; git checkout -q \$RB_SHA; \
exec bash scripts/refresh_bench/hf/job.sh $JOB"
