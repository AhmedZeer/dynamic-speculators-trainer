#!/usr/bin/env bash
# One EAGLE3 refresh-benchmark job inside an HF Jobs container (launch.sh starts it
# from a clone of the repo at a pinned commit).
#
# State lives in the HF bucket $RB_BUCKET: out/ (results, provenance) and local/
# (token stores, features, checkpoints). It is pulled at the start, pushed every
# 30 min and at exit, so every job resumes from what the previous ones left.
# Secrets: HF_TOKEN (models, R01, bucket), THINK_HF_TOKEN (the thinking release).
set -euo pipefail
JOB=$1
ROOT=${ROOT:-/data/rb}
OUT=$ROOT/out
RBL=$ROOT/local
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

t0=$SECONDS
python -m pip install -q -e ./hs_connectors
python -m pip install -q -e '.[generator]'
python -m venv /opt/hfcli && /opt/hfcli/bin/pip install -q 'huggingface_hub>=1.4'
HF=/opt/hfcli/bin/hf
echo "install: $((SECONDS - t0)) s"
python -c 'import torch, vllm; print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU", "| vllm", vllm.__version__)'

mkdir -p "$OUT" "$RBL"
t0=$SECONDS
$HF buckets sync "hf://buckets/$RB_BUCKET" "$ROOT" -q
echo "pull: $((SECONDS - t0)) s, $(du -sh "$ROOT" | cut -f1)"

push() { $HF buckets sync "$ROOT" "hf://buckets/$RB_BUCKET" -q || echo "push failed"; }
( while sleep 1800; do push; done ) &
SYNC=$!
finish() {
  rc=$?
  kill "$SYNC" 2>/dev/null || true
  # The vLLM provenance dir is shared by every job: keep this job's copy.
  prov=$OUT/provenance/$JOB-$STAMP
  mkdir -p "$prov"
  [ -d "$OUT/provenance/vllm" ] && mv "$OUT/provenance/vllm" "$prov/vllm"
  { echo "job $JOB exit $rc"; echo "started $STAMP finished $(date -u +%Y%m%dT%H%M%SZ)"
    echo "git $(git rev-parse HEAD)"; echo "image ${RB_IMAGE:-unknown}"
    echo "args ${RBARGS:-} arms=${ARMS:-} eval_arms=${EVAL_ARMS:-}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
  } > "$prov/hf_job.txt"
  push
  exit $rc
}
trap finish EXIT
trap 'exit 143' TERM

RUN=(python scripts/refresh_bench/run.py --out "$OUT" --local "$RBL")
# shellcheck disable=SC2206
EXTRA=(${RBARGS:-})
case "$JOB" in
  smoke)   python -c 'import speculators.generator.refresh_bench' ;;
  prep)    "${RUN[@]}" "${EXTRA[@]}" --stages prepare,features ;;
  last)    "${RUN[@]}" "${EXTRA[@]}" --stages lastfeat ;;
  train)   "${RUN[@]}" "${EXTRA[@]}" --stages train ${ARMS:+--arms "$ARMS"} ;;
  eval)    "${RUN[@]}" "${EXTRA[@]}" --stages eval ${EVAL_ARMS:+--eval-arms "$EVAL_ARMS"} ;;
  oracle)  "${RUN[@]}" "${EXTRA[@]}" --stages oracle,rep ;;
  overfit) "${RUN[@]}" "${EXTRA[@]}" --stages overfit ;;
  ttscal)  "${RUN[@]}" "${EXTRA[@]}" --stages ttscal ;;
  tts)     "${RUN[@]}" "${EXTRA[@]}" --stages tts ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
