#!/usr/bin/env bash
# One EAGLE3 refresh-benchmark job inside an HF Jobs container (launch.sh starts it
# from a clone of the repo at a pinned commit).
#
# State lives in the HF bucket $RB_BUCKET: out/ (results, provenance) and local/
# (token stores, features, checkpoints). It is pulled at the start, pushed every
# 30 min and at exit, so every job resumes from what the previous ones left.
# Secrets: HF_TOKEN (models, R01, bucket), THINK_HF_TOKEN (the thinking release),
# SHORT_HF_TOKEN (the short-test release).
set -euo pipefail
JOB=$1
ROOT=${ROOT:-/data/rb}
OUT=$ROOT/out
RBL=$ROOT/local
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
export RB_JOB=$JOB HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

PY=$(command -v python3 || command -v python)
pipi() {  # the vLLM image installs with uv and may ship without pip
  if "$PY" -m pip --version >/dev/null 2>&1; then "$PY" -m pip install -q "$@"
  else uv pip install --system --python "$PY" -q "$@"; fi
}
t0=$SECONDS
pipi -e ./hs_connectors
pipi -e '.[generator]'
if command -v hf >/dev/null && hf buckets --help >/dev/null 2>&1; then HF=hf
else
  if command -v uv >/dev/null; then uv venv -q /opt/hfcli && uv pip install -q --python /opt/hfcli/bin/python 'huggingface_hub>=1.4'
  else "$PY" -m venv /opt/hfcli && /opt/hfcli/bin/pip install -q 'huggingface_hub>=1.4'; fi
  HF=/opt/hfcli/bin/hf
fi
echo "install: $((SECONDS - t0)) s; python $PY; hf $HF"
"$PY" -c 'import torch, vllm, huggingface_hub as h; print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU", "| vllm", vllm.__version__, "| hub", h.__version__)'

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

RUN=("$PY" scripts/refresh_bench/run.py --out "$OUT" --local "$RBL")
# shellcheck disable=SC2206
EXTRA=(${RBARGS:-})
case "$JOB" in
  smoke)   "$PY" -c 'import speculators.generator.refresh_bench' ;;
  prep)    "${RUN[@]}" "${EXTRA[@]}" --stages prepare,features ;;
  last)    "${RUN[@]}" "${EXTRA[@]}" --stages lastfeat ;;
  train)   "${RUN[@]}" "${EXTRA[@]}" --stages train ${ARMS:+--arms "$ARMS"} ;;
  eval)    "${RUN[@]}" "${EXTRA[@]}" --stages eval ${EVAL_ARMS:+--eval-arms "$EVAL_ARMS"} ;;
  evalall) # main arms on every long-test row and the short test, then the input
           # controls on the paired subset (two passes, one job)
           G="g-last,g-ub512,g-ub1024,g-ub2048"
           "${RUN[@]}" "${EXTRA[@]}" --stages eval --eval-arms "f1,f2,f3,$G"
           C=$(for g in ${G//,/ }; do printf '%s:null,%s:shuffled,%s:neighbour,' $g $g $g; done)
           "${RUN[@]}" "${EXTRA[@]}" --stages eval --eval-sets long --eval-rows paired \
             --eval-arms "${C%,}" ;;
  routers) # D4/D16 domain routers, then floors and routers on the long and short tests
           "${RUN[@]}" "${EXTRA[@]}" --stages routers,eval --eval-arms f1,f2,f3,d4,d16 ;;
  oracle)  "${RUN[@]}" "${EXTRA[@]}" --stages oracle,rep ;;
  overfit) "${RUN[@]}" "${EXTRA[@]}" --stages overfit ;;
  ttscal)  "${RUN[@]}" "${EXTRA[@]}" --stages ttscal ;;
  tts)     "${RUN[@]}" "${EXTRA[@]}" --stages tts ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
