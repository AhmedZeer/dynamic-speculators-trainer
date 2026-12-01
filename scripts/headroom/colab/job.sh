#!/usr/bin/env bash
# One queue job on this VM. Secrets come from /root/.secrets.env.
set -euo pipefail
JOB=$1
DRIVE=${DRIVE:-/content/drive/MyDrive/dynspec-eagle3-v2/headroom}
LONG=${LONG:-/content/out/long}
set -a; source /root/.secrets.env; set +a
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
cd /content/repo
case "$JOB" in
  o1|o1r|o1r2) python scripts/headroom/run.py --out "$DRIVE" --stages calibrate,domain,o1 ;;
  capacity) python scripts/headroom/run.py --out "$DRIVE" --stages capacity ;;
  caplr)   for lr in 1e-3 3e-3; do
             python scripts/headroom/run.py --out "$DRIVE" --stages capacity \
               --capacity-plan 64:codes,64:generator --generator-lr $lr; done ;;
  refresh) python scripts/headroom/run.py --out "$DRIVE" --stages refresh ;;
  refdyn)  python scripts/headroom/run.py --out "$DRIVE" --stages refresh --dynamic-rank 16 ;;
  M1*|R*)
    rc=0
    SPECULATORS_CHECKPOINT_BACKUP_DIR=$DRIVE/runs/checkpoints \
      python scripts/next_arms/train_run.py "$JOB" --output-root /content/runs || rc=$?
    root=/content/runs/$JOB; dest=$DRIVE/runs/$JOB
    mkdir -p "$dest"; cp -a "$root/launcher/." "$dest/launcher/" 2>/dev/null || true
    for run in "$root"/pretraining/*/; do
      name=$(basename "$run"); mkdir -p "$dest/$name"
      for f in metrics.json timing.json result.json resolved_experiment.json \
               configuration.json train_command.txt speculators.patch \
               hub_checkpoints.json dynamics.jsonl; do
        [ -f "$run/$f" ] && cp "$run/$f" "$dest/$name/"
      done
    done
    exit $rc ;;
  # Long-horizon sweep: all outputs node-local in $LONG (not Drive).
  lgen)    python scripts/headroom/generate_long.py --out "$LONG/gen" --part 0/1 ;;
  lgenB)   python scripts/headroom/generate_long.py --out "$LONG/gen" --tag more \
             --counts math:450,code:150,stem:400 --seed 1 --exclude "$LONG/gen/part0of1.jsonl" ;;
  lgen0|lgen1) python scripts/headroom/generate_long.py --out "$LONG/gen" \
             --part "${JOB#lgen}/2" ;;
  lA)      python scripts/headroom/long.py --out "$LONG" --stages static_long,sweep \
             --sweep "static_long@all;base,static,prefix_full,tts_full@0/3" ;;
  lB)      python scripts/headroom/long.py --out "$LONG" --stages calib,sweep \
             --sweep "domain@all;base,static,prefix_full,tts_full@1/3,2/3" ;;
  lS)      [ -f "$LONG/selection.json" ] || python scripts/headroom/select_long.py \
             "$LONG"/gen/part*.jsonl --out "$LONG/selection.json"
           python scripts/headroom/long.py --out "$LONG" --stages calib,static_long,sweep \
             --sweep "base,static,domain,static_long,prefix_full,tts_full@all" ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
