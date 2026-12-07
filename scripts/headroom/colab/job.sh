#!/usr/bin/env bash
# One queue job on this VM. Secrets come from /root/.secrets.env.
set -euo pipefail
JOB=$1
DRIVE=${DRIVE:-/content/drive/MyDrive/dynspec-eagle3-v2/headroom}
LONG=${LONG:-/content/out/long}
LONG2=${LONG2:-/content/out/long2}
SHORT2=${SHORT2:-/content/out/short2}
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
             --counts math:450,code:150,stem:400 --seed 1 --with-first ;;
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
  # Round 2 (15 h plan). Long data: all outputs in $LONG2; short data in $SHORT2.
  lL1)     [ -f "$LONG2/selection.json" ] || python scripts/headroom/select_long.py \
             "$LONG/gen"/more0of1.jsonl --heldout 32 --out "$LONG2/selection.json"
           python scripts/headroom/long.py --out "$LONG2" --stages static,calib,gens \
             --static-spec "long:first:16384:42:300,long_s2:first:16384:43:300,short:first:2048:42:300,big:all:16384:42:600" \
             --tts-start big --gen-start big --gen-arms prefix,null,prompt ;;
  lL2)     python scripts/headroom/long.py --out "$LONG2" --stages sweep --gen-start big \
             --sweep "base,static,static:long,static:long_s2,static:short,static:big,gen:prefix,gen:prompt,gen:null@all;prefix_full~big,tts_full~big@all" ;;
  lL3)     python scripts/headroom/long.py --out "$LONG2" --stages short \
             --short-adapters static,static:long,static:short,static:big ;;
  lX1)     python scripts/headroom/long.py --out "$LONG2" --stages static \
             --static-spec "big_more:all:16384:42:1000:big,mix:all:16384:42:600::1117" ;;
  lX2)     python scripts/headroom/long.py --out "$LONG2" --stages sweep \
             --sweep "static:big_more,static:mix@all;tts_full~big~3e-4x3,tts_full~big~1e-4x6@0/2" ;;
  lX3)     python scripts/headroom/long.py --out "$LONG2" --stages short --short-tag _x \
             --short-adapters static,static:big,static:big_more,static:mix ;;
  cap2)    python scripts/headroom/run.py --out "$SHORT2" --stages capacity --dynamic-rank 16 \
             --capacity-plan 64:codes,64:generator,512:codes,512:generator ;;
  capc)    for c in 16 32 128 256; do
             python scripts/headroom/run.py --out "$SHORT2" --stages capacity --dynamic-rank 16 \
               --capacity-plan 64:codes --condition-dim $c; done ;;
  cap2lo)  python scripts/headroom/run.py --out "$SHORT2" --stages capacity --dynamic-rank 16 \
             --generator-lr 1e-4 --capacity-plan 64:codes,64:generator,512:codes,512:generator ;;
  gB)      python scripts/headroom/run.py --out "$SHORT2" --stages refresh --refresh-arms prompt --dynamic-rank 16 --variant b ;;
  gM1)     python scripts/headroom/run.py --out "$SHORT2" --stages refresh --refresh-arms prompt --variant m1 ;;
  gM2)     python scripts/headroom/run.py --out "$SHORT2" --stages refresh --refresh-arms prompt --dynamic-rank 16 --variant m2 --reader-steps 3 --reader-until 300 ;;
  gM3)     python scripts/headroom/run.py --out "$SHORT2" --stages refresh --refresh-arms prompt --dynamic-rank 16 --variant m3 --vicreg 0.1 ;;
  gM4)     python scripts/headroom/run.py --out "$SHORT2" --stages refresh --refresh-arms prompt --dynamic-rank 16 --variant m4 --advantage 1.0 ;;
  # EAGLE3 refresh benchmark (7 Dec plan). Small outputs on Drive ($RB),
  # token stores / features / checkpoints node-local ($RBL), features mirrored.
  rb*)
    RB=${RB:-/content/drive/MyDrive/dynspec-eagle3-v2/refresh-bench}
    RBL=${RBL:-/content/rb-local}
    [ -f /content/rb.env ] && source /content/rb.env  # per-VM settings (GPU memory, RAM)
    RBARGS=${RBARGS:-}
    RUN="python scripts/refresh_bench/run.py --out $RB --local $RBL $RBARGS"
    case "$JOB" in
      rbprep)  $RUN --stages prepare,features
               mkdir -p "$RB/mirror"; cp -a "$RBL"/*.npz "$RBL"/*.json "$RBL/features" "$RB/mirror/" ;;
      rblast)  $RUN --stages lastfeat; cp -a "$RBL/features" "$RB/mirror/" ;;
      rbtrain|rbtrain_*)  # rbtrain_f3+last -> --arms f3,last
               arms=${JOB#rbtrain}; arms=${arms#_}
               $RUN --stages train ${arms:+--arms ${arms//+/,}}
               mkdir -p "$RB/mirror/train"; cp -a "$RBL"/train/f3_factors.pt "$RB/mirror/train/" 2>/dev/null || true ;;
      rbeval|rbeval_*)  # rbeval_f1+f2+f3+g-last+g-last:null -> --eval-arms f1,f2,...
               arms=${JOB#rbeval}; arms=${arms#_}
               $RUN --stages eval ${arms:+--eval-arms ${arms//+/,}} ;;
      rboracle) $RUN --stages oracle,rep ;;
      rbover)  $RUN --stages overfit ;;
      rbtts)   $RUN --stages ttscal,tts ;;
      *) echo "unknown job $JOB"; exit 2 ;;
    esac ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
