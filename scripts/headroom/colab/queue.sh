#!/usr/bin/env bash
# Work through /content/queue.txt one job at a time; poll for new lines when
# idle. A line "STOP" ends the queue (QUEUE_STATUS=DONE) so the watcher stops
# the VM. A newer /content/repo.tar.gz is unpacked before each job.
#   job status:   $DRIVE/logs/<job>/STATUS   (RUNNING|DONE|FAILED:<rc> <ts>)
#   queue status: $DRIVE/logs/QUEUE_STATUS   (SETUP|IDLE|RUNNING <job>|DONE <ts>)
set -uo pipefail
DRIVE=${DRIVE:-/content/drive/MyDrive/dynspec-eagle3-v2/headroom}
export DRIVE
LOGS=$DRIVE/logs
mkdir -p "$LOGS" /content/logs
touch /content/queue.txt
ts() { date -u +%FT%TZ; }
echo "SETUP $(ts)" > "$LOGS/QUEUE_STATUS"
# A setup started earlier (before Drive was mounted) must finish first.
while [ -f /content/setup.pid ] && kill -0 "$(cat /content/setup.pid)" 2>/dev/null; do
  sleep 15; done
bash /content/setup.sh > /content/logs/setup.log 2>&1 || {
  cp /content/logs/setup.log "$LOGS/"; echo "FAILED:setup $(ts)" > "$LOGS/QUEUE_STATUS"; exit 1; }
cp /content/logs/setup.log "$LOGS/"
tar -xzf /content/repo.tar.gz -C /content/repo && touch /content/.unpacked
idle_since=""
while true; do
  next=""
  while read -r job; do
    job=$(echo "${job%%#*}" | xargs)
    [ -z "$job" ] && continue
    if [ "$job" = STOP ]; then next=STOP; break; fi
    st=$(cat "$LOGS/$job/STATUS" 2>/dev/null || true)
    case "$st" in DONE*|FAILED*) continue;; esac
    next=$job; break
  done < /content/queue.txt
  if [ "$next" = STOP ]; then echo "DONE $(ts)" > "$LOGS/QUEUE_STATUS"; exit 0; fi
  if [ -z "$next" ]; then
    [ -z "$idle_since" ] && idle_since=$(ts)
    echo "IDLE $idle_since" > "$LOGS/QUEUE_STATUS"; sleep 60; continue
  fi
  idle_since=""
  if [ /content/repo.tar.gz -nt /content/.unpacked ]; then
    tar -xzf /content/repo.tar.gz -C /content/repo && touch /content/.unpacked
  fi
  mkdir -p "$LOGS/$next"
  echo "RUNNING $next $(ts)" > "$LOGS/QUEUE_STATUS"
  echo "RUNNING $(ts)" > "$LOGS/$next/STATUS"
  bash /content/repo/scripts/headroom/colab/job.sh "$next" > "/content/logs/$next.log" 2>&1
  rc=$?
  cp "/content/logs/$next.log" "$LOGS/$next/job.log"
  if [ $rc -eq 0 ]; then echo "DONE $(ts)" > "$LOGS/$next/STATUS"
  else echo "FAILED:$rc $(ts)" > "$LOGS/$next/STATUS"; fi
done
