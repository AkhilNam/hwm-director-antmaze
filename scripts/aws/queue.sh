#!/bin/bash
# Run a job queue on the instance, N jobs at a time; each line of the queue file is "name|shell command".
# Finished jobs leave runs/_queue/<name>.done (and .exit), so re-running the queue skips them (safe to restart).
# After every job, runs/ is synced to S3 (without intermediate step_* checkpoints). With "shutdown" as the third
# argument, the instance powers off (stops) when the queue is empty.
#   setsid nohup bash queue.sh queues/a.txt 3 shutdown > runs/_queue/queue.out 2>&1 &
set -u
cd ~/unified && source d4rl.env
# Refuse a missing or empty queue: it would otherwise fall straight through to the shutdown below.
if [ ! -s "$1" ] || ! grep -v '^#' "$1" | grep -q .; then echo "queue file $1 missing or empty; not running" >&2; exit 1; fi
export PATH=$HOME/.local/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/_queue
export B=$(cat .bucket)
grep -v '^#' "$1" | grep . | xargs -d '\n' -P "$2" -n 1 bash -c '
  line="$1"; name=${line%%|*}; cmd=${line#*|}
  [ -f runs/_queue/$name.done ] && exit 0
  echo "$(date -u +%FT%TZ) start $name"
  bash -c "$cmd" > runs/_queue/$name.log 2>&1; code=$?
  echo $code > runs/_queue/$name.exit; touch runs/_queue/$name.done
  echo "$(date -u +%FT%TZ) end $name exit=$code"
  aws s3 sync --only-show-errors runs s3://$B/runs --exclude "*/step_*"
' _
aws s3 sync --only-show-errors runs s3://$B/runs --exclude "*/step_*"
echo "$(date -u +%FT%TZ) QUEUE_DONE"
[ "${3:-}" = shutdown ] && sudo shutdown -h now
