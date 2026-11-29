#!/bin/bash
# P13's AC-V3-1 campaign on an A30 (SPEC v3 P13; V2's P11 and S7 campaigns ran on the legacy
# profiles and were last runnable at 3f7b780, SPEC v3 D-108). From the repo root on `local`:
#   1. creates an on-demand A30 container (or uses --id);
#   2. uploads the working tree (tracked and untracked non-ignored files, without .git), the
#      binary cache, the commit it was taken from (BLZ_GIT_SHA, BLZ_GIT_DIRTY) and this run's tag
#      (BLZ_RUN_TAG, the UTC start time);
#   3. runs bench/a30_remote.sh there with `jl run` and waits for it, checking every minute;
#   4. downloads this run's own results/a30_hashes_<tag>.json and a30_env_<tag>.txt, the run log
#      (results/a30_run_<tag>.log) and results/{ac_v3_1_a30.json,ac_v3_1_a30_logs.tgz}; P13's
#      results/p13_a30.json is never overwritten;
#   5. stops the instance: pause (default) or destroy (--destroy). On a failure it pauses too,
#      unless --keep, so a broken run does not keep billing the GPU.
# It runs for hours: set MAX_WAIT_MIN.
#
# Usage: bench/a30.sh [--id MACHINE_ID] [--keep] [--destroy]
# Needs: jl (logged in, an SSH key added) and data/hi_small.blzg. MAX_WAIT_MIN (default 120)
# bounds the wait for the remote run; past it the run counts as failed and the instance is paused.
set -euo pipefail
cd "$(dirname "$0")/.."
ID="" KEEP=0 DESTROY=0
while [ $# -gt 0 ]; do
  case $1 in
    --id) ID=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --destroy) DESTROY=1; shift ;;
    *) echo "usage: $0 [--id MACHINE_ID] [--keep] [--destroy]" >&2; exit 2 ;;
  esac
done
TAG=$(date -u +%Y%m%dT%H%M%SZ)
OUTPUTS="a30_hashes_$TAG.json ac_v3_1_a30.json ac_v3_1_a30_logs.tgz a30_env_$TAG.txt"
[ -f data/hi_small.blzg ] || {
  echo "missing data/hi_small.blzg (blz prepare --dataset configs/datasets/hi_small.yaml --out data/hi_small.blzg)" >&2
  exit 1
}
W=/home/blz
TMP=$(mktemp -d)
LOG=results/a30_run_$TAG.log
MAX_WAIT_MIN=${MAX_WAIT_MIN:-120}
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print(d$1)"; }

# Whether `jl run` $1 has ended (AGENTS.md): `jl run status --json` has exit_code null while it
# runs, and any state other than "running" (succeeded, failed, instance-paused, instance-missing,
# unknown) also ends the wait. Sets code: the exit code, or that state. A failed status call
# counts as not ended.
run_ended() {
  local st state
  st=$(jl run status "$1" --json 2>/dev/null) || return 1
  code=$(json '.get("exit_code")' <<< "$st")
  [ "$code" != None ] && return 0
  state=$(json '.get("state")' <<< "$st")
  [ "$state" = running ] && return 1
  echo "run $1: state $state" >&2
  code=$state
}

stop_instance() {
  [ -n "$ID" ] || return 0
  if [ "$KEEP" = 1 ]; then
    echo "instance $ID left running (--keep): jl pause $ID --yes" >&2
  elif [ "$DESTROY" = 1 ] && [ "${1:-}" = ok ]; then
    jl destroy "$ID" --yes --json
  else
    jl pause "$ID" --yes --json
  fi
}
trap 'rc=$?; if [ $rc -ne 0 ]; then echo "a30.sh failed ($rc)" >&2; stop_instance; fi; rm -rf "$TMP"' EXIT

if [ -z "$ID" ]; then
  ID=$(jl create --gpu A30 --storage 50 --name blz-p13 --yes --json | json '["machine_id"]')
  echo "created A30 instance $ID"
fi
jl exec "$ID" -- mkdir -p "$W"

# The working tree and the commit it came from (not .claude/: agent worktrees, whole repo copies).
git ls-files -co --exclude-standard -z | grep -zv '^\.claude/' | tar --null -czf "$TMP/repo.tgz" -T -
dirty=0
[ -n "$(git status --porcelain)" ] && dirty=1
printf 'BLZ_GIT_SHA=%s\nBLZ_GIT_DIRTY=%s\nBLZ_RUN_TAG=%s\n' "$(git rev-parse HEAD)" "$dirty" "$TAG" > "$TMP/source.env"
jl upload "$ID" "$TMP/repo.tgz" "$W/repo.tgz"
jl upload "$ID" "$TMP/source.env" "$W/source.env"
jl upload "$ID" data/hi_small.blzg "$W/hi_small.blzg"

RUN=$(jl run bench/a30_remote.sh --on "$ID" --no-follow --yes --json | json '["run_id"]')
echo "run $RUN started on $ID"
sleep 20
jl run logs "$RUN" --tail 20 || true
deadline=$(( $(date +%s) + MAX_WAIT_MIN * 60 ))
until run_ended "$RUN"; do
  if [ "$(date +%s)" -gt "$deadline" ]; then
    echo "run $RUN: not ended after $MAX_WAIT_MIN min" >&2
    code=timeout
    break
  fi
  sleep 60
  jl run logs "$RUN" --tail 3 2>/dev/null | tail -3 || true
done
jl run logs "$RUN" --tail 400 > "$LOG" 2>&1 || true
echo "run $RUN exited with $code (log: $LOG)"

mkdir -p "$TMP/out"
for f in $OUTPUTS; do
  if jl download "$ID" "$W/repo/results/$f" "$TMP/out/$f" 2>/dev/null; then
    cp "$TMP/out/$f" results/
  else
    echo "not produced: $f"
  fi
done
[ "$code" = 0 ] || exit 1
stop_instance ok
trap 'rm -rf "$TMP"' EXIT
echo done
