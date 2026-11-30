#!/usr/bin/env bash
# #81 attempt 7: wait for two GPUs with no dtgssm / minigpt job and >= 12 GB free, then run
# run_smoke.sh once under a 30-minute cap. Writes $R/done with the exit code.
set -uo pipefail
R=$HOME/mg/framework-run7
mkdir -p "$R/logs"
pick() {  # print "a,b" of two eligible GPU indices, or nothing
  local busy uuid idx free ok=()
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | while IFS=', ' read -r uuid pid; do
    ps -o args= -p "$pid" 2>/dev/null | grep -qE 'dtgssm|minigpt' && echo "$uuid"; done | sort -u)
  while IFS=', ' read -r idx uuid free; do
    grep -qx "$uuid" <<<"$busy" && continue
    [ "$free" -ge 12000 ] && ok+=("$idx")
  done < <(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits)
  [ "${#ok[@]}" -ge 2 ] && echo "${ok[0]},${ok[1]}"
}
until gpus=$(pick) && [ -n "$gpus" ]; do sleep 60; done
echo "gpus=$gpus start=$(date -Is)" > "$R/launch.txt"
(while sleep 30; do date -Is; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader; done) \
  > "$R/logs/gpu_samples.txt" 2>&1 &
sampler=$!
MG_RUN=$R MG_GPUS=$gpus setsid bash "$HOME/mg/run_smoke.sh" > "$R/logs/run7.out" 2>&1 &
pid=$!
( sleep 1800; kill -0 "$pid" 2>/dev/null && echo timeout >> "$R/launch.txt" && pkill -TERM -s "$pid" \
  && sleep 15 && pkill -KILL -s "$pid" ) &
cap=$!
wait "$pid"; code=$?
kill "$cap" "$sampler" 2>/dev/null
sleep 20; pkill -TERM -s "$pid" 2>/dev/null  # session-scoped: leftover Ray workers of this run only
sleep 15; pkill -KILL -s "$pid" 2>/dev/null
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "$R/logs/gpu_after.txt"
echo "$code" > "$R/done"
