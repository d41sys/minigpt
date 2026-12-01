#!/usr/bin/env bash
# #81 attempt 10: wait for a trainer GPU (>= 16 GB free) and a rollout GPU (>= 12 GB free), both
# without dtgssm / minigpt jobs; re-check right before launch and 60 s after; run once under a
# 30-minute cap. Writes $R/done with the exit code (or "aborted").
set -uo pipefail
R=$HOME/mg/framework-run10
mkdir -p "$R/logs"
busy_uuids() {
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | while IFS=', ' read -r uuid pid; do
    ps -o args= -p "$pid" 2>/dev/null | grep -qE 'dtgssm|minigpt' && echo "$uuid"; done | sort -u
}
pick() {  # print "trainer,rollout" or nothing
  local busy idx uuid free trainer="" rollout=""
  busy=$(busy_uuids)
  while IFS=', ' read -r idx uuid free; do
    grep -qx "$uuid" <<<"$busy" && continue
    if [ -z "$trainer" ] && [ "$free" -ge 16000 ]; then trainer=$idx
    elif [ -z "$rollout" ] && [ "$free" -ge 12000 ]; then rollout=$idx; fi
  done < <(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits)
  [ -n "$trainer" ] && [ -n "$rollout" ] && echo "$trainer,$rollout"
}
shared() {  # true when a dtgssm/minigpt job sits on one of the chosen GPUs
  local busy u
  busy=$(busy_uuids)
  for u in $(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$1"); do
    grep -qx "$u" <<<"$busy" && return 0
  done
  return 1
}
while :; do
  gpus=$(pick)
  if [ -n "$gpus" ]; then sleep 5; [ "$(pick)" = "$gpus" ] && break; fi
  sleep 60
done
echo "gpus=$gpus start=$(date -Is)" > "$R/launch.txt"
(while sleep 30; do date -Is; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader; done) \
  > "$R/logs/gpu_samples.txt" 2>&1 &
sampler=$!
EXTRA=(
  actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
  reward.custom_reward_function.path="$HOME/mg/boxed_gsm8k.py"
  reward.custom_reward_function.name=compute_score
  custom_reward_function.path="$HOME/mg/boxed_gsm8k.py"
  custom_reward_function.name=compute_score
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=1300
  actor_rollout_ref.actor.strategy=fsdp
  actor_rollout_ref.actor.fsdp_config.strategy=fsdp
)
MG_RUN=$R MG_GPUS=$gpus setsid bash "$HOME/mg/run_smoke.sh" "${EXTRA[@]}" > "$R/logs/run10.out" 2>&1 &
pid=$!
stop() { pkill -TERM -s "$pid" 2>/dev/null; sleep 15; pkill -KILL -s "$pid" 2>/dev/null; }
( sleep 60; if shared "$gpus"; then echo "aborted: dtgssm/minigpt on $gpus at +60s" >> "$R/launch.txt"; stop; fi ) &
check=$!
( sleep 1800; kill -0 "$pid" 2>/dev/null && echo timeout >> "$R/launch.txt" && stop ) &
cap=$!
wait "$pid"; code=$?
kill "$cap" "$check" "$sampler" 2>/dev/null
sleep 20; stop
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "$R/logs/gpu_after.txt"
echo "$code" > "$R/done"
