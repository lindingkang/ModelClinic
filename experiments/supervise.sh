#!/bin/bash
# 进程级看门狗：终端中断(SIGHUP)/崩溃(OOM 等)后，从断点自动重启实验套件。
# 用法（务必 setsid 脱离终端）：
#   setsid bash experiments/supervise.sh >/dev/null 2>&1 &
# 环境变量：STEPS / TARGET_KS / MAX_RESTARTS / SCENARIO / SUBSET
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs/.suite

STEPS="${STEPS:-ablation}"
TARGET_KS="${TARGET_KS:-none}"
MAX_RESTARTS="${MAX_RESTARTS:-10}"
SCENARIO="${SCENARIO:-mild_stable_0}"
SUBSET="${SUBSET:-50000}"
TMAX="${TMAX:-8}"

log() { echo "[supervise] $(date '+%F %T') $*" >> logs/.suite/supervisor.log; }

log "start steps=$STEPS target_ks=$TARGET_KS tmax=$TMAX max_restarts=$MAX_RESTARTS"
for i in $(seq 1 "$MAX_RESTARTS"); do
  log "attempt $i"
  python3 -m experiments.run_suite \
      --steps "$STEPS" --scenario "$SCENARIO" --subset "$SUBSET" \
      --target-ks "$TARGET_KS" --tmax "$TMAX" --retries 3 \
      >> logs/.suite/suite.log 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    log "done"
    exit 0
  fi
  log "exit=$code, restart in 30s"
  sleep 30
done
log "exhausted restarts"
exit 1
