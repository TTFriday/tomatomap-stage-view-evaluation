#!/usr/bin/env bash
# Re-generate the per-image prediction arrays behind the held-out-stage analysis.
#
# This is the provenance record for the dumps in work/tm_yolo/boot/. It needs the
# upstream TomatoMAP archive (extracted as described in README.md) and the training
# checkpoints, so most readers should NOT run it: every published number can be
# recomputed offline from the .npz dumps that this script produced (see
# scripts/holdout_domain_analysis.py).
#
# Writes ONLY to work/tm_yolo/boot/ (the side-effect boundary of tm_dump_pred.py).
# No training, and no archived eval_*.csv is modified. Validation only, fixed last.pt.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT" || exit 1
PY="${PY:-.venv/Scripts/python.exe}"
LOG="${LOG:-work/tm_yolo/logs/holdout_dumps.log}"
mkdir -p "$(dirname "$LOG")"
: > "$LOG"
for ARM in stage_holdout stage_holdout_rev; do
  for CAM in cam1_bottom45 cam2_horizontal90 cam3_tilttop135 cam4_vertical180; do
    echo "=== $ARM $CAM $(date +%H:%M:%S) ===" >> "$LOG"
    "$PY" -u scripts/tm_dump_pred.py --proto "$ARM" --epochs 60 --model yolo11s \
        --imgsz 800 --weights last.pt --list "${ARM}__${CAM}__test.txt" >> "$LOG" 2>&1
    echo "exit=$? $(date +%H:%M:%S)" >> "$LOG"
  done
done
echo "ALL_DONE $(date +%H:%M:%S)" >> "$LOG"
