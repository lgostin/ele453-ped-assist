#!/bin/sh
# After a walk with "-demo -pipeline-log" (ACCEPTANCE.md section 5): copies the newest Documents/Benchmarks/pipeline-*
# folder and the latest demo_status.json off the phone, then summarises it with pipeline_report.py (rates, latency,
# interpretation, per-minute thermal / memory profile, crossing-mode switches).
#   sh deployment/ios/collect_pipeline.sh <device id> <output folder>
DEV=$1
OUT=$2
APP=edu.syr.ele453.pedassist.dev7d8521
mkdir -p "$OUT"
NEWEST=$(xcrun devicectl device info files --device "$DEV" --domain-type appDataContainer --domain-identifier $APP \
    --subdirectory Documents/Benchmarks 2> /dev/null | grep -o 'pipeline-[0-9-]*' | sort -u | tail -1)
[ -n "$NEWEST" ] || { echo "no pipeline log on the phone"; exit 1; }
xcrun devicectl device copy from --device "$DEV" --domain-type appDataContainer --domain-identifier $APP \
    --source "Documents/Benchmarks/$NEWEST" --destination "$OUT/$NEWEST" > /dev/null || exit 1
xcrun devicectl device copy from --device "$DEV" --domain-type appDataContainer --domain-identifier $APP \
    --source Documents/Diagnostics/demo_status.json --destination "$OUT/demo_status_end.json" > /dev/null
.venv-coreml/bin/python deployment/ios/pipeline_report.py "$OUT/$NEWEST" --out "$OUT/summary.json" > /dev/null || exit 1
echo "copied $NEWEST; summary in $OUT/summary.json"
