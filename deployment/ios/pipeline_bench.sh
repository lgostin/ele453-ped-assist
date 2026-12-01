#!/bin/sh
# On-device benchmark of the complete pipeline (Models 1, 2, 3A, 3B and LiDAR at the agreed rates) with the app's
# own -pipeline-log (Diagnostics/PipelineLog.swift). Phases, each a fresh launch that stops itself after its time:
#   alone_<x>   each network alone at its crossing-mode rate, then LiDAR alone at 30 Hz (individual latency)
#   normal      everything at the normal rates (Model 1 3 Hz, Model 2 1 Hz, 3A 15 Hz, 3B 5 Hz, LiDAR 30 Hz)
#   crossing    everything with the crossing-mode rates held (Model 1 5 Hz, Model 2 7.5 Hz)
#   sustained   crossing mode for a longer run (thermal behaviour)
# After each phase the newest Documents/Benchmarks/pipeline-* folder is copied to <output>/<phase>/; summarise with
#   python deployment/ios/pipeline_report.py <output>/* --out <output>/summary.json
# Hold the phone at chest height with the ground ahead in view (LiDAR needs a ground reference), unplugged.
#   sh deployment/ios/pipeline_bench.sh <device id> <output folder> [seconds per phase, default 60] [sustained s, default 600] [phases]
# phases: any of "alone normal crossing sustained" (default all), e.g. "sustained" alone for an unplugged thermal run.
DEV=$1
OUT=$2
SECS=${3:-60}
LONG=${4:-600}
PHASES=${5:-alone normal crossing sustained}
APP=edu.syr.ele453.pedassist.dev7d8521
M1=model1_lraspp_512
M2=model2_yolov8s_480x640
M3A=model3a_e7_736x960
M3B=model3b_e3_480x640
mkdir -p "$OUT"

launch() {
    # "--" ends devicectl's options; one retry, as devicectl sometimes loses the new process right after launching it
    xcrun devicectl device process launch --device "$DEV" --terminate-existing -- $APP -demo -pipeline-log "$@" > /dev/null \
        || { sleep 3; xcrun devicectl device process launch --device "$DEV" --terminate-existing -- $APP -demo -pipeline-log "$@" > /dev/null; }
}

newest() {
    xcrun devicectl device info files --device "$DEV" --domain-type appDataContainer --domain-identifier $APP \
        --subdirectory Documents/Benchmarks 2> /dev/null | grep -o 'pipeline-[0-9-]*' | sort -u | tail -1
}

phase() {
    name=$1
    secs=$2
    shift 2
    launch -pipeline-seconds "$secs" "$@" || { echo "launch failed ($name)"; exit 1; }
    sleep $((secs + 15))
    folder=$(newest)
    xcrun devicectl device copy from --device "$DEV" --domain-type appDataContainer --domain-identifier $APP \
        --source "Documents/Benchmarks/$folder" --destination "$OUT/$name" > /dev/null 2>&1 || { echo "copy failed ($name)"; exit 1; }
    echo "$name done ($folder)"
}

want() { case " $PHASES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
if want alone; then
    for m in $M1 $M2 $M3A $M3B; do
        phase "alone_$m" "$SECS" -force-crossing -demo-only $m -lidar-every 0
    done
    phase alone_lidar "$SECS" -demo-only none -lidar-every 1
fi
want normal && phase normal $((SECS * 3)) -lidar-every 1
want crossing && phase crossing $((SECS * 3)) -force-crossing -lidar-every 1
want sustained && phase sustained "$LONG" -force-crossing -lidar-every 1
# Leave the app idle (no models) so the phone cools down
xcrun devicectl device process launch --device "$DEV" --terminate-existing $APP > /dev/null
