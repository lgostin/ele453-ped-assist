#!/bin/sh
# On-device LiDAR rate comparison: the demo (3A 15 Hz, 3B 5 Hz) with the LiDAR geometry off, then every 6th, 3rd,
# 2nd and every frame (5, 10, 15, 30 Hz). Per rate: launch with -demo -lidar-every n, wait 10 s for warm-up, copy
# Documents/Diagnostics/demo_status.json, wait, copy it again (counters are differenced, timings are the app's last
# 600 LiDAR runs). Hold the phone at chest height with the floor ahead in view, or the geometry stops at the ground
# check and its cost is not measured.
#   sh deployment/ios/lidar_rate_bench.sh <device id> <output folder> [seconds per rate, default 60] [every n ...]
DEV=$1
OUT=$2
SECS=${3:-60}
shift 3 2> /dev/null
EVERY=${*:-0 6 3 2 1}
APP=edu.syr.ele453.pedassist.dev7d8521
mkdir -p "$OUT"
pull() {
    xcrun devicectl device copy from --device "$DEV" --domain-type appDataContainer --domain-identifier $APP \
        --source Documents/Diagnostics/demo_status.json --destination "$1" > /dev/null 2>&1
}
launch() {
    # "--" ends devicectl's options: it would read -lidar-every as its own short options
    xcrun devicectl device process launch --device "$DEV" --terminate-existing -- $APP -demo -lidar-every "$1" > /dev/null
}
for every in $EVERY; do
    # One retry: devicectl sometimes loses the new process right after launching it
    launch $every || { sleep 3; launch $every; } || { echo "launch failed (every $every)"; exit 1; }
    sleep 10
    pull "$OUT/every${every}_start.json"
    sleep "$SECS"
    pull "$OUT/every${every}_end.json"
    echo "every $every done"
done
