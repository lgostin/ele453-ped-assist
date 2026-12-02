#!/bin/sh
# One staged speech-gate test of ACCEPTANCE.md section 3: launches the demo with exactly one gate (or none / all),
# waits while the tester switches Speech on in the panel and performs the scene, then copies demo_status.json and
# prints what the alert manager produced, the gates the app reports and its gated / withheld counters. What was
# actually heard is the tester's observation; this records the app's side only.
#   sh deployment/ios/gate_test.sh <device id> <gate | none | all> <seconds> <out folder>
DEV=$1
GATE=$2
SECS=${3:-90}
OUT=${4:-artifacts/acceptance/gate_tests}
APP=edu.syr.ele453.pedassist.dev7d8521
ALL=model1-crosswalk,model2-crossing,model2-pushbutton,model3a-people-vehicles,model3a-obstacles,model3b-surface-damage,lidar-level-change
mkdir -p "$OUT"
case "$GATE" in
    none) set -- -demo ;;
    all) set -- -demo -speech-gates "$ALL" ;;
    *) set -- -demo -speech-gates "$GATE" ;;
esac
xcrun devicectl device process launch --device "$DEV" --terminate-existing -- $APP "$@" > /dev/null || exit 1
echo "launched with gate: $GATE. Switch Speech ON in the panel, perform the scene; snapshot in $SECS s"
sleep "$SECS"
FILE="$OUT/$(date +%H%M%S)_$GATE.json"
xcrun devicectl device copy from --device "$DEV" --domain-type appDataContainer --domain-identifier $APP \
    --source Documents/Diagnostics/demo_status.json --destination "$FILE" > /dev/null || exit 1
python3 - "$FILE" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("gates on:", d.get("speech_gates"), "| speech on:", d.get("speech_on"))
print("alerts withheld by a gate:", d.get("speech_gated"), "| signal alerts withheld:", d.get("signal_speech_withheld"))
print("signal state:", d.get("signal_state"), "| crossing:", d.get("crossing"), d.get("crossing_reason"))
for a in d.get("alerts", []):
    print(f"  {a['t']:.1f}  {a['message']}  [{a['key']}]")
print("saved", sys.argv[1])
EOF
