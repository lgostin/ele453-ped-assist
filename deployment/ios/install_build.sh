#!/bin/sh
# Install a saved signed build (artifacts/builds/<name>/PedAssist.app) on the iPhone after a strict signature check.
# The builds sit in a folder synced by iCloud Drive (a File Provider), which adds Finder metadata to the bundle
# (com.apple.FinderInfo, com.apple.fileprovider.fpfs#P). `codesign --verify --strict` rejects that as "resource fork,
# Finder information, or similar detritus" although the signature is intact. The build is therefore copied without
# extended attributes into a temporary folder outside the synced tree, checked strictly there, and that same copy
# is installed. The saved build is never modified.
#   sh deployment/ios/install_build.sh <build folder>              # verify only
#   sh deployment/ios/install_build.sh <build folder> <device id>  # verify, then install (app data is kept)
BUILD=$1
DEV=$2
APP_ID=edu.syr.ele453.pedassist.dev7d8521
[ -d "$BUILD/PedAssist.app" ] || { echo "no PedAssist.app in $BUILD"; exit 1; }
TMP=$(mktemp -d "${TMPDIR:-/tmp}/pedassist-install.XXXXXX") || exit 1
trap 'rm -rf "$TMP"' EXIT
ditto --norsrc --noextattr --noacl "$BUILD/PedAssist.app" "$TMP/PedAssist.app" || exit 1
codesign --verify --deep --strict "$TMP/PedAssist.app" || { echo "strict signature check failed"; exit 1; }
ID=$(/usr/libexec/PlistBuddy -c "Print CFBundleIdentifier" "$TMP/PedAssist.app/Info.plist")
[ "$ID" = "$APP_ID" ] || { echo "unexpected bundle id $ID"; exit 1; }
echo "strict signature ok: $BUILD (commit $(cat "$BUILD/COMMIT" 2>/dev/null || echo unrecorded)), $ID"
echo "models: $(ls "$TMP/PedAssist.app/Models" | sed 's/.mlmodelc//' | tr '\n' ' ')"
[ -n "$DEV" ] || exit 0
# Same bundle id: installing updates the app in place and keeps its Documents (recordings, diagnostics)
xcrun devicectl device install app --device "$DEV" "$TMP/PedAssist.app"
