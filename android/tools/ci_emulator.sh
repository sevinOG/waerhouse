#!/usr/bin/env bash
# Boots nothing itself. The workflow starts the emulator, then runs this
# script: stub server, instrumented screenshots, and pull the PNGs back.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p android/screenshots

if [[ -z "${ANDROID_HOME:-}" && -n "${ANDROID_SDK_ROOT:-}" ]]; then
  export ANDROID_HOME="$ANDROID_SDK_ROOT"
fi
if [[ -z "${ANDROID_SDK_ROOT:-}" && -n "${ANDROID_HOME:-}" ]]; then
  export ANDROID_SDK_ROOT="$ANDROID_HOME"
fi
echo "ANDROID_HOME=${ANDROID_HOME:-unset}"
bash android/tools/install_sdk.sh
if [[ -z "${ANDROID_HOME:-}" || ! -d "${ANDROID_HOME:-}" ]]; then
  echo "Android SDK was not provisioned for the emulator job." >&2
  exit 1
fi
mkdir -p "$ANDROID_HOME/licenses"
license_file="$ANDROID_HOME/licenses/android-sdk-license"
if ! grep -q "24333f8a63b6825ea9c5514f83c2829b004d1fee" "$license_file" 2>/dev/null; then
  printf '%s\n' "24333f8a63b6825ea9c5514f83c2829b004d1fee" >> "$license_file"
fi

python3 android/tools/stub_server.py > android/screenshots/stub.log 2>&1 &
STUB_PID=$!
cleanup() {
  kill "$STUB_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

for _ in $(seq 1 50); do
  if curl -sf http://127.0.0.1:8765/api/v1/health >/dev/null; then
    break
  fi
  sleep 0.2
done
curl -sf http://127.0.0.1:8765/api/v1/health >/dev/null

adb wait-for-device
adb shell input keyevent KEYCODE_WAKEUP || true
adb shell wm dismiss-keyguard || true
adb shell settings put secure autofill_service null || true
# Pixel Launcher ANR dialogs ("isn't responding") steal window focus from the shell.
adb shell settings put global hide_error_dialogs 1 || true
adb reverse tcp:8765 tcp:8765

set +e
(
  cd android
  chmod +x ./gradlew
  # Keep the app installed afterwards; otherwise Gradle uninstalls it and
  # deletes files/screenshots before they can be pulled below.
  ./gradlew connectedDebugAndroidTest --stacktrace -Pandroid.injected.androidTest.leaveApksInstalledAfterRun=true
)
CODE=$?
set -e

adb pull /sdcard/Android/data/dev.sevin.waerhouse/files/screenshots android/screenshots || true
adb pull /storage/emulated/0/Android/data/dev.sevin.waerhouse/files/screenshots android/screenshots || true
mkdir -p android/screenshots/device
adb exec-out run-as dev.sevin.waerhouse tar c files/screenshots > android/screenshots/device/shots.tar 2>/dev/null || true
if [[ -s android/screenshots/device/shots.tar ]]; then
  tar -xf android/screenshots/device/shots.tar -C android/screenshots/device || true
fi
adb logcat -d -t 4000 > android/screenshots/logcat.txt || true
find android/screenshots -type f -print

if [[ "$CODE" -ne 0 ]]; then
  exit "$CODE"
fi

missing=0
for name in 01-first-run.png 02-error.png 03-loaded.png 04-phone-control.png 05-local-model.png; do
  if ! find android/screenshots -name "$name" | grep -q .; then
    echo "missing screenshot $name" >&2
    missing=1
  fi
done
exit "$missing"
