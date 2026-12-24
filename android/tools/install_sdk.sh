#!/usr/bin/env bash
# Install the SDK packages the shell compiles against.
#
# GitHub-hosted runners already include an Android SDK. android-actions/setup-android
# asks sdkmanager for the removed "tools" package and fails, so the workflow
# uses the SDK that is already on the machine.
set -eu

SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$SDK" || ! -d "$SDK" ]]; then
  if [[ -d /usr/local/lib/android/sdk ]]; then
    SDK=/usr/local/lib/android/sdk
  else
    echo "Android SDK not found. ANDROID_HOME is unset." >&2
    exit 1
  fi
fi
export ANDROID_HOME="$SDK"
export ANDROID_SDK_ROOT="$SDK"

if [[ -x "$SDK/cmdline-tools/latest/bin/sdkmanager" ]]; then
  SM="$SDK/cmdline-tools/latest/bin/sdkmanager"
elif [[ -x "$SDK/cmdline-tools/16.0/bin/sdkmanager" ]]; then
  SM="$SDK/cmdline-tools/16.0/bin/sdkmanager"
elif command -v sdkmanager >/dev/null 2>&1; then
  SM="$(command -v sdkmanager)"
else
  echo "sdkmanager not found under $SDK" >&2
  exit 1
fi

# sdkmanager exits before `yes` does, so this pipeline can report SIGPIPE.
yes | "$SM" --sdk_root="$SDK" --licenses >/dev/null || true
"$SM" --sdk_root="$SDK" "platforms;android-35" "build-tools;35.0.0"

if [[ -n "${GITHUB_ENV:-}" ]]; then
  echo "ANDROID_HOME=$SDK" >> "$GITHUB_ENV"
  echo "ANDROID_SDK_ROOT=$SDK" >> "$GITHUB_ENV"
fi
echo "Using Android SDK at $SDK"
