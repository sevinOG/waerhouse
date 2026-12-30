#!/usr/bin/env bash
# Cross-compile llama.cpp for the Waerhouse APK (arm64-v8a).
# CPU: KleidiAI plus armv8.7-a dotprod i8mm. GPU: Vulkan when the shader
# compiler and Vulkan headers are present; otherwise CPU only.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/android-sdk}}"
NDK="${ANDROID_NDK:-$SDK/ndk/27.2.12479018}"
LLAMA_TAG="${LLAMA_TAG:-v1.2.0}"
LLAMA_DIR="${LLAMA_DIR:-/tmp/llama.cpp}"
OUT="$ROOT/android/ctrl/src/main/jniLibs/arm64-v8a"
BUILD="${BUILD_DIR:-/tmp/llama-android-arm64}"

if [[ ! -f "$NDK/build/cmake/android.toolchain.cmake" ]]; then
  echo "Android NDK not found at $NDK" >&2
  exit 1
fi
if [[ ! -f "$LLAMA_DIR/CMakeLists.txt" ]]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

VULKAN=OFF
GLSLC=""
if command -v glslc >/dev/null 2>&1; then
  GLSLC="$(command -v glslc)"
elif [[ -x "$NDK/shader-tools/linux-x86_64/glslc" ]]; then
  GLSLC="$NDK/shader-tools/linux-x86_64/glslc"
fi
if [[ -n "$GLSLC" && -f /usr/include/vulkan/vulkan.h ]]; then
  VULKAN=ON
fi

echo "Vulkan backend: $VULKAN glslc=${GLSLC:-none}"
if [[ "${CLEAN_BUILD:-0}" == "1" ]]; then
  rm -rf "$BUILD"
fi
VULKAN_HPP="${VULKAN_HPP:-/tmp/Vulkan-Headers}"
if [[ "$VULKAN" == "ON" && ! -f "$VULKAN_HPP/include/vulkan/vulkan.hpp" ]]; then
  git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git "$VULKAN_HPP"
fi
CMAKE_ARGS=(
  -S "$ROOT/android/ctrl/src/main/cpp"
  -B "$BUILD"
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI=arm64-v8a
  -DANDROID_PLATFORM=android-28
  -DANDROID_STL=c++_shared
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_SRC="$LLAMA_DIR"
  -DCTRL_LLAMA_KLEIDIAI=ON
  -DCTRL_LLAMA_VULKAN="$VULKAN"
  -DGGML_NATIVE=OFF
  -DCMAKE_C_FLAGS="-march=armv8.7-a+dotprod+i8mm"
  -DCMAKE_CXX_FLAGS="-march=armv8.7-a+dotprod+i8mm"
)
if [[ "$VULKAN" == "ON" ]]; then
  CMAKE_ARGS+=(
    -DVulkan_GLSLC_EXECUTABLE="$GLSLC"
    -DVulkan_INCLUDE_DIR="$VULKAN_HPP/include"
    -DVulkan_LIBRARY="$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/28/libvulkan.so"
    -DCMAKE_CXX_FLAGS="-march=armv8.7-a+dotprod+i8mm -I$VULKAN_HPP/include"
  )
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD" --config Release --parallel "${JOBS:-2}"

mkdir -p "$OUT"
# Shared ggml/llama libraries plus the JNI bridge.
find "$BUILD" -name 'libllama.so' -o -name 'libggml*.so' -o -name 'libctrl_llama.so' | while read -r lib; do
  cp -v "$lib" "$OUT/"
done
cp -v "$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$OUT/"
STRIP="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
for lib in "$OUT"/*.so; do
  "$STRIP" --strip-unneeded "$lib"
done
echo "VULKAN=$VULKAN" > "$ROOT/android/ctrl/src/main/jniLibs/BUILD_INFO.txt"
{
  echo "llama.cpp $LLAMA_TAG"
  echo "abi arm64-v8a"
  echo "march armv8.7-a+dotprod+i8mm"
  echo "kleidiai on"
  echo "vulkan $VULKAN"
  ls -l "$OUT"
} >> "$ROOT/android/ctrl/src/main/jniLibs/BUILD_INFO.txt"
echo "Wrote native libraries to $OUT"
