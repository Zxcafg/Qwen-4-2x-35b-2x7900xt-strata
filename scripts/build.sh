#!/usr/bin/env bash
# Build patched Strata (Carnelian @ efc077c) for 2x AMD RX 7900 XT / XTX (gfx1100).
# Supports AVX2-only and AVX-512 CPUs via -DSTRATA_PORTABLE=ON.
#
# Usage:
#   ROCM_PACKAGES=/path/to/rocm-venv/lib/python3.14/site-packages ./scripts/build.sh [workdir]
#
# Optional env vars:
#   HIP_ARCH=gfx1100   Target AMD architecture
#   JOBS=6             Parallel build jobs
#   CARNELIAN_COMMIT=efc077c
set -euo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORKDIR=${1:-"$REPO_ROOT/build-work"}
SRC="$WORKDIR/carnelian"
OUT="$WORKDIR/build"
CARNELIAN_URL="https://github.com/android-imdad/Carnelian.git"
CARNELIAN_COMMIT=${CARNELIAN_COMMIT:-efc077c}
HIP_ARCH=${HIP_ARCH:-gfx1100}
JOBS=${JOBS:-6}
SP=${ROCM_PACKAGES:?Set ROCM_PACKAGES to your ROCm SDK Python site-packages directory (containing _rocm_sdk_devel and _rocm_sdk_libraries)}

HP="$SP/_rocm_sdk_devel"
LIBS="$SP/_rocm_sdk_libraries"
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH="$HP" HIP_PATH="$HP"
export LD_LIBRARY_PATH="$HP/lib:$LIBS/lib:${LD_LIBRARY_PATH:-}"
export PATH="$HP/bin:$HP/lib/llvm/bin:$PATH"

mkdir -p "$WORKDIR"
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch rx7900xtx "$CARNELIAN_URL" "$SRC"
fi
git -C "$SRC" checkout -f "$CARNELIAN_COMMIT"
git -C "$SRC" apply --check "$REPO_ROOT/patches/df2-wide32-efc077c.patch"
git -C "$SRC" apply "$REPO_ROOT/patches/df2-wide32-efc077c.patch"

cmake -G Ninja -S "$SRC/engine" -B "$OUT" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=32 \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON \
  -DSTRATA_PORTABLE=ON \
  -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH" \
  -DCMAKE_HIP_COMPILER="$HP/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$HP" \
  "-DCMAKE_PREFIX_PATH=$HP;$LIBS" \
  "-DCMAKE_HIP_FLAGS=-isystem $HP/include --rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode"

nice -n 19 cmake --build "$OUT" --target strata -j "$JOBS"
echo "Built: $OUT/strata"
