#!/bin/bash
# Assemble the private remote replay commits and the current Monado ASW changes.
set -euo pipefail
out=$1
monado=${2:-$HOME/Code/monado-2}
mkdir -p "$out"
out=$(cd "$out" && pwd)
mkdir "$out/replay-src"
git -C "$monado" archive 1e110627dd5bde55feb40602a1aab257f514736d | tar -x -C "$out/replay-src"
git -C "$monado" diff eeacc34e77177e590a9382cae9907dd8177b5db4 -- src > "$out/asw2.patch"
cd "$out/replay-src"
git apply "$out/asw2.patch"
cmake -S . -B "$out/replay-build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH="$HOME/Code/threshold-foveation/install-api2" \
  -DXRT_BUILD_DRIVER_REMOTE=ON -DXRT_BUILD_DRIVER_PSVR2=ON \
  -DXRT_FEATURE_OPENXR_FB_FOVEATION=ON -DXRT_FEATURE_OPENXR_FB_FOVEATION_CONFIGURATION=ON \
  -DXRT_FEATURE_OPENXR_FB_SWAPCHAIN_UPDATE_STATE=ON -DXRT_FEATURE_OPENXR_META_FOVEATION_EYE_TRACKED=ON \
  -DXRT_FEATURE_OPENXR_MNDX_FOVEATION_METAL=ON -DGIT_DESC=1e110627d-asw
ninja -C "$out/replay-build" -j6 monado-service
