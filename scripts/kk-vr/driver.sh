#!/bin/bash
# Build a single fork revision in a fresh directory, without switching branches.
set -euo pipefail
out=$1
rev=$(git rev-parse --verify "$2^{commit}")
mkdir -p "$out"
out=$(cd "$out" && pwd)
mkdir "$out/source"
git archive "$rev" | tar -x -C "$out/source"
echo "$rev" > "$out/revision"
export PATH="/opt/homebrew/opt/llvm/bin:$HOME/Code/alyx-native/build/python-mesa/bin:/opt/homebrew/opt/bison/bin:/opt/homebrew/opt/flex/bin:$PATH"
export PKG_CONFIG_PATH="/opt/homebrew/opt/spirv-llvm-translator/lib/pkgconfig:/opt/homebrew/opt/spirv-tools/lib/pkgconfig"
meson setup "$out/obj" "$out/source" --buildtype release --wrap-mode=nodownload \
  -Dplatforms=macos -Dvulkan-drivers=kosmickrisp -Dgallium-drivers= -Dopengl=false \
  -Dzstd=disabled --prefer-static -Dthreshold-foveation-root="$HOME/Code/threshold-foveation/install-api2"
ninja -C "$out/obj" -j6
echo "$out/obj/src/kosmickrisp/vulkan/kosmickrisp_mesa_devenv_icd.aarch64.json"
