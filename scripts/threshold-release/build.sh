#!/bin/bash
set -euo pipefail
: "${COMPONENT:?}" "${PLATFORM:?}" "${VERSION:?}" "${PREFIX:?}"
root=$PWD
work="$root/.threshold-build"
prepare_prefix() {
  local target=$1
  mkdir -p "$target/bin" "$target/lib" "$target/licenses"
  for license in LICENSE LICENSE.* COPYING COPYING.* NOTICE NOTICE.*; do
    if [[ -f "$license" ]]; then cp "$license" "$target/licenses/"; fi
  done
  if [[ -d licenses ]]; then cp -R licenses/. "$target/licenses/"; fi
  if [[ -f docs/license.rst ]]; then cp docs/license.rst "$target/licenses/"; fi
}
mkdir -p "$work"
prepare_prefix "$PREFIX"
if [[ -n "${EXTRA_PLATFORM:-}" ]]; then
  : "${PREFIX_EXTRA:?}"
  prepare_prefix "$PREFIX_EXTRA"
fi
if [[ "$PLATFORM" == macos-arm64 ]]; then expected_arch=arm64; else expected_arch=x86_64; fi
if [[ "$COMPONENT" == dxmt && "$PLATFORM" == macos-arm64 ]]; then expected_arch=x86_64; fi
if [[ "$COMPONENT" == kosmickrisp && "$PLATFORM" == macos-x86_64 ]]; then expected_arch=arm64; fi
[[ "$(uname -m)" == "$expected_arch" ]] || { echo "Wrong runner architecture" >&2; exit 1; }
export MACOSX_DEPLOYMENT_TARGET=14.0
if [[ "$(uname -s)" == Darwin ]]; then
  brew install cmake ninja pkgconf
elif [[ "$COMPONENT" == xrizer && "$PLATFORM" == windows-x86_64 ]]; then
  sudo apt-get update
  sudo apt-get install --no-install-recommends -y cmake ninja-build pkg-config mingw-w64 glslc clang libclang-dev
elif [[ "$COMPONENT" == kosmickrisp && "$PLATFORM" == windows-x86_64 ]]; then
  sudo apt-get update
  sudo apt-get install --no-install-recommends -y ninja-build bison flex mingw-w64 python3-venv
else
  echo "Unsupported build host" >&2; exit 2
fi
clone_input() {
  local url=$1 ref=$2 destination=$3 target_prefix=${4:-$PREFIX}
  if [[ ! -d "$destination/.git" ]]; then
    git init "$destination"
    git -C "$destination" remote add origin "$url"
    git -C "$destination" fetch --depth 1 origin "$ref"
    git -C "$destination" checkout --detach FETCH_HEAD
  fi
  printf '%s %s\n' "$url" "$(git -C "$destination" rev-parse HEAD)" >> "$target_prefix/build-inputs.txt"
}
link_stub() {
  python3 -I - "$1" "$2" <<'PY'
import pathlib, re, subprocess, sys, tempfile
source, output = sys.argv[1], pathlib.Path(sys.argv[2])
kinds = {}
for line in subprocess.check_output(['nm', '-gU', source], text=True).splitlines():
    fields = line.split()
    if len(fields) == 3:
        kinds[fields[2]] = fields[1]
if not kinds:
    sys.exit('no exports in ' + source)
lines = ['.text', '.p2align 2']
for name, kind in kinds.items():
    if not re.fullmatch(r'_[A-Za-z_][A-Za-z0-9_$.]*', name):
        sys.exit('unexpected export ' + name)
    if kind not in 'DSB':
        lines += [f'.globl "{name}"', f'"{name}":', '  ret']
lines += ['.data', '.p2align 3']
for name, kind in kinds.items():
    if kind in 'DSB':
        lines += [f'.globl "{name}"', f'"{name}":', '  .quad 0']
output.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as temporary:
    assembly = pathlib.Path(temporary) / 'stub.s'
    assembly.write_text('\n'.join(lines) + '\n')
    subprocess.run(['clang', '-arch', 'arm64', '-dynamiclib', '-o', str(output), str(assembly),
                    '-Wl,-install_name,@rpath/' + output.name], check=True)
PY
}

build_threshold_foveation() {
  local target_prefix=${1:-$PREFIX} arch=${2:-${FOVEATION_ARCHITECTURES:-}}
  local build_dir="$work/threshold-foveation-build${arch:+-$arch}"
  tf=$(mktemp -d "${RUNNER_TEMP:-/tmp}/threshold-foveation.XXXXXX")
  clone_input https://github.com/NikNakk/threshold-foveation.git 7265ebc54f754253f99fff6daf869dedebefdd8e "$work/threshold-foveation" "$target_prefix"
  local tf_cpu_flag=""
  if [[ -z "$arch" && "$PLATFORM" == macos-arm64 ]] || [[ "$arch" == arm64 ]]; then
    tf_cpu_flag=" -mcpu=apple-m1"
  fi
  cmake -S "$work/threshold-foveation" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$tf" -DBUILD_TESTING=OFF \
    -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG${tf_cpu_flag} -flto=thin" \
    -DCMAKE_OBJC_FLAGS_RELEASE="-O3 -DNDEBUG${tf_cpu_flag} -flto=thin" \
    -DCMAKE_SHARED_LINKER_FLAGS_RELEASE="-flto=thin" \
    ${arch:+-DCMAKE_OSX_ARCHITECTURES="$arch"}
  cmake --build "$build_dir" --parallel 3
  cmake --install "$build_dir"
  test -f "$tf/lib/libthreshold_foveation.1.dylib"
  mkdir -p "$target_prefix/licenses/threshold-foveation"
  cp "$work/threshold-foveation/LICENSE.MIT" "$work/threshold-foveation/COPYING.LIB" "$work/threshold-foveation/NOTICE" \
    "$target_prefix/licenses/threshold-foveation/"
}
fetch_source() {
  local url=$1 sha256=$2 destination=$3 target_prefix=${4:-$PREFIX}
  local archive="$work/${url##*/}"
  curl --fail --location --silent --show-error --retry 3 "$url" -o "$archive"
  printf '%s  %s\n' "$sha256" "$archive" | shasum -a 256 -c -
  rm -rf "$destination"
  mkdir -p "$destination"
  tar -xf "$archive" -C "$destination" --strip-components 1
  printf '%s sha256:%s\n' "$url" "$sha256" >> "$target_prefix/build-inputs.txt"
}
build_vulkan_loader() {
  local target_prefix=$1 arch=$2
  local build_dir="$work/vulkan-loader-build-$arch" install_dir="$work/vulkan-loader-prefix-$arch"
  local version
  version="$(brew list --versions vulkan-headers | awk '{print $2}')"
  clone_input https://github.com/KhronosGroup/Vulkan-Loader.git "vulkan-sdk-$version" "$work/vulkan-loader" "$target_prefix"
  cmake -S "$work/vulkan-loader" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES="$arch" -DVULKAN_HEADERS_INSTALL_DIR="$(brew --prefix vulkan-headers)" \
    -DBUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$install_dir" -DCMAKE_INSTALL_NAME_DIR="$install_dir/lib"
  cmake --build "$build_dir" --parallel 3
  cmake --install "$build_dir"
  mkdir -p "$target_prefix/licenses/vulkan-loader"
  cp "$install_dir/lib/libvulkan.1.dylib" "$target_prefix/lib/"
  cp "$work/vulkan-loader/LICENSE.txt" "$target_prefix/licenses/vulkan-loader/"
}
build_monado_libraries() {
  local install_dir=$1
  fetch_source https://github.com/libusb/libusb/releases/download/v1.0.30/libusb-1.0.30.tar.bz2 \
    fea36f34f9156400209595e300840767ab1a385ede1dc7ee893015aea9c6dbaf "$work/libusb"
  (cd "$work/libusb" && ./configure --prefix="$install_dir" --disable-static --disable-dependency-tracking \
    && make -j3 && make install)
  fetch_source https://github.com/libusb/hidapi/archive/refs/tags/hidapi-0.16.0.tar.gz \
    bc599d295792fe515778f19ce86a49760b0ea5fc114e5258245d470609632bbf "$work/hidapi"
  cmake -S "$work/hidapi" -B "$work/hidapi-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$install_dir" -DCMAKE_INSTALL_NAME_DIR="$install_dir/lib" \
    -DBUILD_SHARED_LIBS=ON -DHIDAPI_BUILD_HIDTEST=OFF
  fetch_source https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.2.2/libjpeg-turbo-3.2.2.tar.gz \
    6d47c2b56790451c118a7a5d6a905c7a0f0ca51ba7adeaf5321f576d95ed385a "$work/libjpeg-turbo"
  cmake -S "$work/libjpeg-turbo" -B "$work/libjpeg-turbo-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$install_dir" -DCMAKE_INSTALL_LIBDIR="$install_dir/lib" \
    -DCMAKE_INSTALL_NAME_DIR="$install_dir/lib" -DENABLE_STATIC=OFF -DWITH_JPEG8=ON -DWITH_TURBOJPEG=OFF
  for library in hidapi libjpeg-turbo; do
    cmake --build "$work/$library-build" --parallel 3
    cmake --install "$work/$library-build"
  done
  for library in libusb hidapi libjpeg-turbo; do
    mkdir -p "$PREFIX/licenses/$library"
    find "$work/$library" -maxdepth 1 -type f \( -iname 'LICENSE*' -o -iname 'COPYING*' -o -iname 'AUTHORS*' -o -name README.ijg \) \
      -exec cp {} "$PREFIX/licenses/$library/" \;
    test -n "$(ls "$PREFIX/licenses/$library")"
  done
}
stage_moltenvk() {
  fetch_source https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-macos.tar \
    f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e "$work/moltenvk"
  mkdir -p "$PREFIX/share/vulkan/icd.d" "$PREFIX/licenses/moltenvk"
  lipo "$work/moltenvk/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib" -thin arm64 -output "$PREFIX/lib/libMoltenVK.dylib"
  sed 's#"\./libMoltenVK.dylib"#"../../../lib/libMoltenVK.dylib"#' \
    "$work/moltenvk/MoltenVK/dynamic/dylib/macOS/MoltenVK_icd.json" > "$PREFIX/share/vulkan/icd.d/MoltenVK_icd.json"
  grep -q '"../../../lib/libMoltenVK.dylib"' "$PREFIX/share/vulkan/icd.d/MoltenVK_icd.json"
  cp "$work/moltenvk/LICENSE" "$PREFIX/licenses/moltenvk/"
}
case "$COMPONENT" in
threshold-runtime)
  brew install vulkan-headers
  bash release/build-native-hosts.sh
  ;;
monado)
  brew install eigen glslang vulkan-headers
  build_tag=$(git describe --tags --always --exclude 'threshold-*')
  build_threshold_foveation
  native_arch=${PLATFORM#macos-}
  build_vulkan_loader "$PREFIX" "$native_arch"
  vulkan_library="$work/vulkan-loader-prefix-$native_arch/lib/libvulkan.1.dylib"
  cmake_prefix_path="$tf"
  if [[ "$PLATFORM" == macos-arm64 ]]; then
    build_monado_libraries "$work/libraries"
    stage_moltenvk
    export PKG_CONFIG_PATH="$work/libraries/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
    clone_input https://github.com/opencv/opencv.git 4.11.0 "$work/opencv"
    cmake -S "$work/opencv" -B "$work/opencv-build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/opencv-prefix" \
      -DBUILD_SHARED_LIBS=OFF -DBUILD_LIST=core,imgproc,imgcodecs,highgui,video,calib3d,features2d,flann \
      -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
      -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF \
      -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_V4L=OFF -DWITH_AVFOUNDATION=OFF \
      -DWITH_JPEG=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DBUILD_JASPER=OFF \
      -DWITH_AVIF=OFF -DWITH_JPEGXL=OFF \
      -DWITH_OPENEXR=OFF -DWITH_IMGCODEC_HDR=OFF -DWITH_IMGCODEC_SUNRASTER=OFF \
      -DWITH_IMGCODEC_PXM=OFF -DWITH_IMGCODEC_PFM=OFF -DWITH_VTK=OFF -DWITH_EIGEN=OFF \
      -DWITH_PROTOBUF=OFF -DWITH_ADE=OFF -DWITH_QUIRC=OFF -DWITH_OPENCL=OFF \
      -DWITH_LAPACK=OFF -DWITH_ITT=OFF -DWITH_IPP=OFF -DWITH_TBB=OFF \
      -DCV_ENABLE_INTRINSICS=ON -DBUILD_ZLIB=ON \
      -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=apple-m1" \
      -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=apple-m1"
    cmake --build "$work/opencv-build" --parallel 3
    cmake --install "$work/opencv-build"
    mkdir -p "$PREFIX/licenses/opencv"
    cp "$work/opencv/LICENSE" "$PREFIX/licenses/opencv/"
    cmake_prefix_path="$tf;$work/libraries;$work/opencv-prefix"
  fi
  opts=(-DCMAKE_PREFIX_PATH="$cmake_prefix_path" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_RPATH='@loader_path/../lib'
    -DBUILD_TESTING=OFF -DGIT_DESC="$build_tag" -DXRT_FEATURE_SERVICE=ON
    -DVulkan_LIBRARY="$vulkan_library" -DVulkan_INCLUDE_DIR="$(brew --prefix vulkan-headers)/include"
    -DXRT_HAVE_OPENGLES=OFF -DXRT_HAVE_SDL2=OFF -DXRT_MODULE_MONADO_GUI=OFF
    -DXRT_HAVE_BIGCERES=OFF
    -DXRT_FEATURE_WINDOW_PEEK=OFF -DXRT_FEATURE_DEBUG_GUI=OFF -DXRT_FEATURE_CLIENT_DEBUG_GUI=OFF
    -DXRT_FEATURE_OPENXR_INTERACTION_KHR_GENERIC=ON
    -DXRT_FEATURE_OPENXR_FB_SWAPCHAIN_UPDATE_STATE=ON -DXRT_FEATURE_OPENXR_FB_FOVEATION=ON
    -DXRT_FEATURE_OPENXR_FB_FOVEATION_CONFIGURATION=ON -DXRT_FEATURE_OPENXR_META_FOVEATION_EYE_TRACKED=ON
    -DXRT_FEATURE_OPENXR_MNDX_FOVEATION_METAL=ON)
  if [[ "$PLATFORM" == macos-x86_64 ]]; then
    opts+=(-DXRT_BUILD_DRIVER_PSVR2=OFF -DXRT_BUILD_DRIVER_PSSENSE=OFF -DXRT_HAVE_LIBUSB=OFF -DXRT_HAVE_HIDAPI=OFF
      -DXRT_HAVE_JPEG=OFF -DXRT_BUILD_DRIVER_HANDTRACKING=OFF -DXRT_FEATURE_OPENVR=OFF -DXRT_HAVE_OPENCV=OFF
      -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_OBJC_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_OBJCXX_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_SHARED_LINKER_FLAGS_RELEASE="-flto=thin")
  else
    opts+=(-DXRT_BUILD_DRIVER_PSVR2=ON -DXRT_BUILD_DRIVER_PSSENSE=ON -DXRT_MODULE_CONSTELLATION_TRACKING=ON
      -DXRT_HAVE_OPENCV=ON -DOpenCV_DIR="$work/opencv-prefix/lib/cmake/opencv4"
      -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=apple-m1 -flto=thin"
      -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=apple-m1 -flto=thin"
      -DCMAKE_OBJC_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=apple-m1 -flto=thin"
      -DCMAKE_OBJCXX_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=apple-m1 -flto=thin"
      -DCMAKE_EXE_LINKER_FLAGS_RELEASE="-flto=thin"
      -DCMAKE_SHARED_LINKER_FLAGS_RELEASE="-flto=thin")
  fi
  cmake -S . -B "$work/build" -G Ninja "${opts[@]}" | tee "$work/configure.log"
  grep -q 'Angular foveation profiles: threshold-foveation' "$work/configure.log"
  if [[ "$PLATFORM" == macos-arm64 ]]; then
    grep -q 'DRIVER_PSSENSE:.*ON' "$work/configure.log"
    grep -q 'MODULE_CONSTELLATION_TRACKING:.*ON' "$work/configure.log"
    grep -q 'OPENCV:.*ON' "$work/configure.log"
  fi
  if [[ "$PLATFORM" == macos-x86_64 ]]; then
    cmake --build "$work/build" --target openxr_monado --parallel 3
    cp "$work/build/src/xrt/targets/openxr/libopenxr_monado.dylib" "$PREFIX/lib/"
    mkdir -p "$PREFIX/share/openxr/1"
    printf '%s\n' '{"file_format_version":"1.0.0","runtime":{"name":"Monado","library_path":"../../../lib/libopenxr_monado.dylib"}}' > "$PREFIX/share/openxr/1/openxr_monado.json"
  else
    cmake --build "$work/build" --parallel 3
    cmake --install "$work/build"
    test -x "$PREFIX/bin/monado-service"
    test -x "$PREFIX/bin/monado-service-xpc-control"
    test -x "$PREFIX/bin/monado-sense-calibrate"
  fi
  test -f "$PREFIX/lib/libopenxr_monado.dylib"
  cp "$tf/lib/libthreshold_foveation.1.dylib" "$PREFIX/lib/"
  clone_input https://github.com/KhronosGroup/OpenXR-SDK.git f2448a8797c85814aa892efc1ab8707900fbcc78 "$work/OpenXR-SDK"
  cmake -S "$work/OpenXR-SDK" -B "$work/openxr-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_LOADER=ON -DDYNAMIC_LOADER=ON -DBUILD_API_LAYERS=OFF -DBUILD_TESTS=OFF \
    -DBUILD_WITH_SYSTEM_JSONCPP=OFF -DVulkan_INCLUDE_DIR="$(brew --prefix vulkan-headers)/include"
  cmake --build "$work/openxr-build" --target openxr_loader --parallel 3
  cp "$work/openxr-build/src/loader/libopenxr_loader.dylib" "$PREFIX/lib/"

  if [[ "${EXTRA_PLATFORM:-}" == macos-x86_64 ]]; then
    build_threshold_foveation "$PREFIX_EXTRA" x86_64
    build_vulkan_loader "$PREFIX_EXTRA" x86_64

    opts_x64=(-DCMAKE_PREFIX_PATH="$tf" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64
      -DCMAKE_INSTALL_PREFIX="$PREFIX_EXTRA" -DCMAKE_INSTALL_RPATH='@loader_path/../lib'
      -DBUILD_TESTING=OFF -DGIT_DESC="$build_tag" -DXRT_FEATURE_SERVICE=ON
      -DXRT_HAVE_OPENGLES=OFF -DXRT_HAVE_SDL2=OFF -DXRT_MODULE_MONADO_GUI=OFF
      -DXRT_FEATURE_WINDOW_PEEK=OFF -DXRT_FEATURE_DEBUG_GUI=OFF -DXRT_FEATURE_CLIENT_DEBUG_GUI=OFF
      -DXRT_FEATURE_OPENXR_INTERACTION_KHR_GENERIC=ON
      -DXRT_FEATURE_OPENXR_FB_SWAPCHAIN_UPDATE_STATE=ON -DXRT_FEATURE_OPENXR_FB_FOVEATION=ON
      -DXRT_FEATURE_OPENXR_FB_FOVEATION_CONFIGURATION=ON -DXRT_FEATURE_OPENXR_META_FOVEATION_EYE_TRACKED=ON
      -DXRT_FEATURE_OPENXR_MNDX_FOVEATION_METAL=ON
      -DXRT_BUILD_DRIVER_PSVR2=OFF -DXRT_BUILD_DRIVER_PSSENSE=OFF -DXRT_HAVE_LIBUSB=OFF -DXRT_HAVE_HIDAPI=OFF
      -DXRT_HAVE_JPEG=OFF -DXRT_BUILD_DRIVER_HANDTRACKING=OFF -DXRT_FEATURE_OPENVR=OFF -DXRT_HAVE_OPENCV=OFF
      -DVulkan_LIBRARY="$work/vulkan-loader-prefix-x86_64/lib/libvulkan.1.dylib"
      -DVulkan_INCLUDE_DIR="$(brew --prefix vulkan-headers)/include"
      -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_OBJC_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_OBJCXX_FLAGS_RELEASE="-O3 -DNDEBUG -flto=thin"
      -DCMAKE_SHARED_LINKER_FLAGS_RELEASE="-flto=thin")
    cmake -S . -B "$work/build-x86_64" -G Ninja "${opts_x64[@]}" | tee "$work/configure-x86_64.log"
    grep -q 'Angular foveation profiles: threshold-foveation' "$work/configure-x86_64.log"
    cmake --build "$work/build-x86_64" --target openxr_monado --parallel 3
    cp "$work/build-x86_64/src/xrt/targets/openxr/libopenxr_monado.dylib" "$PREFIX_EXTRA/lib/"
    mkdir -p "$PREFIX_EXTRA/share/openxr/1"
    printf '%s\n' '{"file_format_version":"1.0.0","runtime":{"name":"Monado","library_path":"../../../lib/libopenxr_monado.dylib"}}' > "$PREFIX_EXTRA/share/openxr/1/openxr_monado.json"
    test -f "$PREFIX_EXTRA/lib/libopenxr_monado.dylib"
    cp "$tf/lib/libthreshold_foveation.1.dylib" "$PREFIX_EXTRA/lib/"

    clone_input https://github.com/KhronosGroup/OpenXR-SDK.git f2448a8797c85814aa892efc1ab8707900fbcc78 "$work/OpenXR-SDK" "$PREFIX_EXTRA"
    cmake -S "$work/OpenXR-SDK" -B "$work/openxr-build-x86_64" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64 -DBUILD_LOADER=ON -DDYNAMIC_LOADER=ON -DBUILD_API_LAYERS=OFF -DBUILD_TESTS=OFF \
      -DBUILD_WITH_SYSTEM_JSONCPP=OFF -DVulkan_INCLUDE_DIR="$(brew --prefix vulkan-headers)/include"
    cmake --build "$work/openxr-build-x86_64" --target openxr_loader --parallel 3
    cp "$work/openxr-build-x86_64/src/loader/libopenxr_loader.dylib" "$PREFIX_EXTRA/lib/"
  fi

  printf '%s' "$build_tag" > "$work/build-tag"
  ;;
xrizer)
  rustup update stable --no-self-update
  rustup override set stable
  if [[ "$(uname -s)" == Darwin ]]; then
    brew install shaderc vulkan-headers vulkan-loader molten-vk
  fi
  export XRIZER_VERSION="$VERSION"
  if [[ "$PLATFORM" == windows-x86_64 ]]; then
    if [[ "$(uname -s)" == Darwin ]]; then brew install mingw-w64; fi
    rustup target add x86_64-pc-windows-gnu
    cargo xbuild --locked --release --target x86_64-pc-windows-gnu --no-default-features
    cp target/x86_64-pc-windows-gnu/release/openvr_api.dll "$PREFIX/"
    cp target/x86_64-pc-windows-gnu/release/bin/vrclient_x64.dll "$PREFIX/bin/"
  else
    cargo xbuild --locked --release
    cp target/release/libxrizer.dylib "$PREFIX/"
    mkdir -p "$PREFIX/bin/osx32"
    ln -s ../../libxrizer.dylib "$PREFIX/bin/osx32/vrclient.dylib"
  fi
  test -f xrizer.vrdrivermanifest && cp xrizer.vrdrivermanifest "$PREFIX/" || true
  ;;
kosmickrisp)
  if [[ "$PLATFORM" == windows-x86_64 ]]; then
    if [[ "$(uname -s)" == Darwin ]]; then
      brew install meson bison flex mingw-w64
      python3 -m venv "$work/venv"
      "$work/venv/bin/pip" install mako pyyaml packaging
      export PATH="$work/venv/bin:$(brew --prefix bison)/bin:$(brew --prefix flex)/bin:$PATH"
      mingw_c=x86_64-w64-mingw32-gcc
      mingw_cpp=x86_64-w64-mingw32-g++
    else
      python3 -m venv "$work/venv"
      "$work/venv/bin/pip" install meson mako pyyaml packaging
      export PATH="$work/venv/bin:$PATH"
      mingw_c=x86_64-w64-mingw32-gcc-posix
      mingw_cpp=x86_64-w64-mingw32-g++-posix
    fi
    printf '%s\n' '[binaries]' "c = '$mingw_c'" "cpp = '$mingw_cpp'" \
      "ar = 'x86_64-w64-mingw32-ar'" "strip = 'x86_64-w64-mingw32-strip'" "windres = 'x86_64-w64-mingw32-windres'" \
      "pkg-config = 'false'" '[host_machine]' "system = 'windows'" "cpu_family = 'x86_64'" "cpu = 'x86_64'" \
      "endian = 'little'" > "$work/mingw-x86_64.ini"
    meson setup "$work/wgl-build" "$root" --cross-file "$work/mingw-x86_64.ini" \
      -Dbuildtype=release -Dwrap_mode=nodownload -Dplatforms=windows -Dgallium-drivers=zink \
      -Dvulkan-drivers= -Dopengl=true -Degl=disabled -Dgles1=disabled -Dgles2=disabled \
      -Dllvm=disabled -Dzstd=disabled -Dzlib=disabled -Dshader-cache=disabled -Dexpat=disabled \
      -Dxmlconfig=disabled -Dspirv-tools=disabled -Dmicrosoft-clc=disabled -Dvalgrind=disabled \
      -Dlibunwind=disabled -Dbuild-tests=false
    meson compile -C "$work/wgl-build"
    mkdir -p "$PREFIX/opengl"
    for name in opengl32.dll libgallium_wgl.dll; do
      built=$(find "$work/wgl-build/src" -name "$name" -print -quit)
      [[ -n "$built" ]] || { echo "Missing $name" >&2; exit 1; }
      cp "$built" "$PREFIX/opengl/"
    done
    mkdir -p "$PREFIX/licenses/mingw-w64"
    if [[ "$(uname -s)" == Darwin ]]; then
      winpthread=$(find "$(brew --prefix mingw-w64)/" -path '*x86_64-w64-mingw32/bin/libwinpthread-1.dll' -print -quit)
      cp "$(brew --prefix mingw-w64)/COPYING" "$(brew --prefix mingw-w64)/AUTHORS" "$PREFIX/licenses/mingw-w64/"
      printf 'mingw-w64 %s\n' "$(brew list --versions mingw-w64)" >> "$PREFIX/build-inputs.txt"
    else
      winpthread=$(find /usr/x86_64-w64-mingw32 /usr/lib/gcc/x86_64-w64-mingw32 -name 'libwinpthread-1.dll' -print -quit)
      cp /usr/share/doc/mingw-w64-common/copyright "$PREFIX/licenses/mingw-w64/COPYING"
      printf 'mingw-w64 %s\n' "$(dpkg-query -W -f='${Version}' mingw-w64)" >> "$PREFIX/build-inputs.txt"
    fi
    [[ -n "$winpthread" ]] || { echo "Missing libwinpthread-1.dll" >&2; exit 1; }
    cp "$winpthread" "$PREFIX/opengl/"
    grep -q -a wglExportMetalTextureMWXR "$PREFIX/opengl/libgallium_wgl.dll" \
      || { echo "libgallium_wgl.dll lacks wglExportMetalTextureMWXR" >&2; exit 1; }
  else
  brew install meson bison flex glslang vulkan-headers llvm spirv-llvm-translator spirv-tools
  python3 -m venv "$work/venv"
  "$work/venv/bin/pip" install mako pyyaml packaging
  export PKG_CONFIG_PATH="$(brew --prefix spirv-llvm-translator)/lib/pkgconfig:$(brew --prefix spirv-tools)/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
  export PATH="$(brew --prefix llvm)/bin:$work/venv/bin:$(brew --prefix bison)/bin:$(brew --prefix flex)/bin:$PATH"
  kk_options=(--buildtype release -Dplatforms=macos -Dvulkan-drivers=kosmickrisp -Dgallium-drivers=
    -Dopengl=false -Dzstd=disabled)
  build_mesa_host_tools() {
    meson setup "$work/host-tools" "${kk_options[@]}" -Dmesa-clc=enabled -Dprecomp-compiler=enabled
    meson compile -C "$work/host-tools" mesa_clc vtn_bindgen2 kk_clc
    export PATH="$work/host-tools/src/compiler/clc:$work/host-tools/src/compiler/spirv:$work/host-tools/src/kosmickrisp/clc:$PATH"
  }
  kk_driver_options=("${kk_options[@]}" --prefer-static -Dllvm=disabled -Dspirv-tools=disabled
    -Dmesa-clc=system -Dprecomp-compiler=system)
  build_kosmickrisp_x86_64() {
    local target_prefix=$1
    local build_dir="$work/build-x86_64"
    build_threshold_foveation "$target_prefix" x86_64
    cat > "$work/cross-x86_64.ini" <<'CROSS'
[binaries]
c = ['/usr/bin/clang', '-arch', 'x86_64']
cpp = ['/usr/bin/clang++', '-arch', 'x86_64']
objc = ['/usr/bin/clang', '-arch', 'x86_64']
objcpp = ['/usr/bin/clang++', '-arch', 'x86_64']
ar = 'ar'
strip = 'strip'
pkg-config = 'pkg-config'

[properties]
pkg_config_libdir = ''
needs_exe_wrapper = true

[host_machine]
system = 'darwin'
subsystem = 'macos'
kernel = 'xnu'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
CROSS
    meson setup "$build_dir" --cross-file "$work/cross-x86_64.ini" --prefix "$target_prefix" "${kk_driver_options[@]}" \
      -Dthreshold-foveation-root="$tf"
    meson compile -C "$build_dir"
    meson install -C "$build_dir"
    test -n "$(find "$target_prefix" -name '*kosmickrisp*.json' -print -quit)"
    cp "$tf/lib/libthreshold_foveation.1.dylib" "$target_prefix/lib/"
    build_vulkan_loader "$target_prefix" x86_64
  }
  build_mesa_host_tools
  if [[ "$PLATFORM" == macos-x86_64 ]]; then
    build_kosmickrisp_x86_64 "$PREFIX"
  else
    build_threshold_foveation "$PREFIX"
    meson setup "$work/build" --prefix "$PREFIX" "${kk_driver_options[@]}" \
      -Dthreshold-foveation-root="$tf" \
      -Dc_args=-mcpu=apple-m1 -Dcpp_args=-mcpu=apple-m1 \
      -Dobjc_args=-mcpu=apple-m1 -Dobjcpp_args=-mcpu=apple-m1
    meson compile -C "$work/build"
    meson install -C "$work/build"
    test -n "$(find "$PREFIX" -name '*kosmickrisp*.json' -print -quit)"
    cp "$tf/lib/libthreshold_foveation.1.dylib" "$PREFIX/lib/"
    build_vulkan_loader "$PREFIX" arm64
    meson setup "$work/zink-build" "$root" --buildtype release \
      -Dplatforms=macos -Dgallium-drivers=zink -Dvulkan-drivers= -Degl=enabled \
      -Dgles1=disabled -Dgles2=enabled -Dopengl=true -Dglx=disabled -Dgbm=disabled -Dllvm=disabled -Dzstd=disabled -Dspirv-tools=disabled \
      -Dc_link_args="-Wl,-rpath,$(brew --prefix)/lib" -Dcpp_link_args="-Wl,-rpath,$(brew --prefix)/lib"
    meson compile -C "$work/zink-build"
    mkdir -p "$PREFIX/zink/src/egl" "$PREFIX/zink/src/mesa/glapi/es2api" "$PREFIX/zink/src/gallium/targets/dri"
    cp "$work/zink-build/src/egl/libEGL.dylib" "$PREFIX/zink/src/egl/"
    cp "$work/zink-build/src/mesa/glapi/es2api/libGLESv2.dylib" "$PREFIX/zink/src/mesa/glapi/es2api/"
    cp "$work/zink-build/src/gallium/targets/dri/"libgallium*.dylib "$PREFIX/zink/src/gallium/targets/dri/"
    if [[ "${EXTRA_PLATFORM:-}" == macos-x86_64 ]]; then
      build_kosmickrisp_x86_64 "$PREFIX_EXTRA"
    fi
  fi
  fi
  ;;
klepton)
  make build/klepton-ld
  cp build/klepton-ld "$PREFIX/bin/"
  ;;
wine)
  brew install bison mingw-w64 freetype gnutls vulkan-loader molten-vk
  export PATH="$(brew --prefix bison)/bin:$PATH"
  cd "$work"
  "$root/configure" --prefix="$PREFIX" --enable-archs=i386,x86_64 --disable-tests \
    --without-x --with-freetype --with-gnutls --without-gstreamer --without-sdl \
    --without-cups --without-sane --without-usb --without-v4l2 --without-pcap \
    --without-krb5 --without-gphoto --without-capi --without-netapi --without-opencl --without-ffmpeg
  make -j3
  make install
  for lib in "$(brew --prefix gnutls)/lib/libgnutls.30.dylib" \
             "$(brew --prefix freetype)/lib/libfreetype.6.dylib" \
             "$(brew --prefix vulkan-loader)/lib/libvulkan.1.dylib" \
             "$(brew --prefix molten-vk)/lib/libMoltenVK.dylib"; do cp -L "$lib" "$PREFIX/lib/"; done
  test -x "$PREFIX/bin/wine"
  ;;
dxmt)
  work=$(mktemp -d "${RUNNER_TEMP:-/tmp}/threshold-dxmt.XXXXXX")
  brew install meson mingw-w64
  mkdir -p "$work/wine"
  curl --fail --location --retry 3 https://github.com/3Shain/wine/releases/download/v8.16-3shain/wine.tar.gz -o "$work/wine.tar.gz"
  shasum -a 256 "$work/wine.tar.gz" >> "$PREFIX/build-inputs.txt"
  tar -xzf "$work/wine.tar.gz" -C "$work/wine"
  if [[ "$PLATFORM" == macos-arm64 ]]; then export FOVEATION_ARCHITECTURES=arm64; fi
  llvm_prefix="${THRESHOLD_LLVM_PREFIX:-$work/llvm}"
  source "$(dirname "${BASH_SOURCE[0]}")/dxmt-llvm.sh"
  build_dxmt_llvm "$llvm_prefix"
  build_threshold_foveation
  if [[ "$PLATFORM" == macos-arm64 ]]; then
    stub="$work/wine-arm64"
    mkdir -p "$stub/bin" "$stub/lib/wine/aarch64-windows"
    cp "$work/wine/bin/winebuild" "$stub/bin/"
    for library in libwinecrt0.a libntdll.a libdbghelp.a; do
      cp "$work/wine/lib/wine/x86_64-windows/$library" "$stub/lib/wine/aarch64-windows/"
    done
    for library in ntdll.so winemac.so; do
      link_stub "$work/wine/lib/wine/x86_64-unix/$library" "$stub/lib/wine/aarch64-unix/$library"
    done
    printf '%s\n' '[binaries]' "c = 'x86_64-w64-mingw32-gcc'" "cpp = 'x86_64-w64-mingw32-g++'" \
      "ar = 'x86_64-w64-mingw32-ar'" "strip = 'x86_64-w64-mingw32-strip'" "windres = 'x86_64-w64-mingw32-windres'" \
      '[properties]' 'needs_exe_wrapper = true' \
      '[host_machine]' "system = 'windows'" "cpu_family = 'aarch64'" "cpu = 'aarch64'" "endian = 'little'" \
      > "$work/aarch64-unix.txt"
    meson setup "$work/build" --cross-file "$work/aarch64-unix.txt" --buildtype release \
      -Dnative_llvm_path="$llvm_prefix" -Dwine_install_path="$stub" -Dthreshold_foveation_root="$tf"
    ninja -C "$work/build" src/winemetal/unix/winemetal.so
    mkdir -p "$PREFIX/aarch64-unix"
    cp "$work/build/src/winemetal/unix/winemetal.so" "$PREFIX/aarch64-unix/"
    lipo "$PREFIX/aarch64-unix/winemetal.so" -verify_arch arm64
    lipo "$tf/lib/libthreshold_foveation.1.dylib" -verify_arch arm64
    otool -L "$PREFIX/aarch64-unix/winemetal.so" | grep -q '@rpath/libthreshold_foveation.1.dylib'
    grep -q DXMT_STAY_WARPED "$PREFIX/aarch64-unix/winemetal.so"
    cp "$tf/lib/libthreshold_foveation.1.dylib" "$PREFIX/aarch64-unix/"
    exit 0  # nothing follows the component case
  fi
  meson setup "$work/build" --cross-file build-win64.txt --buildtype release --prefix "$work/install" \
    -Dnative_llvm_path="$llvm_prefix" -Dwine_install_path="$work/wine" -Dwine_builtin_dll=true \
    -Dthreshold_foveation_root="$tf"
  meson compile -C "$work/build"
  meson install -C "$work/build"
  if [[ "$PLATFORM" == windows-x86_64 ]]; then
    cp -R "$work/install/x86_64-windows" "$PREFIX/"
    test -f "$PREFIX/x86_64-windows/d3d11.dll"
  else
    cp -R "$work/install/x86_64-unix" "$PREFIX/"
    test -f "$PREFIX/x86_64-unix/winemetal.so"
    otool -L "$PREFIX/x86_64-unix/winemetal.so" | grep -q '@rpath/libthreshold_foveation.1.dylib'
    cp "$tf/lib/libthreshold_foveation.1.dylib" "$PREFIX/x86_64-unix/"
  fi
  ;;
macos-wine-xr)
  if [[ "$PLATFORM" == windows-x86_64 ]]; then
    brew install mingw-w64
    clone_input https://github.com/KhronosGroup/OpenXR-SDK.git release-1.1.63 "$work/openxr"
    cmake -S "$work/openxr" -B "$work/loader" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc \
      -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ -DBUILD_TESTS=OFF -DBUILD_API_LAYERS=OFF \
      -DBUILD_LOADER=ON -DDYNAMIC_LOADER=ON -DBUILD_WITH_SYSTEM_JSONCPP=OFF \
      -DCMAKE_SHARED_LINKER_FLAGS='-static-libgcc -static-libstdc++'
    cmake --build "$work/loader" --target openxr_loader --parallel 3
    loader=$(find "$work/loader" -name '*openxr_loader.dll' -print -quit)
    test -n "$loader"
    cp "$loader" "$PREFIX/openxr_loader.dll"
    for license in "$work/openxr"/LICENSE*; do test ! -f "$license" || cp "$license" "$PREFIX/licenses/"; done
  else
    zsh scripts/package-steam-play.zsh "$work/steam-play"
    cp -R "$work/steam-play/." "$PREFIX/"
  fi
  ;;
*) echo "Unsupported component: $COMPONENT" >&2; exit 2 ;;
esac
