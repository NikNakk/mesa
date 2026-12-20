#!/bin/bash
set -eu
out=$1
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
for s in sample.comp screen.vert screen.frag; do
    glslangValidator -V "$s" -o "$out/$s.spv"
done
c++ -std=c++17 -O2 -I/opt/homebrew/include micro.cpp -L/opt/homebrew/lib -lvulkan -o "$out/micro"
c++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal native.mm -o "$out/native"
