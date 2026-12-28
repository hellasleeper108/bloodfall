#!/bin/sh
# Builds ./bloodfall for the terminal, bloodfall.html for the browser and, where there is an
# NVIDIA driver, LLVM and SDL3 to build with, ./bloodfall-gpu.
set -eu
cd "$(dirname "$0")"
blood build bloodfall.main --release --opt 3 -o bloodfall
blood build bloodfall.web --target wasm32-unknown-unknown --emit cdylib --opt 3 -o web/bloodfall.wasm
python3 web/pack.py

for tool in llvm-link opt llc nvidia-smi; do
    command -v "$tool" >/dev/null || { echo "skipped bloodfall-gpu: no $tool"; exit 0; }
done
[ -f /usr/include/SDL3/SDL.h ] || { echo "skipped bloodfall-gpu: no SDL3 headers"; exit 0; }
rm -rf gpu/build
mkdir -p gpu/build
blood build bloodgpu.roots --emit ir -o gpu/build/ir
python3 gpu/ptx.py gpu/build/ir gpu/kernels.blood gpu/kernels.ptx
blood build bloodgpu.main --release --opt 3 -o bloodfall-gpu
