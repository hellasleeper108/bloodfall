#!/bin/sh
# Builds ./bloodfall for the terminal, bloodfall.html for the browser and, where there is an
# NVIDIA driver, LLVM and SDL3 to build with, ./bloodfall-gpu.
set -eu
cd "$(dirname "$0")"
lacks() { for tool in "$@"; do command -v "$tool" >/dev/null || { echo "$tool"; return 0; }; done; return 1; }

blood build bloodfall.main --release --opt 3 -o bloodfall

# The kernels, as WGSL for browsers. Without LLVM, the ones in the repository do.
rm -rf gpu/build
mkdir -p gpu/build
if tool=$(lacks llvm-link opt); then echo "kept gpu/kernels.json: no $tool"; else
    blood build bloodgpu.roots --emit ir -o gpu/build/ir
    python3 gpu/wgsl.py gpu/build/ir gpu/kernels.blood gpu/kernels.json
fi
blood build bloodpage.web --target wasm32-unknown-unknown --emit cdylib --opt 3 -o web/bloodfall.wasm
python3 web/pack.py

if tool=$(lacks llvm-link opt llc nvidia-smi); then echo "skipped bloodfall-gpu: no $tool"; exit 0; fi
[ -f /usr/include/SDL3/SDL.h ] || { echo "skipped bloodfall-gpu: no SDL3 headers"; exit 0; }
python3 gpu/ptx.py gpu/build/ir gpu/kernels.blood gpu/kernels.ptx
blood build bloodgpu.main --release --opt 3 -o bloodfall-gpu
