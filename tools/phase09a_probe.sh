#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

report=$(mktemp /tmp/genesis-phase09a.XXXXXX)

(
set -euo pipefail

echo "===== GENESIS PHASE 09-A ====="

echo "===== SYSTEM ====="
uname -sr
python3 --version

lscpu | grep -E 'Model name:|^CPU\(s\):|Architecture:' || true
free -h

echo "===== COMPILERS ====="

for c in gcc g++ clang++ cmake hipcc; do
    if command -v "$c" >/dev/null 2>&1; then
        echo "$c: AVAILABLE"
        "$c" --version 2>&1 | sed -n '1,2p' || true
    else
        echo "$c: NOT FOUND"
    fi
done

echo "===== WSL GPU DEVICE ====="

if [ -e /dev/dxg ]; then
    echo "DXG: AVAILABLE"
else
    echo "DXG: NOT FOUND"
fi

echo "===== ROCM ====="

if command -v rocminfo >/dev/null 2>&1; then
    rocminfo 2>&1 | grep -E 'gfx[0-9]+|Marketing Name:' || true
else
    echo "ROCMINFO: NOT FOUND"
fi

echo "===== NUMERICAL LIBRARIES ====="

ldconfig -p | grep -Ei 'rocblas|hipblas|amdhip|openblas' || true

echo "===== PYTHON LIBRARIES ====="

python3 - <<'PY'
import importlib.util

for name in ["numpy", "torch", "scipy"]:
    found = importlib.util.find_spec(name) is not None
    print(f"{name}: {'AVAILABLE' if found else 'NOT FOUND'}")
PY

echo "===== NATIVE GPU COMPUTATION TEST ====="

tmp=$(mktemp -d /tmp/genesis-hip.XXXXXX)
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/test.cpp" <<'CPP'
// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { \
        printf("HIP ERROR: %s\n", hipGetErrorString(e)); \
        return 1; \
    } \
} while (0)

__global__ void matmul(const float* a,
                       const float* b,
                       float* c) {
    int i = threadIdx.x;

    if (i < 4) {
        int r = i / 2;
        int col = i % 2;
        c[i] = a[r*2]*b[col]
             + a[r*2+1]*b[2+col];
    }
}

int main() {
    int count = 0;
    CHECK(hipGetDeviceCount(&count));
    printf("GPU count: %d\n", count);

    if (count < 1) return 1;

    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));

    printf("GPU: %s\n", prop.name);
    printf("Architecture: %s\n", prop.gcnArchName);
    printf("VRAM: %.2f GiB\n",
           prop.totalGlobalMem / 1073741824.0);

    float a[4] = {1,2,3,4};
    float b[4] = {5,6,7,8};
    float c[4] = {};
    float expected[4] = {19,22,43,50};

    float *da, *db, *dc;

    CHECK(hipMalloc(&da, sizeof(a)));
    CHECK(hipMalloc(&db, sizeof(b)));
    CHECK(hipMalloc(&dc, sizeof(c)));

    CHECK(hipMemcpy(da, a, sizeof(a),
                   hipMemcpyHostToDevice));

    CHECK(hipMemcpy(db, b, sizeof(b),
                   hipMemcpyHostToDevice));

    hipLaunchKernelGGL(matmul, dim3(1), dim3(4),
                       0, 0, da, db, dc);

    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    CHECK(hipMemcpy(c, dc, sizeof(c),
                   hipMemcpyDeviceToHost));

    bool ok = true;

    for (int i=0; i<4; i++) {
        printf("Result[%d]: %.2f | Expected: %.2f\n",
               i, c[i], expected[i]);

        if (c[i] != expected[i]) ok = false;
    }

    CHECK(hipFree(da));
    CHECK(hipFree(db));
    CHECK(hipFree(dc));

    printf("GPU MATMUL: %s\n", ok ? "PASS" : "FAIL");

    return ok ? 0 : 1;
}
CPP

hipcc_path=$(command -v hipcc || true)

if [ -z "$hipcc_path" ] && [ -x /opt/rocm/bin/hipcc ]; then
    hipcc_path=/opt/rocm/bin/hipcc
fi

if [ -z "$hipcc_path" ]; then
    echo "GPU TEST: BLOCKED - hipcc unavailable"
    exit 2
fi

"$hipcc_path" -O2 "$tmp/test.cpp" -o "$tmp/test"

echo "HIP COMPILATION: PASS"

"$tmp/test"

echo "NATIVE GPU BACKEND: PASS"

echo "===== REPOSITORY ====="
git log -1 --oneline
git status --short

echo "===== PHASE 09-A COMPLETE ====="

) > "$report" 2>&1

status=$?

echo "EXIT STATUS: $status" >> "$report"
echo "REPORT FILE: $report" >> "$report"

printf '\033[2J\033[3J\033[H'

cat "$report"

if command -v clip.exe >/dev/null 2>&1; then
    clip.exe < "$report"
fi

exit "$status"
