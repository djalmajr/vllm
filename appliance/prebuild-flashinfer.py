# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the patched SM120 MoE module into the FlashInfer package.

Modules under the package's `data/aot` load without compiling, whatever cache directory
the container mounts. Needs nvcc and FLASHINFER_CUDA_ARCH_LIST, but no GPU.
"""

import shutil

from flashinfer.jit import env
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module

spec = gen_cutlass_fused_moe_sm120_module()
if spec.name == "fused_moe_120":
    raise SystemExit("FlashInfer is not patched")
if spec.is_aot:
    raise SystemExit(f"{spec.name} is already built: {spec.aot_path}")
spec.build()
target = env.FLASHINFER_AOT_DIR / spec.name / spec.jit_library_path.name
target.parent.mkdir(parents=True)
shutil.copy2(spec.jit_library_path, target)
if spec.get_library_paths() != (target,):
    raise SystemExit(f"{spec.name} loads from {spec.get_library_paths()}")
print(f"built {target}")
