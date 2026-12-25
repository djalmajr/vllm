# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 sojufx
# ruff: noqa: E501, ISC004
"""Add clamped squared ReLU to FlashInfer 0.7.7's NVFP4 MoE kernel on SM12x.

Usage: patch-flashinfer.py [<flashinfer package directory>]

Nothing is written unless the version and every edited passage match. The patched
module gets its own name, as the prebuilt `fused_moe_120` of flashinfer-jit-cache would
otherwise be loaded in its place.
"""

import importlib.util
import sys
from pathlib import Path

VERSION = "0.7.7"
BACKEND = "data/csrc/fused_moe/cutlass_backend"
EDITS = {
    "jit/fused_moe.py": [
        (
            '    return gen_cutlass_fused_moe_module(nvcc_flags, "120", use_fast_build)\n',
            "    return gen_cutlass_fused_moe_module(\n"
            '        nvcc_flags, "120", use_fast_build,'
            ' module_name="fused_moe_120_clamped_relu2"\n'
            "    )\n",
        ),
    ],
    "fused_moe/core.py": [
        (
            "        if major != 10:\n"
            '            raise NotImplementedError("ClampedRelu2 requires an SM10x GPU")',
            "        is_sm12x_nvfp4 = (\n"
            "            major == 12\n"
            "            and input.dtype == torch.uint8\n"
            "            and fc1_expert_weights.dtype == torch.int64\n"
            "        )\n"
            "        if major != 10 and not is_sm12x_nvfp4:\n"
            "            raise NotImplementedError(\n"
            '                "ClampedRelu2 requires SM10x or SM12x NVFP4"\n'
            "            )",
        ),
        (
            "        if not (use_mxfp8_act_scaling or is_bf16):",
            "        if not (use_mxfp8_act_scaling or is_bf16 or is_sm12x_nvfp4):",
        ),
    ],
    f"{BACKEND}/flashinfer_cutlass_fused_moe_binding.cu": [
        (
            "TVM_FFI_ICHECK(!is_clamped_relu2 || requires_activation_fusion_gemm1)",
            "TVM_FFI_ICHECK(!is_clamped_relu2 || requires_activation_fusion_gemm1 ||\n"
            "                   (common::getSMVersion() / 10 == 12 && isNvfp4Quant()))",
        ),
    ],
    f"{BACKEND}/cutlass_fused_moe_kernels.cuh": [
        (
            "template <class ActFn>\n__device__ void setPerExpertActivationParams",
            """struct ClampedRelu2Adaptor {
  constexpr static bool IS_GLU = false;
  float limit;

  template <class Arr>
  __device__ Arr operator()(Arr const& input) const {
    Arr output;
    CUTLASS_PRAGMA_UNROLL
    for (int idx = 0; idx < Arr::kElements; ++idx) {
      float clamped = float(cutlass::bfloat16_t(limit * tanhf(input[idx] / limit)));
      float positive = fmaxf(clamped, 0.0f);
      output[idx] = float(cutlass::bfloat16_t(positive * positive));
    }
    return output;
  }
};

template <class ActFn>
__device__ void setPerExpertActivationParams""",
        ),
        (
            "  if constexpr (std::is_same_v<ActFn, SituAdaptor>) {",
            "  if constexpr (std::is_same_v<ActFn, ClampedRelu2Adaptor>) {\n"
            "    fn.limit = *params.clamped_relu2_limit;\n"
            "  } else if constexpr (std::is_same_v<ActFn, SituAdaptor>) {",
        ),
        (
            "  using KernelPtr = ActivationKernelPtr<T, GemmOutputType, ScaleBiasType>;",
            """  using KernelPtr = ActivationKernelPtr<T, GemmOutputType, ScaleBiasType>;
  if constexpr (BlockScalingType ==
                TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4) {
    if (activation_type == ActivationType::ClampedRelu2) {
      return &doActivationKernel<T, GemmOutputType, ScaleBiasType, ClampedRelu2Adaptor,
                                 BlockScalingType, DisableFP4QuantFastMath, NVFP4Config>;
    }
  }""",
        ),
        (
            "                           use_fused_activation_epilogue,\n"
            '                       "ClampedRelu2 requires a supported SM10x '
            'activation-fusion tactic");',
            "                           use_fused_activation_epilogue ||\n"
            "                           (config.sm_version >= 120 && "
            "config.sm_version < 130 && use_fp4),\n"
            '                       "ClampedRelu2 requires SM10x activation fusion or '
            'SM12x NVFP4");',
        ),
        (
            "  if (use_activation_fusion) {\n"
            "    TLLM_CHECK(swiglu_limit != nullptr);\n"
            "    initializeProfilerClampedRelu2Limit",
            "  if (mActivationType == ActivationType::ClampedRelu2 &&\n"
            "      mGemmToProfile == GemmToProfile::GEMM_1) {\n"
            "    TLLM_CHECK(swiglu_limit != nullptr);\n"
            "    initializeProfilerClampedRelu2Limit",
        ),
    ],
}


def main() -> None:
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
    else:
        spec = importlib.util.find_spec("flashinfer")
        if spec is None or spec.origin is None:
            sys.exit("flashinfer is not installed")
        root = Path(spec.origin).parent
    if f'__version__ = "{VERSION}"\n' not in (root / "_build_meta.py").read_text():
        sys.exit(f"{root} is not FlashInfer {VERSION}")

    patched = {}
    for name, edits in EDITS.items():
        source = (root / name).read_text()
        for before, after in edits:
            if source.count(before) != 1:
                sys.exit(
                    f"expected one match in {name}, got {source.count(before)}:\n{before}"
                )
            source = source.replace(before, after)
        patched[root / name] = source
    for path, source in patched.items():
        path.write_text(source)
    print(f"patched {len(patched)} files in {root}")


if __name__ == "__main__":
    main()
