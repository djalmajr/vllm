# Appliance branch

vLLM with the fixes and options used to serve the appliance's models on one RTX PRO 6000 Blackwell (SM120).
`base.env` names the upstream commit and the official image built from it. Everything here edits or adds Python and JSON
files, so our image is that image with those files replaced, plus one FlashInfer module compiled from patched sources.

## Changes

| Commit subject | Turned on by | Drop when |
| --- | --- | --- |
| [Mistral] Honor thinking_token_budget with control tokens | always | vllm-project/vllm#64372 is merged |
| [Mistral5] Pad indexer heads when VLLM_USE_DEEP_GEMM=0 | always | fixed upstream |
| [Mistral5] Optionally keep embeddings and vision in host memory | `ML5_EMBED_HOST=1`, `ML5_VISION_HOST=1` | an upstream option exists |
| [Mistral5] Serve NVFP4 routed experts on SM12x | the checkpoint; `ML5_TRUNK=nvfp4\|fp8\|bf16`, `ML5_FP8_HEAD=1\|0` | upstream supports them |
| [Qwen4Exp] Optionally keep embeddings and vision in host memory | `QWEN4_EMBED_HOST=1`, `QWEN4_VISION_HOST=1` | an upstream option exists |
| [HYV4 Flash] Optionally keep embeddings in host memory | `HY4_EMBED_HOST=1` | an upstream option exists |
| [HYV4 Flash] Optionally keep vision in host memory | `HY4_VISION_HOST=1` | an upstream option exists |
| [HYV4] Support KV offloading with the DFly speculator | always | allowed upstream |
| [HYV4 Flash] Adjust KV cache group planning | `HY4_KV_GROUP=<n>` | planning accounts for windowed layers |
| [Muse Glimmer] Fix structured output | always | fixed upstream |
| [Muse Glimmer] Fix reasoning parser | always | fixed upstream |
| [Muse Glimmer] Fit the draft model in KV cache planning | `KV_DRAFT_FIT=1` | planning fits the draft page |

## Build

```bash
appliance/build.sh appliance/vllm:<tag>                       # on a host with Docker and the base image
appliance/build.sh x context-only | ssh <host> 'docker build --pull=false -t <tag> -'
```

Every push to this branch that changes the image also publishes it from GitHub Actions
(`.github/workflows/appliance-image.yml`) as `ghcr.io/djalmajr/vllm:<base commit>-<commit>`. Use it by digest, and measure
the models before moving a server to it.

The base image is the digest in `base.env`. The build stops if any file this branch replaces differs in it, or if the branch changes anything other than
Python and JSON files under `vllm/`.

### FlashInfer

`patch-flashinfer.py` adds clamped squared ReLU to the NVFP4 MoE kernel of FlashInfer 0.7.7 on SM12x, and stops if the
version or any passage it edits differs. FlashInfer's prebuilt modules do not have the change, so the patch renames the
SM12x MoE module and `prebuild-flashinfer.py` compiles it into the image. The other prebuilt modules stay in use.

The NVFP4 support for Mistral 5 (`nvfp4_routed_experts.py`, `nvfp4_trunk_modules.json`, and the changes to
`flashinfer_cutlass_moe.py` and `logits_processor.py`) and `patch-flashinfer.py` derive from work under Apache-2.0,
Copyright 2026 sojufx. It is meant for one GPU: the weight check assumes that each rank holds the whole model.

## Move to a new base

1. Pick an upstream `main` commit that has a `vllm/vllm-openai:nightly-<commit>` image.
2. `git rebase --onto <new> <old BASE_COMMIT> appliance`, dropping what is already upstream.
3. Update `base.env`, the table and, for a new FlashInfer, `patch-flashinfer.py`; build, and measure every model again before using the image.
