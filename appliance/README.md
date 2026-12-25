# Appliance branch

vLLM with the fixes and options used to serve the appliance's models on one RTX PRO 6000 Blackwell (SM120).
`base.env` names the upstream commit and the official image built from it. Everything here edits existing Python files,
so our image is that image with those files replaced.

## Changes

| Commit subject | Turned on by | Drop when |
|---|---|---|
| [Mistral] Honor thinking_token_budget with control tokens | always | vllm-project/vllm#64372 is merged |
| [Mistral5] Pad indexer heads when VLLM_USE_DEEP_GEMM=0 | always | fixed upstream |
| [Mistral5] Optionally keep embeddings and vision in host memory | `ML5_EMBED_HOST=1`, `ML5_VISION_HOST=1` | an upstream option exists |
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
appliance/build.sh x context-only | ssh <host> 'docker build --pull=false --build-arg BASE_IMAGE=<BASE_IMAGE> -t <tag> -'
```

The build stops if a file in the base image differs from `BASE_COMMIT`, or if the branch changes anything other than
existing Python files under `vllm/`.

## Move to a new base

1. Pick an upstream `main` commit that has a `vllm/vllm-openai:nightly-<commit>` image.
2. `git rebase --onto <new> <old BASE_COMMIT> appliance`, dropping what is already upstream.
3. Update `base.env` and the table, build, and measure every model again before using the image.
