# Patches and engine provenance

No local patches are stored or required for this audit. The live test used the
official prebuilt **llama.cpp b13559** Windows CUDA 12.4 release and the
Unsloth `UD-Q8_K_XL` GGUF conversion as published; nothing was re-quantized,
patched or rebuilt.

| Item | Source / revision | Local status | Notes |
|---|---|---|---|
| Model weights | [`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF), revision `230bd63684ec5070de38c6feecec8ce2767de429` | Downloaded unmodified | `UD-Q8_K_XL` (2 shards), `mmproj-BF16.gguf`. Upstream base: `mistralai/NemoChonk-Nano-95B-A7B-Preview`; license: Mistral 5 Ecosystem Open-Weight License. |
| Model docs | [Unsloth guide: Mistral 5 Nano (NemoChonk 95B)](https://unsloth.ai/docs/models/mistral-5-nemochonk) | Read only | Quant/VRAM/usage reference; upstream claims are not local measurements. |
| Engine | `ggml-org/llama.cpp` release **b13559** (`1.2.0-dev`, commit `6a72ead81`, Clang 22.1.8) | Official prebuilt Windows CUDA 12.4 zips | `llama-b13559-bin-win-cuda-12.4-x64.zip` SHA-256 `c17e364dd0e6c81c05fb2216486a383db5f53b65eb650224225b43cec9383439`; `cudart-llama-bin-win-cuda-12.4-x64.zip` SHA-256 `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`. |
| NemoChonk support in llama.cpp | PR [#35028](https://github.com/ggml-org/llama.cpp/pull/35028) (`model: add Mistral NemoChonk Nano and Flash support`, merged 2026-12-17); PR [#35052](https://github.com/ggml-org/llama.cpp/pull/35052) (`model: support built-in MTP for NemoChonk`, merged 2026-12-18) | Included upstream | No patch applied. `b13559` is newer than both merges. |
| Chat-template fixes (upstream claim) | Unsloth model card and guide describe chat-template agreement tests: upstream llama.cpp template 255/301 vs `mistral_common`, Unsloth GGUF template 292/301, and their `unslothai/llama.cpp` fork changes fixing the remainder to 301/301 | **Not tested locally** | We ran upstream b13559; the live smoke probes passed, but the 301-conversation template parity test was not reproduced. |
| MTP | `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.53 GB) / `mtp/mtp-...-BF16.gguf` (5.11 GB) | Not downloaded / not tested | Optional speculative-decoding head listed on the model card; baseline `UD-Q8_K_XL` test was without MTP. |
| Other engines | Mistral native/vLLM (upstream targets H100/H200), Unsloth Desktop, Unsloth fork, Strata | Not tested | Model card/guide list Unsloth Desktop and llama.cpp; this audit tests only upstream llama.cpp b13559. |

Do not add local patches here without a reproducible diff, provenance and a
dedicated measurement note; keep third-party binaries and model weights
outside the repository.
