# llama.cpp b13559 — Mistral 5 Nano / NemoChonk Nano 95B-A7B `UD-Q8_K_XL`

## Provenance

- Engine: official upstream `ggml-org/llama.cpp` release **b13559**
  (`1.2.0-dev`, commit `6a72ead81`, Clang 22.1.8, Windows x86_64 CUDA 12.4).
  - `llama-b13559-bin-win-cuda-12.4-x64.zip` — SHA-256
    `c17e364dd0e6c81c05fb2216486a383db5f53b65eb650224225b43cec9383439`
  - `cudart-llama-bin-win-cuda-12.4-x64.zip` — SHA-256
    `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`
  - `llama-server.exe --version`: `version: 1.2.0-dev (build 13559, commit
    6a72ead81)` / `built with Clang 22.1.8 for Windows x86_64`
  - `--list-devices`: `CUDA0: NVIDIA GeForce RTX 4090 (24563 MiB, 23036 MiB free)`
    before model load.
- No local patches; NemoChonk support comes from upstream PR #35028 and
  built-in MTP from PR #35052 (b13559 is newer than both).
- Model: `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` revision
  `230bd63684ec5070de38c6feecec8ce2767de429`, `UD-Q8_K_XL` (two shards,
  58,024,759,744 bytes total) + `mmproj-BF16.gguf` (3,375,479,264 bytes).

## Placement and launch arguments

The 8-bit `UD-Q8_K_XL` build is 54.04 GiB, larger than the 24 GB RTX 4090, so
the launch keeps routed expert tensors in host memory and places non-expert
weights and mmproj on the GPU:

| Flag | Value | Reason |
|---|---|---|
| `--model` | shard 1 `...-00001-of-00002.gguf` | Split GGUF loader picks up shard 2 via `split.count=2` |
| `--mmproj` | `mmproj-BF16.gguf` | Vision support; GPU offload enabled by default (no `--no-mmproj-offload`) |
| `--alias` | `nemochonk-nano-95b-a7b-ud-q8_k_xl` | OpenAI-compatible model id |
| `--host` / `--port` | `127.0.0.1` / `18096` | Audit port (siblings use 18097–18099) |
| `--ctx-size` | `32768` (baseline), variants recorded in results | Canonical 32K fallback tier; trained 1,048,576 not tested at full length |
| `--n-gpu-layers` | `99` | Offload all layers except tensors explicitly kept on CPU |
| `--n-cpu-moe` | `999` | Keep all routed MoE expert tensors in CPU memory (56 MXFP4 expert tensors, ~47.9 GB) |
| `--fit` | `off` | Deterministic explicit split instead of auto-fitting |
| `--load-mode` | `auto` | mmap-based loading; log warns CPU overrides with mmap are slower than `--load-mode none` (pinned) |
| `--threads` / `--threads-batch` | `16` / `16` | i9-13900K P-core threads |
| `--batch-size` / `--ubatch-size` | `2048` / `512` | Prompt processing / compute batch |
| `--flash-attn` | `on` | Flash attention |
| `--cache-type-k/v` | `q8_0` / `q8_0` | Quantized KV cache |
| `--cache-ram` | `0` | Disable extra host prompt-cache RAM (RAM pressure caveat) |
| `--parallel` | `1` | One active slot |
| `--no-context-shift` | flag | Do not silently shift context |
| `--jinja` | flag | Use embedded chat template (reasoning effort, tools, images) |
| `--reasoning-format` | `auto` | Client-observed reasoning field/content handling |
| `--reasoning-effort` | `high` (server default) | Per-request `chat_template_kwargs.reasoning_effort` can override to `low`/`high`/`max` |
| `--temp` / `--top-p` / `--top-k` / `--min-p` | `1.0` / `1.0` / `0` / `0.005` | Upstream recommended sampling |
| `--seed` | `42` | Fixed seed in probes |
| `--metrics` | flag | Prometheus metrics |

## Load and memory evidence

Two live loads were made with llama.cpp b13559; both are recorded.

### Baseline 32,768-context server (`-lv 3`)

- Process started 2026-12-21 06:22:01 local; `load_model: model loaded` and
  `listening on http://localhost:18096` at **33.99 s**; helper reported READY
  PID 66480 with **VRAM 14,966 MiB used / 9,173 MiB free**.
- Log warning: `tensor overrides to CPU are used with mmap enabled - consider
  using --load-mode none for better performance`.
- `/props`: `modalities = {vision: true, video: true, audio: false}`;
  `chat_template_caps`: tools, parallel tool calls, typed content, preserve
  reasoning, reasoning effort (`low`, `high`, `max`; rejects
  `minimal`, `medium`, `xhigh`); `default_generation_settings.n_ctx = 32768`.
- Log warnings: `image max tokens is capped to 2116 by default, the model
  supports up to 3025`; mmproj warmup sees unsupported CUDA operator
  `IM2COL: type = f32, ne = [8192 46 46 1]` and warns mmproj performance will
  be suboptimal; `--cache-ram 0` disables prompt cache and prompt sharing
  between slots is disabled (single slot); chat template supports preserving
  reasoning (enabled by default).
- VRAM during requests stayed ~14,992 MiB used / 9,147 MiB free.

### Verbose 262,144-context evidence run (`-lv 4`)

Restarted with `--ctx-size 262144 -lv 4` (label
`nemochonk-q8kxl-ctx262144-v4`) to capture tensor placement; raw excerpt in
`results/nemochonk-2026-12/llamacpp/load-evidence-verbose-ctx262144.txt`.

- `print_info`: model params **95.19 B**, `n_ctx_train = 1048576`,
  `n_ctx_orig_yarn = 1048576`; `load_tensors` log shows
  `offloading output layer to GPU`, `offloading 39 repeating layers to GPU`,
  `offloaded 41/41 layers to GPU`, and:
  - `CPU_Mapped model buffer size = 45696.00 MiB` (MXFP4 expert tensors)
  - `CPU_Mapped model buffer size = 1536.00 MiB` (additional host-mapped tensor)
  - `CUDA0 model buffer size = 8086.37 MiB` (BF16/F32 non-expert weights)
  - Total model buffers ≈ 47,232 + 8,086.37 MiB ≈ 54.02 GiB, matching the
    54.04 GiB on-disk shards.
- `llama_context`: `n_ctx = 262144`, `n_batch = 2048`, `n_ubatch = 512`;
  warning `n_ctx_seq (262144) < n_ctx_train (1048576) -- the full capacity of
  the model will not be utilized`.
- Context/memory buffers: `CUDA0 KV buffer size = 1088.01 MiB` + indexer
  KV `272.00 MiB` (262,144 cells) + `CUDA0 RS buffer size = 54.19 MiB`;
  `CUDA0 compute buffer size = 1634.01 MiB`; `CUDA_Host compute buffer size =
  286.02 MiB`; `mtmd_backends: using CUDA0 backend`; mmproj model size
  **3219.09 MiB** (`pixtral`, 30 layers, patch 14, image max tokens 2116 cap);
  `CUDA0 compute buffer size = 812.55 MiB`, CPU compute `132.25 MiB`, output
  `25.32 MiB`.
- Model loaded and listening at **27.99 s**; helper READY PID 55668:
  **VRAM 16,736 MiB used / 7,403 MiB free** (mmproj on GPU; 262K context).
- `--cache-ram 0` logs `prompt cache is disabled`; context checkpoints enabled
  (max 32, min spacing 8192); chat template example format includes
  `[MODEL_SETTINGS]{"reasoning_effort": "high"}`.
- Host RAM at/below the edge during this audit: before load, system had
  93,296 MiB used / 37,468 MiB free (Kiri 54.3 GiB); after warm-up,
  `FreePhysicalMemory` fell to 8.7 GiB and later to **~0.5–1.3 GiB**
  (Windows `AvailableMBytes` ~490–500 MiB) while `llama-server.exe` working
  set was ~50.9 GiB. This is a machine-state caveat, not model-attributable
  memory alone.

## Measured results

### Baseline server: 32,768 context, reasoning `low`

- **Correctness gate:** all 5 checks pass (`cross-engine-eval-llamacpp-20261221-062358.json`).
  Identity observed `"I’m an AI assistant, but I don’t have reliable information
  about my specific model name or developer."`; `17x23=391`; strict JSON valid
  3-object array; `is_prime` local 6/6; decode passed. `cache_n=0` on every
  request; reasoning separated into `reasoning_content` (usage
  `reasoning_tokens` was null).
- **Decode (3 x 1,024 tokens, unique nonces, `cache_prompt:false`):**
  **23.81 / 26.13 / 26.36 tok/s**, mean **25.43 tok/s**, sample SD 1.41;
  walls 47.922 / 40.906 / 40.453 s; all `finish_reason=length`.
  Client/server decode matched (23.84 / 26.17 / 26.39 vs 23.81 / 26.13 /
  26.36). First cold 256-token request after load was 9.71 tok/s (cold
  page-in).
- **Short prompt prefill:** 30–82 prompt tokens took 0.64–14.13 s TTFT
  (5.8–55.2 tok/s) depending cache/warm-up; 201–817 prompt tokens took
  4.08–9.23 s (50–89 tok/s). Short prompts are inefficient because each small
  batch touches experts across many CPU-resident layers.
- **Probes (`nemochonk_probes.py`):** six-problem **6/6** at `low` (631
  completion tokens, 30.735 s), `high` (1,473, 58.578 s), `max` with 4,096 cap
  (2,424, 92.954 s; 2,048 cap truncated mid-reasoning); identity at max
  `"I’m an AI assistant developed by Mistral, with no specific model name
  provided."`; tool calling **2/2** (6.594 s); synthetic PNG vision **4/4**
  (817 prompt tokens, 45 completion, 10.812 s).
- See [full-audit.md](../full-audit.md) for the calibrated context-sweep rows
  on the 262,144-context server and all tables.

## Tuning notes and caveats

- **RAM pressure is the dominant caveat.** With unrelated `kiri-win.exe`
  holding ~54 GiB and `--load-mode auto` (mmap) for 45,696 MiB of CPU expert
  buffers, the first large prompt after a fresh server load trains page cache
  by reading expert pages from NVMe. In the 262K verbose sweep, the 4K cold
  tier took TTFT **138.453 s** (**14.84 tok/s**) while the server working set
  grew from ~17 GiB to ~47 GiB; after caching, the 32K cold tier prefilled
  **30,160 tokens at 178.37 tok/s** (TTFT 169.188 s) and a warm 861-token
  append prefilled at 160.74 tok/s (TTFT 5.484 s). Filled-context decode was
  21.39 tok/s at 4K and 25.58 tok/s at 32K; short-prompt probes decoded
  25–27 tok/s after warm-up. A clean-RAM machine or a pinned `--load-mode
  none` setup (untested here) should behave differently.
- **`--load-mode none` untested:** llama.cpp warns that CPU tensor overrides
  with mmap are slower; the pinned alternative can allocate ~48 GB private
  host memory, risky with Kiri holding 54 GiB (pagefile already had a 45 GiB
  peak).
- **All experts on CPU:** `--n-cpu-moe 999` keeps 56 MXFP4 tensors in host
  memory; non-expert weights (8,086.37 MiB GPU model buffer) and mmproj fit in
  24 GB. GPU power was modest; the bottleneck is host memory bandwidth/page
  cache, not GPU compute. Offloading some experts to GPU (smaller
  `--n-cpu-moe`) was not benchmarked.
- **MTP not tested:** `UD-Q8_K_XL` shards contain no MTP tensors; the separate
  `mtp-...Q8_0.gguf` (3.53 GB) was not downloaded. b13559 includes built-in MTP
  support (PR #35052).
- **Vision warning:** `mmproj-BF16.gguf` warmup reports unsupported CUDA op
  `IM2COL` (f32) and says projector performance will be suboptimal; synthetic
  PNG QA still passed 4/4 in 10.812 s. `image max tokens` defaults to 2,116
  (model supports 3,025 via `--image-max-tokens`, untested).
- **Upstream vs local:** 172 tok/s RTX 5090, KLD lossless verification, template
  parity 255/292/301-of-301, full 1M context, and MTP are upstream claims not
  reproduced here. Local sampling matched the model card (temp 1.0, top_p 1.0,
  min_p 0.005, top_k 0).
- **Prompt cache disabled:** `--cache-ram 0`; single slot, no prompt sharing;
  context checkpoints enabled (32 checkpoints, 8192 min spacing). Warm-prefix
  reuse in the sweep relies on in-slot KV reuse.
