# AGENTS.md - Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview) RTX 4090 audit repo guide

## Purpose

This repository is the local audit of **Mistral 5 Nano Preview**
(`mistralai/NemoChonk-Nano-95B-A7B-Preview`, Unsloth Dynamic GGUF
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`) on one **RTX 4090 24 GB** with
**128 GB DDR5** under Windows 11. It tests the **8-bit `UD-Q8_K_XL`** conversion
with **llama.cpp**. Every number in the docs was measured on this machine
unless explicitly marked upstream; conclusions must stay tied to logs and raw
JSON.

Sibling audits on the same RTX 4090: [Muse Glimmer 1.5 30B](https://github.com/adeism/muse-glimmer-1.5-30b-rtx4090-audit),
[Qwen4-35B-A3B](https://github.com/adeism/qwen4-35b-a3b-rtx4090-audit),
and [DeepSeek-V4.1-Flash-1214](https://github.com/adeism/deepseek-v4.1-flash-1214-rtx4090-audit).
Do not commit models, engine binaries, or unrelated artifacts here.

## Language and style

- **All tracked repository content must be in English** (docs, scripts,
  comments, strings, JSON keys/text, CSV headers). Chat replies may be in
  Indonesian if the user writes Indonesian.
- Preserve measured numbers, tables, paths, provenance and caveats verbatim.
  Never invent, round away or "fix" a measured value.
- State which machine state a measurement came from. Unmeasured cells stay
  explicit `TBD (Not Run)` / `TBD (Pending Run)`.

## Hardware, model, and software context (measured 2026-12-21)

- **Machine:** i9-13900K (24C/32T), 4 x 32 GB Corsair CMK64GX5M2B5200C40
  DDR5 running at **4000 MT/s** (128 GiB total), RTX 4090 24 GB (24,564 MiB
  reported, driver **616.92**), Windows 11. GPU idle before load: **1,132 MiB
  used / 23,007 MiB free** (includes desktop/display). No BIOS, clock, RAM or
  display settings were changed.
- **Unrelated RAM consumer left untouched:** `kiri-win.exe --background`
  (`C:\Users\MSI\AppData\Local\Kiri\kiri-win.exe`) held **~54 GiB working set**
  during the test; system available RAM before load was only ~39 GiB. This is a
  material caveat for RAM/page-cache behaviour and is recorded in the report.
- **Model:** `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, pinned revision
  `230bd63684ec5070de38c6feecec8ce2767de429` (last modified
  2026-12-19T11:15:38Z). Base checkpoint:
  `mistralai/NemoChonk-Nano-95B-A7B-Preview`; license: **Mistral 5 Ecosystem
  Open-Weight License** (model weights are not redistributed here).
  - `UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`
    — 49,963,182,176 bytes (46.53 GiB), SHA-256
    `6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392`.
  - `UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf`
    — 8,061,577,568 bytes (7.51 GiB), SHA-256
    `9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26`.
  - `mmproj-BF16.gguf` — 3,375,479,264 bytes (3.14 GiB), SHA-256
    `6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b`.
  - **Quant semantics:** `UD-Q8_K_XL` is a lossless conversion of the original
    checkpoint per Unsloth: **MXFP4 experts are kept** and the remaining
    weights are stored in **BF16** (not an all-tensor 8-bit quant). The two
    shards total 58,024,759,744 bytes (54.04 GiB / 58.02 GB decimal). Model
    metadata: `nemochonk`, 40 blocks, 512 routed experts (top-10) plus shared
    expert, 1,048,576 trained context, vocab 262,144; 56 MXFP4 expert tensors
    (~47.9 GB) + ~10.1 GB BF16/F32 non-expert tensors. No MTP tensors are
    present in the Q8_K_XL shards.
  - Local model directory: `D:\llm-models\NemoChonk-Nano-95B-A7B-Preview-GGUF\`
    (outside repo).
- **Engine:** official prebuilt **llama.cpp b13559** (`1.2.0-dev`, commit
  `6a72ead81`, Clang 22.1.8, Windows x86_64 CUDA 12.4 release) at
  `C:\Users\MSI\nemochonk-bench\llama-b13559\llama-server.exe`.
  Release zips: `llama-b13559-bin-win-cuda-12.4-x64.zip` SHA-256
  `c17e364dd0e6c81c05fb2216486a383db5f53b65eb650224225b43cec9383439`;
  `cudart-llama-bin-win-cuda-12.4-x64.zip` SHA-256
  `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`.
  No patches were applied; upstream PRs #35028 (NemoChonk support, merged
  2026-12-17) and #35052 (built-in MTP, merged 2026-12-18) are included.
- **Ports:** this repo uses **18096**. Existing audit servers use `18097`
  (Muse/DeepSeek), `18098` (Basalt), `18099` (Qwen4/Strata). Only one GPU
  server at a time; never start a second server on the same port.
- **Local config:** `scripts/config.local.json` (gitignored) holds this
  machine's paths; copy `scripts/config.example.json` to recreate it. Default
  alias/model id: `nemochonk-nano-95b-a7b-ud-q8_k_xl`.
- **Optional artifacts not downloaded/tested:** separate MTP head
  (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, 3.53 GB;
  `mtp/...BF16.gguf`, 5.11 GB), Unsloth Desktop / Unsloth llama.cpp fork,
  native vLLM/Mistral runtime. `mmproj-BF16.gguf` was downloaded for vision.

## Repository layout / where to look first

- `README.md` - TL;DR, verdict, quickstart, measured summary, related repos,
  repository map and license.
- `docs/full-audit.md` - full audit report with tables, provenance, method,
  raw evidence paths, limitations and conclusions.
- `docs/engines/llama-cpp.md` - llama.cpp-specific setup, flags, load evidence,
  measured results and memory analysis.
- `docs/engines/comparison-matrix.md` - local vs upstream claims matrix,
  engine support/readiness, and explicit `TBD (Not Run)` rows for untested
  engines/options.
- `patches/README.md` - patch/provenance index (no local patches stored).
- `scripts/start_nemochonk.ps1` / `scripts/stop_nemochonk.ps1` - launch and
  stop helpers (dry-run by default; `-Run` to start; PID/log/launch JSON in
  `logs/`, gitignored).
- `scripts/config.example.json` + `scripts/config-resolve.ps1` - portable
  config resolution: **CLI > environment variable > `scripts/config.local.json`
  > actionable error**.
- `scripts/run_cross_engine_eval.py` - stdlib correctness gate (identity,
  `17x23=391`, strict JSON, `is_prime` 6/6, 3 x decode baseline).
- `scripts/run_context_sweep.py` - stdlib calibrated 90-95% fill context sweep
  with 3-depth multi-needle, filled-context decode and warm-prefix append.
- `scripts/nemochonk_probes.py` - model-specific probes (identity/six-problem
  reasoning at `low`/`high`/`max`, tool calling, deterministic PNG vision QA).
- `scripts/make_vision_asset.py` - regenerates `assets/vision-test.png`
  (Pillow required; `assets/vision-test.png` is committed as the fixture).
- `scripts/sample-resources.ps1` - 2 s GPU/RAM sampler used for the
  sweep; writes CSV + summary JSON and stops when a sentinel file appears.
- `results/nemochonk-2026-12/llamacpp/` - raw JSON/Markdown/text evidence and
  copied launch config/server/engine logs. Existing result files are never
  modified; new runs add timestamped files.
- `logs/` (gitignored) - generated launch configs, server logs, PID files.
- `LICENSE` - MIT for scripts/patches; CC BY 4.0 for reports/data.

## Live validation 2026-12-21

- **Scope:** `UD-Q8_K_XL` (2 shards, 58,024,759,744 bytes / 54.04 GiB) +
  `mmproj-BF16.gguf` (3,375,479,264 bytes), upstream **llama.cpp b13559**
  (`1.2.0-dev`, commit `6a72ead81`), port **18096**, context **32,768** for
  baseline eval/probes and **262,144** for the verbose load/sweep server.
  Model/engine/launch paths and hashes are recorded in
  `results/nemochonk-2026-12/llamacpp/provenance-20261221.json`.
- **Placement / load:** `--n-gpu-layers 99 --n-cpu-moe 999 --fit off
  --load-mode auto`, BF16 mmproj on CUDA0. Verbose log (`-lv 4`): offloaded
  41/41 layers to GPU; CPU_Mapped buffers 45,696.00 + 1,536.00 MiB; CUDA0
  model buffer 8,086.37 MiB; KV 1,088.01 + 272.00 MiB; compute 1,634.01 MiB;
  mmproj model 3,219.09 MiB. READY: 32K server 33.99 s / VRAM 14,966 used,
  9,173 free; 262K verbose 27.99 s / VRAM 16,736 used, 7,403 free.
- **RAM caveat:** unrelated Kiri held ~54.29 GiB; free physical RAM dipped to
  ~8.7 GiB then ~1.34 GiB (probe start) and ~0.46–0.50 GiB with Windows
  `AvailableMBytes` 490–500 MiB; Windows trimmed Kiri working set to ~43.4–44
  GiB during the sweep; llama-server WS reached ~50.9 GiB (mmap pages).
  `--load-mode none` was not tested.
- **Correctness gate (32K server, `low`, temp 1.0, max 1024, `cache_n=0`):**
  all 5 checks pass (`results/.../cross-engine-eval-llamacpp-20261221-062358.json`):
  identity `"I’m an AI assistant, but I don’t have reliable information about
  my specific model name or developer."` (non-empty, no token leak); `391`;
  strict JSON valid 3-object array; `is_prime` 6/6; decode 3 x 1,024 =
  **23.81 / 26.13 / 26.36 tok/s** (mean **25.43**, sample SD 1.41), walls
  47.922 / 40.906 / 40.453 s, all finish `length`. Client/server decode
  matched. First cold 256-token request decoded 9.71 tok/s (page-in caveat).
- **Probes (32K server):** `probes-llamacpp-20261221-062732.json` and
  `probes-llamacpp-max4096-20261221.json`: six-problem **6/6** at all arms —
  `low` 631 completion / 30.735 s, `high` 1,473 / 58.578 s, `max` 2,424 /
  92.954 s with 4,096 cap (2,048 cap truncated max mid-reasoning, not a wrong
  answer); identity at max `"I’m an AI assistant developed by Mistral, with no
  specific model name provided."`; tool calling **2/2** (6.594 s, finish
  `tool_calls`); synthetic PNG vision **4/4** (817 prompt, 45 completion,
  10.812 s).
- **Calibrated sweep (262K-context verbose server, `low`):**
  4K tier actual 2,054 tokens (50.15% reserve-clamped;
one `/tokenize` calibration) — cold prefill 14.84 tok/s / TTFT 138.453 s
(page-cache cold), filled decode 21.39 tok/s (256, `length`, cache_n=2050),
warm +877 tokens TTFT 8.172 s / 108.52 tok/s, 3-depth needle all pass.
32K tier actual 30,160 tokens (92.04%; `/tokenize` 30,145) — cold prefill
178.37 tok/s / TTFT 169.188 s, filled decode 25.58 tok/s (213, `stop`),
warm +861 tokens TTFT 5.484 s / 160.74 tok/s, 3-depth needle all pass.
VRAM peak 16,769 / min free 7,370 MiB; sweep total 374.69 s; sampler peak
WS 52,052.1 MiB, peak llama VRAM 15,642.8 MiB, FreePhysicalMemory low
1,631.4 MiB, peak system RAM used 129,132.5 MiB (126.1 GiB), 132.27 W.
Raw: `results/nemochonk-2026-12/llamacpp/context-sweep/context-sweep-20261221-063419.json`
(+ `.md`) and `sweep-resources-ctx262k.*`. 64K/128K/256K and 1M are
TBD (Not Run); cached prefill ~178 tok/s makes 256K ~26 min alone.
- **Tools/scripts:** `start_nemochonk.ps1` / `stop_nemochonk.ps1` (portable
  config; dry run default; PID/logs in gitignored `logs/`),
  `run_cross_engine_eval.py`, `run_context_sweep.py`, `nemochonk_probes.py`,
  `sample-resources.ps1`, `make_vision_asset.py`. `scripts/config.example.json`
  + `config.local.json` resolution is CLI > env > local config > error.
- **Server state:** No server left running at end (stopped via
  `stop_nemochonk.ps1 -Label nemochonk-q8kxl-ctx262144-v4`); ports
  18096/18097/18098/18099 all free; idle VRAM 1,120 MiB used / 23,019 MiB free;
  RAM ~75.2 GiB used / ~52.5 GiB free in end snapshot; unrelated Kiri left running;
  no sibling server was running at start so none restored.

## Context standard for all testing (updated 2026-12-19)

All new tests in the four audit repos use one canonical context ladder and
reporting rule:

- **Canonical tiers (tokens):** `32,768` (32K fallback), `65,536` (64K),
  `131,072` (128K), `262,144` (256K); optional **`524,288` (512K)** only when
  the model/engine documents 512K+ support and VRAM/RAM fits with headroom.
  The model documents 1,048,576 trained context, but this engine/hardware run
  tests the tiers explicitly recorded in the results.
- **Default test context:** use `262,144` wherever the model fits on this
  24 GB RTX 4090 with at least ~1 GiB VRAM free after load and the engine
  supports it. If it does not fit, use the highest canonical tier that fits,
  record the chosen tier and reason (`standard_context_tier`), and never
  silently downgrade context inside a comparison.
- **Long-context sweep:** every new model/engine validation should test the
  available canonical depths at approximately **64K, 128K and 256K actual
  prompt tokens** (512K only for a 524,288 config), using the same
  needle-in-a-haystack / code-QA prompt set and recording actual
  prompt/completion tokens. Configured `--max-context` is a cap, not a tested
  depth: record both.
- **Same context across arms:** all quants, engines, presets or settings in a
  comparison table or A/B must run at the same canonical context tier and the
  same KV/sampling settings. If one arm needs a lower tier to fit, split the
  table, label the difference, and do not call it single-variable.
- **Metadata/artifacts:** every launch config, raw JSON and report row records
  configured context, canonical tier, actual prompt tokens, KV type and max
  output. Historical results keep their original measured contexts and are not
  rewritten or relabelled.

## Benchmark protocol (mandatory for new measurements)

1. **One server at a time.** Check target port free; stop leftover
   servers/engines first; stop newly started servers/engines afterwards unless
   the task is to leave one running for use. Verify idle VRAM and record it.
   Do not start servers or run benchmarks unless the task asks.
2. **Controlled A/B.** Change one variable at a time where possible; keep
   prompt builder, sampling, server flags, and machine identical across arms.
   Never compare across methods/packs as direct A/B; label cross-method
   numbers as indicative.
3. **Throughput cells:** 368 output tokens, `cache_prompt:false` (or unique
   nonce to defeat reuse where no flag exists), explicit sampling parameters in
   the payload, and record prompt/completion tokens and early stops. Leave
   reasoning headroom (`max_tokens >= 1024`; reasoning suites use 4096).
4. **Readiness:** wait for explicit health/readiness, `/v1/models`, loaded
   weights evidence in logs and the VRAM threshold where used. Do not use
   `/v1/models` alone as readiness.
5. **Cross-check engine logs:** load/split shards, offload placement
   (`n-cpu-moe`), prefill/decode, KV type, flash attention, mmproj placement,
   and intended reasoning path.
6. **Measure effort/acceptance per position** where relevant; record
   `accepted / offered` for speculative decoding (MTP was not tested here).
7. **VRAM/RAM:** sample `nvidia-smi --query-gpu=memory.used,memory.free` after
   load, before/after each generate, and at idle. Report whether figures are
   peak sampled values vs averages. RAM is total system RAM used/available, not
   model-attributable; note unrelated processes (Kiri).
8. **Noise rule:** differences below **5%** are noise. Single-sample rows are
   not proof; report ranges/SD/Welch t (n>=3) as indication. If below 5%, say so
   explicitly.
9. **Keep log evidence/artifacts:** save raw per-run JSON in `results/` (new
   timestamped files/dirs); cite exact logs/config paths, never modify measured
   values to match prose. If correcting, update report + aggregate JSON + README
   consistently and state what changed.
10. **Failure honesty:** OOM/crash/failed scenarios are recorded as `FAIL`
    with error text and last sampled VRAM/RAM; never fabricate numbers.

## Local server start/stop (llama.cpp b13559 / port 18096)

- **Dry run (default, prints exact command and writes `logs/<label>-launch.json`):**
  ```powershell
  cd D:\Github\mistral-5-nano-nemochonk-95b-rtx4090-audit
  .\scripts\start_nemochonk.ps1 -Label nemochonk-q8kxl-ctx32768
  ```
- **Start for real:**
  ```powershell
  .\scripts\start_nemochonk.ps1 -Label nemochonk-q8kxl-ctx32768 -Run
  ```
  Dry-run by default; refuses a busy port; waits for `/health` 200,
  `/v1/models`, and VRAM >= 8,000 MiB; writes `logs\<label>.pid`,
  `logs\<label>-launch.json`, `logs\<label>-stdout.log`,
  `logs\<label>-stderr.log`; prints `READY pid=...`.
- **Stop the server you started (or auto-discover a single PID file):**
  ```powershell
  .\scripts\stop_nemochonk.ps1 -Label nemochonk-q8kxl-ctx32768
  ```
  Verifies the PID is `llama-server.exe` from the configured `llama_bin_dir`
  before stopping; waits for the port to clear and VRAM <= 3,000 MiB.
- **Portable config:** paths come from CLI parameters, environment variables
  (`LLAMA_BIN_DIR`, `NEMOCHONK_MODELS_DIR`, `NEMOCHONK_MODEL_FILE`,
  `NEMOCHONK_MMPROJ_FILE`, `NEMOCHONK_PORT`, `NEMOCHONK_HOST`,
  `NEMOCHONK_ALIAS`, `NEMOCHONK_CONTEXT`), then `scripts/config.local.json`.
- **Run commands for this repo** (background for long runs; never poll output
  files in a loop; use completion notifications):
  ```powershell
  python scripts\run_cross_engine_eval.py --engine llamacpp `
    --base-url http://127.0.0.1:18096 --model nemochonk-nano-95b-a7b-ud-q8_k_xl `
    --reasoning-effort low --effort-style chat-template `
    --temperature 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 `
    --out-dir results\nemochonk-2026-12\llamacpp

  python scripts\run_context_sweep.py --engine llamacpp `
    --base-url http://127.0.0.1:18096 --model nemochonk-nano-95b-a7b-ud-q8_k_xl `
    --reasoning-effort low --effort-style chat-template `
    --temperature 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 `
    --tiers 4096 32768 --out-dir results\nemochonk-2026-12\llamacpp\context-sweep

  python scripts\nemochonk_probes.py --url http://127.0.0.1:18096 `
    --model nemochonk-nano-95b-a7b-ud-q8_k_xl `
    --out results\nemochonk-2026-12\llamacpp\probes-llamacpp-<timestamp>.json
  ```

## Pre-commit checks

1. Parse every `results/**/*.json` file.
2. Parse modified PowerShell files with PowerShell's parser
   (`[System.Management.Automation.Language.Parser]::ParseFile(...)`).
3. `python -m py_compile` modified Python scripts.
4. Scan tracked `.md`, `.ps1`, `.py`, `.json`, `.csv`, `.txt` files for residual
   Indonesian words; all tracked content must be English.
5. Run `git diff --check`; confirm no models, engine binaries, `logs/`, or
   gitignored artifacts are staged.
6. Confirm `git status` shows only intended changes; commit on `main` and push
   to `origin main`; verify the pushed hash with `git ls-remote`.

## Git

- Branch `main`; remote `origin`
  (`https://github.com/adeism/mistral-5-nano-nemochonk-95b-rtx4090-audit.git`).
- **Always use GitHub account `adeism` for this repo.** The repo-local
  credential helper `.git/gh-adeism-credential.ps1` requests a token with
  `gh auth token --user adeism`; do not rely on the global active `gh` account.
- Commit messages in English, concise and descriptive. Do not force-push or
  rewrite published history.
- Do not restart/stop unrelated user processes or modify VRAM/system/BIOS
  settings outside the requested task. `kiri-win.exe` was left running.
