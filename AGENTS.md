# AGENTS.md - Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview) RTX 4090 audit repo guide

## Purpose

This repository is the local audit of **Mistral 5 Nano Preview**
(`mistralai/NemoChonk-Nano-95B-A7B-Preview`, Unsloth Dynamic GGUF
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`) on one **RTX 4090 24 GB** with
**128 GB DDR5** under Windows 11. It tests the **8-bit `UD-Q8_K_XL`** conversion
with **llama.cpp**, a **Strata compatibility check** (Strata 0.2.36 rejected
the Unsloth GGUF and was tested with its own Compact `.strata` pack
separately; **Strata 0.2.44 added official ISTA-DASLab GSQ-RCO GGUF support
and was live-tested with GSQ-RCO-IQ3_S while still refusing the Unsloth Q8
GGUF**), a **DMTP-5 MTP follow-up** (greedy-only at 128K in 0.2.36, later
single 256K MTP-on reserve-3.0 sweep passed with tight 482 MiB free VRAM;
default 256K stays MTP off + reserve 4.0; 0.2.44 drafts at T=1.0) and
**OpenCode integration smoke validation**. Every number in the docs was
measured on this machine unless explicitly marked upstream; conclusions must
stay tied to logs and raw JSON.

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
- **Engine (recent Strata follow-up):** isolated **Strata 0.2.36** terminal
  build **0.1.87** (control 0.1.87, Python 3.12.15) at `D:\Strata0236` with
  `STRATA_NO_PATH=1`, `STRATA_DATA_DIR=D:\Strata0236`; engine
  **`strata-nemochonk` 0.1.88** (`windows-x86_64`, CUDA 13, `sm_89`) at
  `C:\Users\MSI\AppData\Local\Strata\components\shapes\nemochonk\engine\0.1.88-windows-x86_64-cuda-cuda13\strata-nemochonk.exe`.
  `D:\Strata0236\data\models\nemochonk\` holds
  `NemoChonk-Nano-95B-A7B-Compact.strata` (38,153,666,560 bytes / 35.53 GiB,
  Strata requantization), `NemoChonk-Nano-95B-A7B-Vision.strata`
  (1,742,110,720 bytes / 1.62 GiB) and `NemoChonk-Nano-95B-A7B-DMTP5.strata`
  (1,075,544,064 bytes / 1.00 GiB, SHA-256
  `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`, tested
  in the MTP follow-up); Ultra (50,699,124,736 bytes) was not downloaded.
  Shared AppData got the new engine/launch logs; existing Qwen4 engines
  (0.1.83/0.1.74) and original Strata 0.1.83 terminal were left in place.
  Upstream release:
  <https://github.com/Niko1221/Strata/releases/tag/v0.2.36>.
- **Engine (Strata 0.2.44 GSQ-RCO follow-up, 2026-12-29):** signed-feed
  `strata update` moved Control **0.1.89 -> 0.1.96**, `strata-nemochonk`
  **0.1.88 -> 0.1.96** (`windows-x86_64`, CUDA 13, `sm_89`, build
  `3cc82e5a4e61+cuda13.0-win-x86_64`) and shared Qwen4 **0.1.89 -> 0.1.94**
  (old engine versions retained for rollback; feed sequence 170 generated
  2026-12-25T18:04:46Z). Current engine path:
  `C:\Users\MSI\AppData\Local\Strata\components\shapes\nemochonk\engine\0.1.96-windows-x86_64-cuda-cuda13\strata-nemochonk.exe`.
  Added model:
  `D:\Strata0236\data\models\nemochonk\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`
  (**39,965,122,144 bytes / 37.22 GiB**, SHA-256
  `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`) from
  `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` revision
  `e91443894077fb5c48c426c242fe05e277bf9137`; reused `DMTP5.strata` and
  `Vision.strata`. Strata 0.2.44 supports only the five official
  ISTA-DASLab GSQ-RCO GGUFs and `.strata` packs; Unsloth `UD-Q8_K_XL` is
  still refused (exit 5). Upstream release:
  <https://github.com/Niko1221/Strata/releases/tag/v0.2.44>.
- **Ports:** this repo uses **18096**. Existing audit servers use `18097`
  (Muse/DeepSeek), `18098` (Basalt), `18099` (Qwen4/Strata). Only one GPU
  server at a time; never start a second server on the same port.
- **Local config:** `scripts/config.local.json` (gitignored) holds this
  machine's paths; copy `scripts/config.example.json` to recreate it. Default
  alias/model id: `nemochonk-nano-95b-a7b-ud-q8_k_xl`.
- **Optional artifacts:** separate llama.cpp MTP head
  (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, 3.53 GB;
  `mtp/...BF16.gguf`, 5.11 GB) not downloaded/tested; Unsloth Desktop /
  Unsloth llama.cpp fork, native vLLM/Mistral runtime, Basalt not tested.
  `mmproj-BF16.gguf` was downloaded for vision. On Strata, DMTP-5 was
  downloaded and tested (follow-up below); Ultra and q8_0/q4_0 KV for packs
  were not validated.

## Repository layout / where to look first

- `README.md` - TL;DR, verdict, quickstart, measured summary, related repos,
  repository map and license.
- `docs/full-audit.md` - full audit report with tables, provenance, method,
  raw evidence paths, limitations and conclusions.
- `docs/engines/llama-cpp.md` - llama.cpp-specific setup, flags, load evidence,
  measured results and memory analysis.
- `docs/engines/strata-0.2.44-gsq-rco.md` - latest Strata follow-up: 0.2.44 +
  official GSQ-RCO-IQ3_S GGUF (build choice, default-reserve load/eval/probes,
  64K stall, `NCX_RESERVE_GIB=4.0` relaunch and 64K/128K/256K sweep, upstream
  comparison, artifact index).
- `docs/engines/strata-0.2.36.md` - earlier Strata compatibility check (Q8 GGUF
  refusal + separate Compact pack load/eval/probes, default-reserve sweep,
  `NCX_RESERVE_GIB` headroom follow-up for 128K/256K, DMTP-5 MTP follow-up and
  OpenCode integration/smoke results).
- `docs/engines/comparison-matrix.md` - local vs upstream claims matrix,
  engine support/readiness, and explicit `TBD (Not Run)` rows for untested
  engines/options.
- `patches/README.md` - patch/provenance index (no local patches stored).
- `nemochonk.ps1` (repo root) - one-file OpenCode launcher: menu plus
  `256k|128k|q8`, `stop`, `status`, `logs [profile]`, `ask "prompt"`;
  readiness/pinned-fallback checks and matching OpenCode model hint.
- `scripts/start_nemochonk.ps1` / `scripts/stop_nemochonk.ps1` - launch and
  stop helpers (dry-run by default; `-Run` to start; PID/log/launch JSON in
  `logs/`, gitignored).
- `scripts/config.example.json` + `scripts/config-resolve.ps1` - portable
  config resolution: **CLI > environment variable > `scripts/config.local.json`
  > actionable error**.
- `scripts/run_cross_engine_eval.py` - stdlib correctness gate (identity,
  `17x23=391`, strict JSON, `is_prime` 6/6, 3 x decode baseline).
- `scripts/run_context_sweep.py` - stdlib calibrated 90-95% fill context sweep
  with 3-depth multi-needle, filled-context decode and warm-prefix append;
  `--fallback-scale` (default 1.0) scales the usage-fallback char estimate
  when no `/tokenize` exists (Strata used 1.059).
- `scripts/nemochonk_probes.py` - model-specific probes (identity/six-problem
  reasoning at `low`/`high`/`max`, tool calling, deterministic PNG vision QA).
- `scripts/make_vision_asset.py` - regenerates `assets/vision-test.png`
  (Pillow required; `assets/vision-test.png` is committed as the fixture).
- `scripts/sample-resources.ps1` - 2 s GPU/RAM sampler used for the
  sweep; writes CSV + summary JSON and stops when a sentinel file appears.
- `results/nemochonk-2026-12/llamacpp/` - raw JSON/Markdown/text evidence and
  copied launch config/server logs (logs stored as `.txt`).
- `results/nemochonk-2026-12/strata-0.2.36/` - Strata 0.2.36 Q8 refusal/scan/
  launch plans, Compact launch configs/choices, engine logs copied as `.txt`,
  eval, probes, default-reserve 4K/32K/64K context sweep, stalled
  default-reserve 128K diagnostics, reserve-adjusted 128K/256K context sweeps
  and diagnostics (`NCX_RESERVE_GIB`), models/props/metrics snapshots, end
  machine states.
- `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/` - Strata 0.2.44 update/
  provenance/GSQ-RCO model SHA-256, Q8 refusal on 0.2.44, default-reserve
  launch/eval/probes/metrics, default-reserve 64K stall evidence, reserve-4.0
  relaunch and `context-sweep-reserve4/context-sweep-20261229-095212.json` +
  `.md` (64K/128K/256K), sampler CSV/JSON, launch/choices/engine/server copies
  as `.json`/`.txt`, machine-state snapshots.
  Existing result files are never modified; new runs add timestamped files.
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

### Latest Strata 0.2.36 follow-up (2026-12-21, separate Compact pack)

- **GGUF compatibility:** `strata scan` reads the two Q8_K_XL shards as
  `arch=nemochonk`, quant 38, split 2, complete (`scan-q8kxl-human.txt`:
  "your own build"), but `strata launch --model-path ... --plan` exits **5**:
  `NemoChonk GGUF files are not supported by the shipped NemoChonk engine
  (strata-nemochonk reads Strata's .strata packs only)...`. Raw:
  `scan-q8kxl-strata-0.2.36.json`, `launch-plan-q8kxl-unsupported.json`,
  `launch-q8kxl-refusal.json`/`.txt`. No Q8 GGUF result on Strata.
- **Packs tested:** `NemoChonk-Nano-95B-A7B-Compact.strata`
  (38,153,666,560 bytes / 35.53 GiB, requantized, not the Unsloth Q8 weights)
  plus `...-Vision.strata` (1,742,110,720 bytes / 1.62 GiB). Ultra was not
  downloaded; DMTP-5 was downloaded/tested in the MTP/OpenCode follow-up
  below. All comparisons with llama.cpp Q8 are cross-pack/cross-engine
  indicative only.
- **32K server (port 18096, API key `local`, `--parallel 1`, `--tune skip`,
  `--access local`, `--vision cpu`, `--no-tui --yes`):** launched with
  `strata launch --family nemochonk --model Compact --context 32k ...`.
  Engine load **17.2 s**; `PLAN: context 0.78 + trunk 4.33 + state 0.04
  (kv_max 0.31 elastic) + scratch 2.29 + experts 15.46 (pool 4967) = 22.90
  GiB of budget 23.28 GiB`; `POOL 6738 exact-size hot slots + 128 scratch`;
  `pinned RAM 30.48 GiB, pageable RAM 0.24 GiB`; `READY: trunk 4.33 +
  experts 15.11 + state 0.03; GPU used 23.30 GiB of 23.99 GiB`. VRAM after
  ready **23,535 used / 604 free MiB**; `/v1/models` `nemochonk-compact`
  `n_ctx=32768`; metrics `mtp=0`, `drafting=off`, `kv=bf16`; vision CPU 1.75
  GiB RAM. Engine prints internal `serve: speculative decode on` / `spec ...
  lookup` lines, but all request timings had `draft_n=0`; **not** a DMTP-5 test.
- **Eval (`cross-engine-eval-strata-0.2.36-compact-20261221-080709.json`,
  `low`, top-level, temp 1.0, max 1024):** 5/5 checks pass; identity
  `"I’m an AI assistant, but I don’t have reliable details about my specific
  model or developer."`; 17x23=391; strict JSON valid 3 objects; `is_prime`
  6/6; decode **90.6 / 89.7 / 90.1 tok/s** (mean **90.13**, sample SD 0.45),
  walls 11.578 / 11.657 / 11.656 s, all `length`; all `cache_n=0`, `draft_n=0`.
- **Probes (`probes-llamacpp-20261221-080805.json`, engine label inside says
  Strata 0.2.36):** six-problem `low` **6/6** (250/1,298, 14.484 s), `high`
  **6/6** (248/1,589, 17.157 s), `max` **5/6** (246/1,590, 16.890 s; `D=1060`
  vs 385, JSON valid, `stop`); tool **2/2** (201/92, 1.578 s); vision **4/4**
  on CPU (817/60, TTFT 12.047 s, wall 12.719 s). `all_available_gates_passed=false`
  only because of max 5/6.
- **Context sweep (fresh 262,144-context server, 08:10:54; raw
  `context-sweep/context-sweep-20261221-081127.json` + `.md`, 3 rows):** no
  `/tokenize`; usage-fallback calibration (4K attempt 1 1,985 rejected; 4K
  attempt 2 2,053 accepted). **4K** actual
  2,053 (50.12%, reserve-clamped): prefill **3,696.4 tok/s**, TTFT 0.609 s;
  filled decode **91.5** (256, length); warm +1,006 TTFT 0.719 s; VRAM peak
  23,500 / min free 639 MiB; 3-depth needle all pass. **32K** actual 30,127
  (91.94%, attempt 1 28,491 rejected): prefill **4,753.7**, TTFT 6.516 s;
  filled decode **90.5** (`cache_n=28,672`); warm +995 TTFT 0.687 s; VRAM
  23,772 / 367; pass. **64K** actual 60,259 (91.95%, attempt 1 56,937
  rejected): attempt 1 fast (TTFT 18.219 s; pp-pool PCIe 10.29 GiB/s), attempt
  2 prefill **363.4 tok/s**, TTFT **166.297 s** (pp-pool PCIe **1.18 GiB/s**);
  filled decode **49.9** (`cache_n=57,344`); warm +982 TTFT 9.969 s; VRAM
  23,867 / 272; pass.
- **128K/256K default-reserve attempts not completed:** same-server 128K
  calibration reached 113,745 tokens at **0.30 GiB/s** (135.30 s) and was
  stopped; fresh 08:18:41 server attempt with the new `--fallback-scale 1.059`
  landed in band at 120,443 actual, mapped 1.172 GiB KV, shrank hot slots
  6,732 -> 6,455, logged pp-pool **1.24 GiB/s** at 67.07 s, and was stopped at
  12,288 read / 46.7 s (~238–325 tok/s); no completed row. **256K was never
  requested** in that run.
- **Headroom follow-up (default reserve stall):** fresh `--context 128k` server
  (engine reserve 0.375 GiB) READY used 23.21 GiB of 23.99 GiB; KV map 1.172
  GiB after hot pool 6,732 -> 6,502 (freed 0.484 GiB) -> device used 23.89 GiB.
  `nvidia-smi` showed 23,790–23,843 MiB used / **296–349 MiB free** during
  reading, PCIe **Gen4 x16 in all 186 reading samples**, 100% util, 108.5–125.7
  W (avg 111.7 W). At 382.8 s only **28,672 of 120,444 tokens** were read
  (mean 83.65 tok/s); engine pp_end logged **110.62 GiB in 383.72 s = 0.29
  GiB/s**, 50,597 copies; stopped/aborted (not a completed row). Consistent
  with Windows WDDM VRAM paging/back-pressure (no OS page counter sampled).
  Raw: `diag-default-128k-context128k-result.json`, `-samples.csv`,
  `-engine.txt`. `--context 128k` alone did not change the pool.
- **Reserve fix (fresh 262,144-context servers, same sweep protocol +
  `--fallback-scale 1.059`, attempt 1 accepted, 3-depth needle all pass):**
  - **128K, `--set NCX_RESERVE_GIB=3.0`**
    (`context-sweep-reserve3/context-sweep-20261221-090209.json`): actual
    120,444 / 91.89%; prefill **3,625.8 tok/s**, TTFT 33.547 s (wall 35.141 s;
    129 completion, `stop`); filled decode **72.5** (256, `length`,
    `cache_n=118,784`, TTFT 0.906 s); warm prompt 121,461, TTFT 1.125 s
    (2,900.9 tok/s), decode 91.0, completion 445 `stop`, `WARM_ACK`; VRAM
    22,858 / min free 1,281 MiB; duration 46.94 s. READY 21.40 GiB, reserve
    3.000 GiB, pool 5,862 hot slots (13.24 GiB), pinned RAM 30.48 GiB, KV map
    1.172 GiB -> device used 22.59 GiB; engine PCIe 451.26 GiB in 33.23 s =
    13.58 GiB/s, 207,500 copies.
  - **256K/262K, `--set NCX_RESERVE_GIB=4.0`**
    (`context-sweep-256k-reserve4/context-sweep-20261221-090531.json`): actual
    240,844 / 91.87%; prefill **2,744.4 tok/s**, TTFT 88.250 s (wall 90.281 s;
    140 completion, `stop`); filled decode **67.5** (256, `length`,
    `cache_n=237,568`, TTFT 2.297 s); warm prompt 241,861, TTFT 3.281 s
    (1,436.3 tok/s), decode 81.5, completion 556 `stop`, `WARM_ACK`; VRAM
    23,098 / min free 1,041 MiB; duration 107.69 s. READY 20.40 GiB, reserve
    4.000 GiB, pool 5,387 hot slots (12.24 GiB), pinned RAM 30.48 GiB, KV map
    2.312 GiB -> device used 22.71 GiB; engine PCIe 931.36 GiB in 87.75 s =
    10.61 GiB/s, 429,783 copies; warm short prefill 23.21 GiB / 2.99 s = 7.75
    GiB/s.
  - **Same 128K-context diagnostic with reserve 3.0**
    (`diag-reserve3-128k-context128k-*`): 120,445 tokens in **31.766 s =
    3,814.6 tok/s**, min free 1,265 MiB, PCIe Gen4 x16, power up to 252.4 W.
- **Operational caveats:** immediate `--restart`, and even relaunch ~3 s after
  `launch --stop` while the old engine was still exiting, failed pinned-RAM
  allocation (`resource already mapped`; fell back to pageable/PACK; 09:04:00
  section saved as `engine-compact-256k-reserve4-pinned-fail-attempt.txt`, not
  measured). Wait until no `strata-nemochonk.exe` remains; fresh launch then
  showed `pinned RAM 30.48 GiB, pageable RAM 0.24 GiB`. `--kv q8_0` is ignored
  for `.strata` packs (args lack `--kv`, log `kv=bf16`); `NCX_KV_TYPE` env
  exists as auto-fallback but untested here. Reserve shrinks hot pool 6,732 ->
  5,862/5,387 (47% -> 41%/38%); filled decode 72.5/67.5 at 128K/256K vs 90.5
  at 32K (different settings, single runs); 128K used reserve 3.0, 256K 4.0
  (no single reserve across both; 128K not re-run at 4.0). 512K/1M and Ultra
  untested; DMTP-5 follow-up below. Upstream RTX 4090 128K claims (114.84
  plain / 210.3 DMTP-5, Linux/CUDA 12.8) not exactly reproduced (local
  prefill 3,625.8 tok/s, plain decode 72.5).
- **End state:** latest snapshot 09:07:52: Strata stopped, ports 18096–18099
  free, no `strata-*` / `serve.server` / `strata_control.runtime` processes;
  idle VRAM **1,358 used / 22,781 free MiB**; RAM **40,914 used / 89,850 free
  MiB** (`machine-state-strata-20261221-reserve-end.txt`; earlier 08:22
  snapshot 1,094/23,045 MiB in `machine-state-strata-20261221-end.txt`).
  Unrelated `:8080` app and Kiri left running; original 0.1.83 terminal left
  in place. Raw: `results/nemochonk-2026-12/strata-0.2.36/`; full report
  `docs/engines/strata-0.2.36.md`.

### MTP follow-up + OpenCode integration (2026-12-21)

- **DMTP-5 proof:** `NemoChonk-Nano-95B-A7B-DMTP5.strata` was downloaded to
  `D:\Strata0236\data\models\nemochonk\` and SHA-256 verified. 128K launch:
  ```powershell
  $env:STRATA_DATA_DIR = 'D:\Strata0236'
  & 'D:\Strata0236\terminal\current\bin\strata.cmd' launch `
    --family nemochonk --model Compact --context 128k `
    --data-dir D:\Strata0236\data --port 18096 --parallel 1 `
    --api-key local --tune skip --access local --vision cpu `
    --no-tui --yes --mtp on --set NCX_RESERVE_GIB=3.0
  ```
  Clean 09:49:55 launch: POOL 5,184 hot slots (36%), pinned RAM 30.48 GiB,
  READY 19.99 GiB, `DMTP-5 loaded: 512/512 experts ... total delta 1095.6
  MiB (1.070 GiB)`, metrics `mtp=1`, `nvidia-smi` 21,186 used / 2,953 free
  MiB. Drafts are **greedy-only**: eval 5/5 (identity temp 0 152.9 tok/s,
  314 drafted / 183 accepted = 58.3%; temp 1.0 probes/decode 80.0 / 83.1 /
  83.2 tok/s with `draft_n=0`); 128K sweep 120,445 prompt (91.89%), prefill
  3,572.9 tok/s, TTFT 34.063 s, filled decode 77.1 (`draft_n=0`), warm 112.1
  (282/175 drafts), peak 22,548 / min free 1,591 MiB, 3-depth all pass;
  eval+sweep metrics 435/712 (61.1%). Engine `serve: speculative decode on`
  also prints when `mtp=0`, so use `DMTP-5 loaded` + `mtp=1` + drafts as proof.
- **256K:** default/recommended stays `--context 256k --mtp off --set
  NCX_RESERVE_GIB=4.0` (POOL 5,387, 38%, `mtp=0`; sweep 240,844 prompt,
  peak 23,098 / min free 1,041 MiB). `--mtp on` + reserve 4.0 drops to POOL
  4,706 (33%) and logs `speculative decode off`. Two earlier reserve-3.0
  MTP-on attempts (09:38/09:39) failed pinned-RAM allocation (`resource
  already mapped`, pinned 0.00 GiB fallback) and are unmeasured.
  **Fresh 256K MTP-on reserve-3.0 full sweep (10:43:26, single run) PASSED:**
  pinned RAM 30.48 GiB, POOL 5,184 (36%), READY 19.96 GiB, `DMTP-5 loaded`
  delta 1.072 GiB, speculative decode on; actual prompt 240,845 (91.88%),
  prefill 2,962.0 tok/s, TTFT 81.766 s, filled decode 71.1 (`draft_n=0`),
  warm greedy decode 113.0 (323 completion; 313/173 drafts), cold drafts
  128/76; metrics 441/249 drafts accepted (56.5%); VRAM peak **23,657 / min
  free 482 MiB** (tight), 3-depth all pass, no engine restart, duration
  96.08 s. Default OpenCode 256K remains MTP off + reserve 4.0; the reserve-3
  MTP-on run is now wired as launcher profile **`256k-mtp`** and OpenCode
  256K gained a **`greedy`** variant (user accepted the 482 MiB margin risk).
  **Live 256k-mtp + `#greedy` smoke (engine start 11:01:49):**
  `.\nemochonk.ps1 ask "Reply with exactly: OK" -Mode 256k-mtp` auto-started
  the server, status showed `Profile: 256k-mtp`, `mtp=1`, `drafting=True`;
  OpenCode `strata-nemochonk/nemochonk-compact-256k#greedy` printed `OK`,
  exit 0, elapsed 74.3 s (engine load 41.4 s); engine `MTP_STATS used=11
  accepted=18 drafted=28 cycles=17 emitted=35`; metrics 3 requests, 23,668
  prompt / 126 output, `drafts_offered=28`, `accepted=18` (64.3%); greedy
  request 23,199 prompt / 36 output, decode 104.7 tok/s, duration 7.2 s,
  drafts 28/18; VRAM at ready 21,369 / 2,770 MiB, after ask 21,575 / 2,564
  MiB; stopped via `nemochonk.ps1 stop`. New evidence:
  `opencode-smoke/opencode-256k-mtp-validation.txt`,
  `opencode-smoke/machine-state-20261221-256k-mtp-opencode-end.txt`,
  `metrics-strata-256k-mtp-after-opencode-greedy.json`,
  `models-strata-256k-mtp-opencode-greedy.json`,
  `engine-compact-256k-mtp-opencode-greedy.txt`,
  `server-compact-256k-mtp-opencode-greedy.txt`. Dedicated OpenCode model
  `strata-nemochonk/nemochonk-compact-256k-mtp` was then added (base body
  `reasoning_effort: low` + `temperature: 0`; variants off/low/high/max keep
  temp 0 plus `greedy` alias) and launcher profile `256k-mtp` remapped to it;
  backup `opencode.jsonc.bak-before-nemochonk-256k-mtp-model-20261221`.
  Live re-validation reused an already-running 256k-mtp server (started
  11:57:16, pid 28788/engine 50680; **left running**): direct new model with
  no variant printed `OK` exit 0 in 12.1 s, main 24,370/36, decode 109.8
  tok/s, drafts 32/20 (metrics after direct 3 req / 24,839 prompt / 113
  output / 105 offered / 61 accepted); launcher `ask -Mode 256k-mtp` printed
  `OK` exit 0 in 19.7 s, used `...-256k-mtp#greedy`, main 24,370/36 decode
  89.1 tok/s drafts 28/19; metrics immediately after 6 req / 63,308 / 528 /
  490 / 263 (53.7%). Saved snapshot adds an extra 12:00:07 request on the
  running server: 7 req / 75,707 prompt / 589 output / 538 offered / 296
  accepted (55.0%). Evidence: `opencode-smoke/opencode-256k-mtp-model-validation.txt`,
  `metrics-strata-256k-mtp-after-opencode-256k-mtp-model.json`,
  `engine/server-compact-256k-mtp-opencode-256k-mtp-model.txt`. Earlier sweep evidence:
  `mtp-sweep-256k-reserve3/context-sweep-20261221-104426.json` + `.md`,
  `engine-compact-256k-mtp-reserve3-full.txt`,
  `server-compact-256k-mtp-reserve3-full.txt`,
  `launch/choices-compact-256k-mtp-reserve3-full.json`,
  `metrics-strata-256k-mtp-reserve3-{before,after}-sweep.json`,
  `machine-state-20261221-256k-mtp-end.txt`.
- **Crash caveat:** early 128K MTP-on OpenCode smoke (09:28:49) hit engine
  `0xC0000409` (BEX64 in `ucrtbase.dll` offset `0xa527e`) at a 17,956-token
  prompt after `[pp-pool] + 64 staging slots`; auto-restart retry passed. A
  128K MTP-off reserve-3.0 launch then crashed 3x at the same prompt/exhausted
  restarts. Machine commit pressure was high (`kiri-win.exe` ~134.7 GiB
  private commit; commit limit ~237.9 GiB while engine pinned 30.48 GiB);
  root cause not isolated. Clean 09:49:55 MTP-on relaunch passed default,
  `#off`, `#greedy` OpenCode smoke without restart. Evidence:
  `engine-compact-128k-mtp-opencode-crash-restart.txt`,
  `server-compact-128k-mtp-opencode-crash-restart.txt`,
  `engine-compact-128k-mtp-opencode-clean.txt`. Check logs for pinned RAM
  30.48 GiB + `DMTP-5 loaded` + no restart; never measure pinned-fallback.
- **OpenCode config:** `C:\Users\MSI\.config\opencode\opencode.jsonc`;
  backups: `.bak-before-nemochonk-20261221-092619`,
  `.bak-before-nemochonk-greedy-20261221`,
  `.bak-before-nemochonk-labels-20261221`,
  `.bak-before-nemochonk-256k-mtp-20261221`,
  `.bak-before-nemochonk-256k-mtp-model-20261221`,
  `.bak-before-nemochonk-gsq-rco-20261229`. Default model unchanged
  (`opencode-go/deepseek-v4.1-flash`), existing providers untouched. Local
  providers use the router `http://127.0.0.1:18095/v1`, `apiKey: local`
  (qwen4 audit `scripts/local_model_router.py`; GSQ-RCO entry = router
  option 23); only one server at a time and the API model ID must match:

  | OpenCode model | API model ID | Required server | Context / output | Variants |
  |---|---|---|---|---|
  | **`strata-nemochonk/nemochonk-gsq-rco-iq3s-256k`** (added 2026-12-29, recommended NemoChonk quality profile) | `nemochonk-gsq-rco-iq3s-256k` -> router option 23 -> backend `nemochonk-gsq-rco-iq3_s` | `nemochonk.ps1 gsq`: Strata 0.2.44 GSQ-RCO-IQ3_S, 256K, MTP on, reserve 4.0 GiB (min free 1,007 MiB @256K), vision CPU | 262,144 / 32,768 | `off`, `low`, `high`, `max`, `greedy`; base body `reasoning_effort: high`; DMTP-5 drafts at temp 1.0 (no greedy needed); `greedy` = effort low + temp 0 |
  | `strata-nemochonk/nemochonk-compact-128k` | `nemochonk-compact` | 128K MTP on, reserve 3.0 | 131,072 / 32,768 | `off`, `low`, `high`, `max`, `greedy` (`greedy` = effort low + `temperature: 0`; only it drafts in OpenCode; default temp 1.0 gets 0 drafts) |
  | `strata-nemochonk/nemochonk-compact-256k` | `nemochonk-compact` | 256K MTP off, reserve 4.0 only (recommended default) | 262,144 / 32,768 | `off`, `low`, `high`, `max`, `greedy` (`greedy` = effort low + temp 0; no MTP drafts on MTP-off server); **recommended for ordinary OpenCode default sampling** |
  | `strata-nemochonk/nemochonk-compact-256k-mtp` | `nemochonk-compact` | 256K MTP on, reserve 3.0 via launcher profile `256k-mtp` (tight 482 MiB free min; user accepted risk) | 262,144 / 32,768 | `off`, `low`, `high`, `max`, `greedy`; base body greedy = `reasoning_effort: low` + `temperature: 0`, all variants carry temp 0; maps to `nemochonk.ps1 256k-mtp` and default `ask -Mode 256k-mtp` `#greedy` |
  | `llamacpp-nemochonk/nemochonk-q8kxl-32k` | `nemochonk-nano-95b-a7b-ud-q8_k_xl` | `.\scripts\start_nemochonk.ps1 -Label <label> -Run` (32K default; stop with `stop_nemochonk.ps1 -Label <label>`) | 32,768 / 16,384 | `low`, `high`, `max` via nested `chat_template_kwargs.reasoning_effort`; Q8 reference/eval only |
- **OpenCode validation:** `opencode debug config` exit 0; `opencode models`
  initially listed three, later four after adding
  `strata-nemochonk/nemochonk-compact-256k-mtp`; `opencode reload` ->
  `Configuration reloaded`. Smoke:
  - Strata 256K (09:27:06, READY 20.52 GiB): default + `#off` -> `OK`, exit
    0; metrics 5 requests / 36,822 prompt / 236 output / 0 drafts; no restart.
  - Strata 128K MTP-on clean: default `OK` wall 30.3 s, `#off` `OK` 10.3 s,
    `#greedy` `OK` 11.9 s; greedy latest 19,266 prompt / 18 completion,
    68.5 tok/s, **10 drafted / 6 accepted** (`MTP_STATS used=5 accepted=6
    drafted=10 cycles=11 emitted=17`); non-greedy 0 drafts.
  - Strata 256K MTP-on via `256k-mtp` profile: engine start 11:01:49, READY
    20.06 GiB + DMTP-5 (POOL 5,184, 36%, pinned RAM 30.48 GiB);
    `.\nemochonk.ps1 ask "Reply with exactly: OK" -Mode 256k-mtp` auto-started
    it and used `strata-nemochonk/nemochonk-compact-256k#greedy`; printed `OK`,
    exit 0, 74.3 s total (load 41.4 s); metrics requests 3 / prompt 23,668 /
    output 126 / drafts 28 offered, 18 accepted (64.3%); greedy request
    23,199 prompt / 36 output, decode 104.7 tok/s, 7.2 s, 28/18 drafts; engine
    `MTP_STATS used=11 accepted=18 drafted=28 cycles=17 emitted=35`; stopped
    with `nemochonk.ps1 stop`. Validation backup:
    `opencode.jsonc.bak-before-nemochonk-256k-mtp-20261221`; effective 256K
    variants `off/low/high/max/greedy`; evidence:
    `opencode-smoke/opencode-256k-mtp-validation.txt`.
  - Dedicated 256K MTP model (11:59, server 11:57:16 left running):
    `strata-nemochonk/nemochonk-compact-256k-mtp` with no variant -> `OK` exit
    0, 12.1 s, main request 24,370 prompt / 36 output, decode 109.8 tok/s,
    drafts 32/20; `ask -Mode 256k-mtp` -> `...-256k-mtp#greedy` `OK` exit 0,
    19.7 s, main drafts 28/19, helper 246/127; saved metrics snapshot 7
    requests / 75,707 prompt / 589 output / 538 offered / 296 accepted
    (55.0%, includes an extra 12:00:07 request on the running server).
    Evidence: `opencode-smoke/opencode-256k-mtp-model-validation.txt`.
  - llama.cpp Q8 32K: helper `start_nemochonk.ps1 -Label nemochonk-q8kxl-smoke -Run`
    ready 42.7 s, VRAM 15,045 / 9,094 MiB; default `OK` 151.5 s (prompt eval
    154.72 tok/s, decode 24.33 tok/s) and `#max` `OK` 139.8 s (159.11 tok/s
    prefill, 23.77 tok/s decode) on 19,254-token prompts; stopped with
    `stop_nemochonk.ps1` (port free, VRAM idle 1,209 MiB).
  - Smoke command form:
    `$env:STRATA_API_KEY='local'; opencode run --standalone --auto -m
    strata-nemochonk/nemochonk-compact-128k#greedy "Reply with exactly: OK"`
    (Strata provider auth uses env var or config apiKey `local`; avoid
    leaving stray `opencode` background jobs — check process tree if a run
    hangs).
  - Evidence: `results/nemochonk-2026-12/opencode-smoke/`,
    `metrics-strata-*-after-opencode*.json`,
    `engine-compact-128k-mtp-opencode-*.txt`,
    `server-compact-128k-mtp-opencode-*.txt`; `docs/engines/strata-0.2.36.md`.
- **End state (09:56:30 +07:00):** all servers stopped; ports 18096-18099
  free; no `strata-nemochonk`/`strata-vision`/`serve.server`/`llama-server.exe`/
  `strata_control.runtime`; idle VRAM 1,235 used / 22,904 free MiB; RAM
  35.3 GiB used / 92.4 GiB free
  (`results/nemochonk-2026-12/opencode-smoke/machine-state-20261221-opencode-end.txt`).
- **Later 256K MTP-on end state (10:48:24 +07:00):** an already-running 128K
  MTP-on server (started 10:24, pinned RAM 30.48 GiB) was stopped first to
  free :18096; then the 256K MTP-on reserve-3.0 test server was started
  (pinned RAM 30.48 GiB) and stopped via `nemochonk.ps1 stop` after the sweep.
  Ports 18096-18099 free; no engine/llama processes; idle VRAM 1,239 used /
  22,900 free MiB; RAM 32.2 GiB used / 95.5 GiB free; commit 45.96/185.44 GiB
  (`results/nemochonk-2026-12/strata-0.2.36/machine-state-20261221-256k-mtp-end.txt`).
- **256k-mtp OpenCode smoke end state (11:03:43 +07:00):** server stopped via
  `nemochonk.ps1 stop`; ports 18096-18099 free; no engine/llama processes;
  idle VRAM 1,388 used / 22,751 free MiB; RAM 33.5 GiB used / 94.2 GiB free;
  commit 46.61/185.44 GiB
  (`results/nemochonk-2026-12/opencode-smoke/machine-state-20261221-256k-mtp-opencode-end.txt`).
- **Dedicated-model re-validation (11:59–12:00, latest state):** an already
  running `256k-mtp` server (started 11:57:16, pid 28788/engine 50680) was
  reused and **left running**; the new model mapping
  `strata-nemochonk/nemochonk-compact-256k-mtp` was validated against it
  (direct OK 12.1 s drafts 32/20; launcher ask OK 19.7 s drafts 28/19; final
  saved snapshot 7 requests, 538/296 drafts). Do not assume port 18096 is
  free until checking; no new server was started/stopped by this update.
  Evidence: `opencode-smoke/opencode-256k-mtp-model-validation.txt`,
  `metrics-strata-256k-mtp-after-opencode-256k-mtp-model.json`.

## Live validation 2026-12-29 (Strata 0.2.44 + GSQ-RCO-IQ3_S)

- **Scope / provenance:** signed-feed update from `D:\Strata0236` terminal to
  **Strata 0.2.44** (Control/build **0.1.96**, `strata-nemochonk` **0.1.96**,
  CUDA 13, `sm_89`), feed sequence 170; shared Qwen4 moved 0.1.89 -> 0.1.94
  (old versions kept). Selected official ISTA-DASLab **GSQ-RCO-IQ3_S**
  (3.25 bpw, 37.22 GiB, upstream 99.9% base recovery) from
  `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` rev
  `e91443894077fb5c48c426c242fe05e277bf9137`: 39,965,122,144 bytes, SHA-256
  verified independently
  `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`; reused
  `DMTP5.strata` + `Vision.strata`. The sibling Muse `muse-chat-q4-32k`
  `llama-server.exe` on :18097 was running at task start and was stopped to
  free the single GPU, then restored after tests (READY, 18,399 MiB VRAM).
- **Unsloth Q8 still refused:** `strata scan` reads Q8_K_XL as
  complete/custom/can_start=false; `strata launch --model-path ... --plan`
  exits 5 (*"Unsupported community NemoChonk GGUF file ... official
  GSQ-RCO GGUFs ... .strata packs"*). Evidence:
  `scan-q8kxl-strata-0.2.44.*`, `launch-plan-q8kxl-strata-0.2.44.txt`.
- **Default-reserve 256K server (port 18096, `--vision cpu --mtp on --parallel
  1 --tune skip --access local`, API key `local`):** load **19.0 s**;
  `reserve 0.375 GiB`; PLAN `context 0.78 + trunk 2.45 + state 0.04 (kv_max
  2.50 elastic) + scratch 2.29 + experts 16.27 (pool 6462) = 22.90 GiB of
  23.28 GiB`; **6,367 hot slots** (14.85 GiB VRAM), pinned RAM 33.16 GiB;
  `DMTP-5 loaded` delta 1.057 GiB; speculative decode on (44% experts in VRAM,
  83% expected hit mass); `nvidia-smi` **23,428 used / 711 free MiB**;
  `/v1/models` id `nemochonk-gsq-rco-iq3_s`; `/tokenize` available; default
  conversation cache 8192 MiB / 12 slots; server log notes for
  `max_tokens=1024` thinking limited to 512 (`answer_room`).
- **Eval (`cross-engine-eval-strata-0.2.44-gsq-rco-iq3_s-20261229-091935.json`,
  `low`, top-level, temp 1.0, max 1024):** **5/5 pass**; identity
  `"I’m an AI assistant, but I can’t confirm my exact model name or developer
  from the information provided."`; `17x23=391`; strict JSON valid; `is_prime`
  6/6; decode **107.0 / 107.8 / 114.0 tok/s (mean 109.6, sample SD 3.83)**,
  walls 14.297 / 14.656 / 13.875 s, all `length`; DMTP-5 drafts now occur at
  T=1.0: eval 3,730 offered / 1,590 accepted (42.6%).
- **Probes (`probes-strata-0.2.44-gsq-rco-iq3_s-20261229.json`):** six-problem
  **6/6 low** (992 completion, 16.750 s, 113.0 tok/s), **5/6 high** (E=155 vs
  115, valid JSON, `stop`; 1,578, 16.312 s, 167.1 tok/s), **6/6 max** (1,578,
  12.688 s, 164.7 tok/s); tool **2/2** (201/104, 3.422 s, 114.5 tok/s); CPU
  vision **4/4** (817/57, TTFT 15.937 s, wall 16.578 s). `all_available_gates_
  passed=false` only because high was 5/6.
- **Default-reserve 64K stall (same headroom failure as 0.2.36):** first sweep
  request 60,292 tokens stuck at **17,203** after **1,598.9 s**
  (`prefill_tok_s_mean 10.94`); VRAM **23,921 used / 218 free MiB**, 100% GPU,
  106.6 W; `[pp-pool] prefill chunk 4096 ... 2.32 GiB borrowed from 1072 hot
  slots (1072 evicted, 17%)`, `+64 staging slots`; sampler peak 23,946 MiB.
  Aborted/cancelled, no completed row; evidence
  `engine/server-gsq-rco-iq3_s-256k-default-64k-stall.txt`,
  `metrics-...-default-64k-stall.json`, `gpu-stall-snapshot-20261229.txt`,
  `context-sweep/sweep-resources-gsq-rco-iq3_s-256k.{csv,json}`.
- **Reserve fix (`--set NCX_RESERVE_GIB=4.0`, fresh launch, same 256K):**
  `reserve 4.000 GiB`, PLAN experts 12.65 (pool 5022) = 19.28 GiB, **POOL
  5,134 hot slots** (12.00 GiB VRAM), pinned RAM 33.16 GiB, READY 19.34 GiB,
  load 30.2 s, `nvidia-smi` 20,743 used / 3,396 free MiB; DMTP-5 loaded delta
  1.093 GiB; speculative decode on (36% experts, 76% hit mass). `/tokenize`
  calibration accepted attempt 1 for all tiers (164.45 s total). Raw:
  `context-sweep-reserve4/context-sweep-20261229-095212.json` + `.md`,
  `context-sweep/sweep-resources-gsq-rco-iq3_s-256k-reserve4.{csv,json}`.
  - **64K:** 60,195 / 91.85%, prefill **3,978.0 tok/s** TTFT **15.391 s**,
    filled decode **107.0 tok/s** (`cache_n=57,344`, drafts 200/101), warm
    TTFT **1.515 s** (120.4 tok/s, +885), VRAM 21,319 / 2,820 MiB, 3-depth
    **all PASS**.
  - **128K:** 120,146 / 91.66%, prefill **3,783.3** TTFT **32.031 s**, filled
    decode **113.3** (`cache_n=118,784`, drafts 155/98), warm **1.250 s**
    (137.7 tok/s, +888), VRAM 21,961 / 2,178 MiB, **all PASS**.
  - **256K/262K:** 240,707 / 91.82%, prefill **2,861.7** TTFT **84.531 s**,
    filled decode **120.9** (`cache_n=237,568`, drafts 159/104), warm
    **2.922 s** (122.3 tok/s, +886), VRAM **23,132 / 1,007 MiB**, **all PASS**.
  - Sweep metrics: 10 requests, 1,265,909 prompt (827,392 reused), 2,334
    output, 1,685/1,082 drafts (64.2%). Sampler 67 samples: peak GPU 23,227
    MiB, peak engine VRAM 21,791 MiB, peak WS 3,444.7 MiB, peak private
    63,882.3 MiB, RAM min available 48,371.7 MiB.
- **Upstream vs local:** upstream 0.2.44 RTX 4090 24 GB IQ3_S at 64K claims
  prefill 3,951, plain decode 161.7, T=1.0 chat 212.0, T=0 drafted 209.0,
  100% parity; local prefill matched (3,978.0), local T=1.0 decode 107.0-109.6
  **not reproduced** (~50%); plain MTP-off not measured; upstream 99.9% base
  quality recovery/parity not re-run. Eval/probes on default reserve, sweep on
  reserve 4.0 (not single-variable). Not tested: other four GSQ-RCO quants,
  4K/32K tiers, 512K/1M, GPU vision, upstream mmproj/mtp GGUFs, multi-seed
  stats. OpenCode integration smoke-tested only (base + `#low` -> `OK`, exit
  0), not a coding-agent benchmark.
- **OpenCode integration (2026-12-29):** `strata-nemochonk/nemochonk-gsq-rco-iq3s-256k`
  added to `C:\Users\MSI\.config\opencode\opencode.jsonc` (backup
  `.bak-before-nemochonk-gsq-rco-20261229`), base body
  `reasoning_effort: high`, variants `off/low/high/max/greedy`, limit
  262,144 / 32,768, tools + text/image, `reasoningField: reasoning_content`.
  Router `local_model_router.py` maps `nemochonk-gsq-rco-iq3s-256k` ->
  option 23 -> port 18096 backend `nemochonk-gsq-rco-iq3_s`;
  `choose-model.bat` menu/dispatch/opt23/mapping and `switch_log.py` updated.
  Router restarted (`start-local-model-router.ps1`, pid 3636); `opencode debug
  config` exit 0; `opencode models` lists the entry. Smoke
  `$env:STRATA_API_KEY='local'; opencode run --standalone --auto -m
  'strata-nemochonk/nemochonk-gsq-rco-iq3s-256k' "Reply with exactly: OK"` ->
  `OK` exit 0, auto-switched from compact-128k via option 23 (engine log
  `reserve 4.000 GiB`, POOL 5134, READY 19.31 GiB load 27.0 s, DMTP-5 loaded
  delta 1100.9 MiB); 29,655-token OpenCode prompt, server 19 tokens in 8 s
  (62.9 tok/s overall) + helper 154 tokens in 2 s (125.7 tok/s); metrics
  sampled after smoke 3 req / 30,124 prompt / 174 output / 110 drafts offered
  / 73 accepted (66.4%). `#low` variant also `OK` exit 0. Another OpenCode
  request selected compact-128k afterwards, so GSQ was not left by the
  validation; picking the entry in OpenCode switches via option 23. Evidence:
  `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/opencode-gsq-validation.txt`,
  `opencode-gsq-smoke-20261229.txt`, `opencode-gsq-low-smoke-20261229.txt`.
- **End state (09:56:07 +07:00):** Strata stopped; ports 18096-18099 free; no
  `strata-nemochonk`/`strata-vision`/`llama-server` at snapshot; idle VRAM
  **1,478 used / 22,661 free MiB**; RAM **36,315 used / 94,449 free MiB**
  (`results/nemochonk-2026-12/strata-0.2.44-gsq-rco/machine-state-20261229-after-stop.txt`).
  Muse server was then restored on :18097; Kiri and `:8080` WSL app untouched.
  Raw: `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`; full report
  `docs/engines/strata-0.2.44-gsq-rco.md`.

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
   `accepted / offered` for speculative decoding. In the DMTP-5 follow-up,
   drafts occurred only at temp 0 (greedy); temp 1.0 rows had `draft_n=0`, and
   the engine's `serve: speculative decode on` line alone is not proof.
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

## One-file OpenCode launcher (`nemochonk.ps1`, port 18096)

- **Preferred easy path (no manual server commands):**
  ```powershell
  cd D:\Github\mistral-5-nano-nemochonk-95b-rtx4090-audit
  .\nemochonk.ps1 gsq          # recommended: Strata 0.2.44 GSQ-RCO-IQ3_S 256K, MTP on, reserve 4.0
  opencode                     # pick strata-nemochonk/nemochonk-gsq-rco-iq3s-256k
  .\nemochonk.ps1 stop
  ```
  No arguments opens an interactive menu (option 1 = gsq). Direct options:
  `.\nemochonk.ps1 gsq`, `.\nemochonk.ps1 256k` (earlier Compact 256K MTP
  off), `.\nemochonk.ps1 256k-mtp` (Compact 256K + DMTP-5 MTP on, reserve 3.0;
  tight 482 MiB free min; user accepted risk; maps to OpenCode
  `strata-nemochonk/nemochonk-compact-256k-mtp`), `.\nemochonk.ps1 128k`
  (Compact 128K + DMTP-5 MTP on, reserve 3.0), `.\nemochonk.ps1 q8`
  (llama.cpp UD-Q8_K_XL 32K), `.\nemochonk.ps1 status`,
  `.\nemochonk.ps1 stop`,
  `.\nemochonk.ps1 logs [gsq|256k|256k-mtp|128k|q8] [-Lines 30]`,
  `.\nemochonk.ps1 ask "prompt" [-Mode auto|gsq|256k|256k-mtp|128k|q8] [-Variant off|low|high|max|greedy]`.
  Add `-DryRun` to print commands without starting anything.
- **`ask` behavior:** uses the running server/model (refuses a profile mismatch),
  or starts `gsq` when none is running; calls
  `opencode run --standalone --auto -m <model>[#variant] "<prompt>"`
  (`STRATA_API_KEY=local` set temporarily); leaves the server running and
  prints the stop command. `gsq` maps to
  `strata-nemochonk/nemochonk-gsq-rco-iq3s-256k` (base high; MTP drafts at
  temp 1.0); `256k-mtp` maps to
  `strata-nemochonk/nemochonk-compact-256k-mtp` (base body greedy:
  `reasoning_effort: low` + `temperature: 0`; variants off/low/high/max keep
  temp 0, plus `greedy` alias) and defaults `ask` to `#greedy` so DMTP-5
  drafts occur; `gsq`, `256k`, `256k-mtp` and `128k` accept
  `off/low/high/max/greedy`; `q8` accepts `low/high/max`. Status detection
  distinguishes `256k` vs `256k-mtp` from `/metrics` `engine.mtp` (`0` vs
  `1`) and detects `gsq` from API model `nemochonk-gsq-rco-iq3_s` with
  256K context.
- **Safety/behavior:** refuses a busy or mismatched profile; waits for Strata
  `READY` + `/v1/models`; rejects an engine that logged pinned-RAM
  pageable/PACK fallback (`pinned RAM 0.00 GiB`) and stops it; stop waits for
  processes/port to clear and sleeps 5 s after stopping Strata; prints matching
  OpenCode model, variants, MTP metrics (Strata), VRAM and example commands.
- **Smoke-tested 2026-12-21:** `256k` start/status/ask/stop (OpenCode `OK`,
  exit 0), `256k-mtp` initial auto-start via `ask -Mode 256k-mtp` -> OpenCode
  `nemochonk-compact-256k#greedy` `OK`, exit 0, drafts 28/18 (`MTP_STATS
  used=11 accepted=18 drafted=28 cycles=17 emitted=35`), status detected
  `Profile: 256k-mtp`, then stop; `128k` start/ask `#greedy`/stop (`OK`,
  exit 0), `q8` start/status/logs/stop, idle `status`/`stop`, menu and
  `-DryRun`. After remapping `256k-mtp` to dedicated
  `strata-nemochonk/nemochonk-compact-256k-mtp`, live validation against an
  already-running 256k-mtp server gave direct base `OK` 12.1 s with 32/20
  drafts and `ask` `OK` 19.7 s with 28/19 drafts; that server was left
  running as found. All servers from earlier tests (through 11:03) had been
  stopped; the 10:24 externally-started 128K server was stopped before the
  10:43 256K sweep test. The `256k-mtp` auto-start warning showed the
  accepted 482 MiB margin risk.
- **GSQ-RCO profile `gsq` (2026-12-29):** added to `nemochonk.ps1`;
  `Start-Strata` uses `--model IQ3_S --mtp on --set NCX_RESERVE_GIB=4.0`
  for `gsq`, checks `DMTP-5 loaded`, status reports `Profile: gsq` and
  MTP metrics for `nemochonk-gsq-rco-iq3_s`. Verified live via router option
  23 and OpenCode base/`#low` smokes (`OK`, exit 0; see 2026-12-29 live
  validation above).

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

### Latest Strata local start/stop (isolated `D:\Strata0236`; port 18096)

- **Strata 0.2.44 GSQ-RCO GGUF (latest, 2026-12-29):** do not try the Unsloth
  Q8 GGUF (still refused, exit 5). Use official ISTA-DASLab GSQ-RCO
  (`IQ3_S` tested); `STRATA_DATA_DIR=D:\Strata0236`. On this 24 GB desktop the
  default 0.375 GiB reserve stalled at 64K with IQ3_S; use
  `--set NCX_RESERVE_GIB=4.0` for a fresh 256K-context server (verified
  `reserve 4.000 GiB`, POOL 5,134, READY 19.34 GiB, min free 1,007 MiB at
  256K). `/tokenize` is available in 0.2.44, so use
  `run_context_sweep.py` without `--fallback-scale`; model id is
  `nemochonk-gsq-rco-iq3_s`, API key `local`, top-level
  `reasoning_effort=low`.
  ```powershell
  $env:STRATA_DATA_DIR = 'D:\Strata0236'
  & 'D:\Strata0236\terminal\current\bin\strata.cmd' launch `
    --family nemochonk --model IQ3_S --data-dir D:\Strata0236\data `
    --context 256k --vision cpu --mtp on --tune skip --access local `
    --port 18096 --api-key local --parallel 1 --set NCX_RESERVE_GIB=4.0 `
    --no-tui --yes
  & 'D:\Strata0236\terminal\current\bin\strata.cmd' launch --stop
  Remove-Item Env:STRATA_DATA_DIR
  ```
  Engine log: `C:\Users\MSI\AppData\Local\Strata\launch\gsq-rco-iq3_s-256k.engine.log`;
  copied evidence goes to `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`
  with `.txt` extension. A stalled default-reserve request can ignore
  `--timeout` because SSE progress keeps the socket alive; abort the client
  and `launch --stop` (may report `server_stop_deadline_expired`, then the
  engine exits after drain/cancel). If `strata update` keeps reading an old
  feed, pass `--feed https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json`
  (Tested: update to 0.2.44 also moved shared Qwen4 0.1.89 -> 0.1.94; old
  engines retained).
- **Strata 0.2.36 Compact pack (historical; same `D:\Strata0236` data):**
  `--family nemochonk --model Compact --context 256k --vision cpu --mtp off
  --set NCX_RESERVE_GIB=4.0` etc.; see 0.2.36 report and commands below.
  ```powershell
  $env:STRATA_DATA_DIR = 'D:\Strata0236'
  & 'D:\Strata0236\terminal\current\bin\strata.cmd' launch `
    --family nemochonk --model Compact --context 256k `
    --data-dir D:\Strata0236\data --port 18096 --parallel 1 `
    --api-key local --tune skip --access local --vision cpu `
    --no-tui --yes --mtp off --set NCX_RESERVE_GIB=4.0
  & 'D:\Strata0236\terminal\current\bin\strata.cmd' launch --stop
  Remove-Item Env:STRATA_DATA_DIR
  ```
  (The 128K MTP-on command with `--context 128k --mtp on --set
  NCX_RESERVE_GIB=3.0` is in the MTP follow-up above.)
  **Long-context headroom (2026-12-21):** on this 24 GB Windows desktop,
  default reserve (0.375 GiB) stalls long prefills (128K left ~300 MiB free
  and collapsed to 0.29 GiB/s even with PCIe Gen4 x16). Use
  `--set NCX_RESERVE_GIB=3.0` for 128K or `4.0` for 256K on fresh
  `--context 256k` servers; verify engine log `reserve 3.000/4.000 GiB`,
  `READY` and the reduced hot pool (5,862 / 5,387 slots), and keep
  `--set NCX_RESERVE_GIB=...` in the launch command/JSON env. Do not expect
  `--context 128k` alone to fix it (elastic KV is auto on ≤24.5 GiB cards),
  and `--kv`/`--kv q8_0` do nothing for `.strata` packs. API calls used model
  `nemochonk-compact`, `Authorization: Bearer local`, top-level
  `reasoning_effort=low`, temp 1.0/top_p 1.0/top_k 0/min_p 0.005 and
  `run_context_sweep.py --fallback-scale 1.059`. Wait for the engine log
  `READY:` line (and VRAM headroom) before sending requests; before
  relaunching, wait until **no `strata-nemochonk.exe` / `serve.server`
  process remains** after `launch --stop` (otherwise pinned-RAM allocation
  fails with `resource already mapped` and experts fall back to
  pageable/PACK — do not measure that state). Engine logs are in the shared
  `C:\Users\MSI\AppData\Local\Strata\launch\compact-*.engine.log`; copied
  evidence goes to `results/nemochonk-2026-12/strata-0.2.36/` with `.txt`
  extension (repo ignores `*.log`). Do not kill unrelated processes.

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
