# Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview) on one RTX 4090 + 128 GB RAM — UD-Q8_K_XL (8-bit) audit

Audit of **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
Unsloth Dynamic GGUF `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, pinned
revision `230bd63684ec5070de38c6feecec8ce2767de429`) on an **RTX 4090 24 GB**,
128 GB DDR5 (4 x 32 GB running at 4000 MT/s) and an i9-13900K under Windows 11.
The tested quant is **`UD-Q8_K_XL`** (58,024,759,744 bytes / 54.04 GiB in two
shards) with **llama.cpp b13559**. Every number in this repository was measured
on the reference machine on 2026-12-21 unless marked upstream; raw JSON, logs
and copied launch config are in [`results/nemochonk-2026-12/llamacpp/`](results/nemochonk-2026-12/llamacpp/).

A **latest-Strata follow-up (2026-12-21)** is documented separately in
[`docs/engines/strata-0.2.36.md`](docs/engines/strata-0.2.36.md) with raw
evidence in
[`results/nemochonk-2026-12/strata-0.2.36/`](results/nemochonk-2026-12/strata-0.2.36/):
**Strata 0.2.36 rejects the Unsloth `UD-Q8_K_XL` GGUF** (shipped
`strata-nemochonk` reads `.strata` packs only) and was instead tested with
Strata's own requantized **Compact** pack (35.53 GiB). That is a separate
cross-pack test, not a controlled A/B with the llama.cpp Q8 rows below. The
same follow-up verified the **DMTP-5** drafter (greedy-only drafts; 128K
MTP on reserve 3.0; a later 256K MTP-on reserve-3.0 full sweep also passed
with tight 482 MiB free VRAM, while default 256K stays `--mtp off` +
reserve 4.0) and added validated OpenCode entries for Strata Compact
128K/256K and llama.cpp Q8 32K.

A **latest Strata 0.2.44 GSQ-RCO GGUF follow-up (2026-12-29)** is documented
in
[`docs/engines/strata-0.2.44-gsq-rco.md`](docs/engines/strata-0.2.44-gsq-rco.md)
with raw evidence in
[`results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`](results/nemochonk-2026-12/strata-0.2.44-gsq-rco/).
Strata **0.2.44** (`strata-nemochonk` **0.1.96**) adds support for the
official **ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF** builds
(not the Unsloth Q8 GGUF, which is still refused). The selected build is
**GSQ-RCO-IQ3_S** (3.25 bpw, 37.22 GiB, upstream 99.9% base quality
recovery). **Eval 5/5, decode mean 109.6 tok/s, probes low 6/6 / high 5/6 /
max 6/6, tool 2/2, CPU vision 4/4, tool calls 2/2; default reserve stalled at
64K, and `NCX_RESERVE_GIB=4.0` passed 64K/128K/256K** (prefill 3,978.0 /
3,783.3 / 2,861.7 tok/s; filled decode 107.0 / 113.3 / 120.9 tok/s). That is
a different quant/format/engine from the llama.cpp Q8 and 0.2.36 Compact
rows; comparisons are indicative only.

## Top Verdict & TL;DR

**Verdict:** `UD-Q8_K_XL` + `mmproj-BF16.gguf` **loads and runs correctly on one
RTX 4090 24 GB + 128 GB DDR5** with upstream **llama.cpp b13559**. The 58.02 GB
build is a **lossless mixed-precision conversion** (native MXFP4 experts kept,
non-expert weights BF16), not uniform 8-bit. The working split is
`--n-gpu-layers 99 --n-cpu-moe 999` (llama.cpp reports 41/41 layers offloaded
to GPU, with CPU tensor overrides putting **47,232 MiB** of model buffers in
host memory and **8,086.37 MiB** in the CUDA0 model buffer plus 3,219.09 MiB
mmproj on GPU. It was **ready in 28–34 s**; VRAM headroom was healthy
(**14,966 used / 9,173 free MiB** at 32K; **16,736 / 7,403 MiB** at 262K
configured).

- **Correctness gate 5/5 passed** at reasoning effort `low`: identity (observed
  `"I’m an AI assistant, but I don’t have reliable information about my
  specific model name or developer."`), `17x23=391`, strict JSON 3-object
  array, `is_prime` 6/6, 3 x decode. **Warm short-prompt decode 23.81 / 26.13 /
  26.36 tok/s (mean 25.43, 3 x 1,024 tokens)**; first-touch cold 256-token
  request was 9.71 tok/s while expert pages faulted in.
- **Capabilities:** six-problem reasoning **6/6 at `low`, `high` and `max`**
  with enough output budget (631 / 1,473 / 2,424 completion tokens, 30.7 /
  58.6 / 93.0 s; `max` needed a 4,096-token cap); tool calling **2/2**
  (`get_weather`, `read_file`); deterministic PNG vision **4/4**. Reasoning
  streams separately in `reasoning_content` (usage `reasoning_tokens` null).
- **Calibrated context sweep (262,144-context verbose server):** **4K and 32K
  passed the 3-depth multi-needle gate** at actual prompts **2,054**
  (50.15%, reserve-clamped) and **30,160** (92.04%) tokens with `cache_n=0`.
  32K cold prefill **178.37 tok/s** (TTFT 169.188 s), filled-context decode
  **25.58 tok/s**, warm append +861 tokens TTFT **5.484 s**, VRAM peak/min free
  **16,769 / 7,370 MiB**. Cold 4K prefill took TTFT 138.453 s (14.84 tok/s)
  due to first-touch page-in from NVMe plus RAM pressure. **64K / 128K / 256K
  and 1M are `TBD (Not Run)`** (cached prefill ~178 tok/s alone implies
  ~26 min for a 256K prompt; see [context sweep](#context-sweep)).
- **Main caveat:** unrelated `kiri-win.exe` held ~54 GiB working set; free
  physical RAM fell to ~8.7 GiB, then ~1.3 GiB, then ~0.5 GiB
  (`AvailableMBytes` 490–500 MiB), and Windows trimmed Kiri to ~44 GiB while
  llama-server's working set reached ~50.9 GiB. Host RAM/page cache is the
  bottleneck, not GPU. MTP, Unsloth fork/Desktop, vLLM, Basalt, KLD
  "lossless" verification, the Unsloth fork 301/301 template-parity claim
  and the upstream 172 tok/s RTX 5090 claim were **not tested/reproduced**.
  This is a usable 8-bit NemoChonk evaluation setup, **not** a faster daily
  262K coding/agent driver than the sibling Qwen4/Swift audit.
- **Latest Strata 0.2.44 + official GSQ-RCO-IQ3_S GGUF (2026-12-29):**
  Strata 0.2.44 (`strata-nemochonk` 0.1.96) now runs the **official
  ISTA-DASLab GSQ-RCO GGUFs** (and still refuses the Unsloth Q8 GGUF, exit 5).
  **IQ3_S** (37.22 GiB, upstream 99.9% base quality recovery) was downloaded
  and SHA-256 verified, loaded in 19.0 s (default reserve: 6,367 hot slots,
  pinned RAM 33.16 GiB, 23,428 MiB VRAM used / 711 MiB free). **Eval 5/5**
  passed: decode **107.0 / 107.8 / 114.0 tok/s (mean 109.6)**, identity
  uncertain/no leak, DMTP-5 drafted at T=1.0 (3,730 offered / 1,590 accepted,
  42.6%). Probes: six-problem **6/6 low, 5/6 high (E=155), 6/6 max**; tool
  **2/2**; CPU vision **4/4**. **Default reserve stalled at 64K** (17,203 /
  60,292 tokens after ~1,600 s, ~218 MiB free VRAM); fresh server with
  `NCX_RESERVE_GIB=4.0` (5,134 hot slots, READY 19.34 GiB, min free
  1,007 MiB at 256K) passed **64K/128K/256K** with exact 3-depth needles:
  actual prompts 60,195 / 120,146 / 240,707; cold prefill **3,978.0 /
  3,783.3 / 2,861.7 tok/s** (TTFT 15.391 / 32.031 / 84.531 s); filled decode
  **107.0 / 113.3 / 120.9 tok/s**; warm +~1K TTFT 1.515 / 1.250 / 2.922 s.
  Upstream RTX 4090 64K T=1.0 chat claim 212.0 tok/s was **not reproduced**
  (local 107.0 filled decode / 109.6 eval mean); prefill matched (local 3,978
  vs upstream 3,951). Full detail:
  [docs/engines/strata-0.2.44-gsq-rco.md](docs/engines/strata-0.2.44-gsq-rco.md).
- **Earlier Strata 0.2.36 check (separate Compact pack, not Q8 GGUF):**
  `strata launch --model-path` **refuses the Unsloth Q8 GGUF** (exit 5;
  `.strata` packs only). Strata's own **Compact** pack (35.53 GiB,
  requantized) + Vision on CPU ran on the same RTX 4090: correctness gate
  **5/5**, decode **90.13 tok/s** mean (3 x 1,024; **3.54x** the llama.cpp Q8
  mean, cross-pack only), six-problem **6/6** at `low`/`high` but **5/6** at
  `max` (`D=1060`), tools **2/2**, vision **4/4**. Default-reserve sweep passed
  **4K/32K/64K** (actual prompts 2,053/30,127/60,259; filled decode
  91.5/90.5/49.9 tok/s), but stalled at 128K: leaving only ~300–350 MiB free
  VRAM collapsed H2D expert staging (28,672/120,444 tokens after 384 s;
  PCIe Gen4 x16 throughout). **Headroom fix works:** fresh 262,144-context
  servers with `NCX_RESERVE_GIB=3.0` passed **128K** (120,444 prompt,
  prefill **3,625.8 tok/s**, filled decode **72.5 tok/s**, 3-depth needle
  all pass) and with `=4.0` passed **256K** (240,844 prompt, **2,744.4
  tok/s**, decode **67.5 tok/s**, all pass). 512K/1M and Ultra untested.
  Full detail: [docs/engines/strata-0.2.36.md](docs/engines/strata-0.2.36.md).
- **DMTP-5 MTP + OpenCode follow-up (same day):** the 1.00 GiB DMTP-5 shard
  was downloaded and SHA-256 verified. On the 128K `--mtp on --set
  NCX_RESERVE_GIB=3.0` server (POOL 5,184, 36%; delta 1.070 GiB), eval
  **5/5** passed with **greedy** identity **152.9 tok/s**, **314 drafted /
  183 accepted (58.3%)**; temp 1.0 requests got **0 drafts** (80.0-83.2
  tok/s decode). The 128K sweep passed all 3 needle depths: 120,445 prompt
  (91.89%), prefill **3,572.9 tok/s**, TTFT **34.063 s**, filled decode
  **77.1 tok/s** (`draft_n=0`), warm **112.1 tok/s** (282/175 drafts), VRAM
  peak 22,548 / min free 1,591 MiB; eval+sweep drafts **435/712 (61.1%)**.
  256K `--mtp on` + reserve 4.0 fell to 33% hot experts and logged
  `speculative decode off`. A later **256K MTP-on reserve-3.0** full sweep
  (single run, 10:43:26) **passed**: 240,845 prompt (91.88%), prefill
  **2,962.0 tok/s**, TTFT **81.766 s**, filled decode **71.1 tok/s**
  (`draft_n=0`), warm greedy **113.0 tok/s**, MTP drafts **441/249
  (56.5%)**, 3-depth all pass — but peak VRAM **23,657 / min free 482 MiB**
  (vs 1,041 MiB at MTP-off reserve 4.0). Because that margin is tight,
  256K default stays `--mtp off` + reserve 4.0; 256K MTP-on is an
  experimental greedy option. OpenCode entries were added and smoke-tested for
  `strata-nemochonk/nemochonk-compact-128k` (+ `#greedy`),
  `strata-nemochonk/nemochonk-compact-256k` (recommended for default
  temp 1.0) and `llamacpp-nemochonk/nemochonk-q8kxl-32k` (Q8 reference);
  `opencode debug config`, `opencode models` and `opencode reload` passed,
  and all servers were stopped afterwards. Details:
  [docs/engines/strata-0.2.36.md](docs/engines/strata-0.2.36.md).

Deep dives: **[docs/full-audit.md](docs/full-audit.md)** (full report) ·
**[docs/engines/llama-cpp.md](docs/engines/llama-cpp.md)** (engine flags, load
evidence, memory analysis) ·
**[docs/engines/strata-0.2.44-gsq-rco.md](docs/engines/strata-0.2.44-gsq-rco.md)**
(latest: Strata 0.2.44 + official GSQ-RCO-IQ3_S GGUF, 64K/128K/256K sweep) ·
**[docs/engines/strata-0.2.36.md](docs/engines/strata-0.2.36.md)** (earlier
Strata compatibility check and Compact pack results) ·
**[docs/engines/comparison-matrix.md](docs/engines/comparison-matrix.md)**
(local vs upstream matrix) ·
**[patches/README.md](patches/README.md)** (provenance/patch index).

## What "8-bit UD-Q8_K_XL" means

Unsloth's upstream model card calls `UD-Q8_K_XL` a **lossless reference
conversion** of the original checkpoint, not a uniform 8-bit quantization of
every tensor:

- **MXFP4 experts are kept unchanged** (Mistral's native expert precision);
  the remaining non-expert tensors are stored in **BF16**. This is why the
  "8-bit" build is 58.02 GB rather than ~95 GB.
- `UD-Q4_K_XL` also keeps the MXFP4 experts but stores the rest in `Q8_0`
  (53.38 GB upstream). Upstream's own KLD table reports Q4 top-1 **98.28%**
  (KLD 0.0016), Q3 **96.28%** (0.0081) and Q2 **91.27%** (0.0512) versus
  `UD-Q8_K_XL` as reference (KLD 0); those are upstream claims not re-measured
  here.
- Upstream size/RAM guidance: **58 GB download, 64 GB+ memory** for text;
  `mmproj-BF16.gguf` (3.38 GB) for vision; optional MTP head separately.
- Local file layout measured from the GGUF metadata: 56 MXFP4 expert tensors
  (~47.9 GB) plus ~10.1 GB BF16/F32 non-expert tensors; 40 blocks, 512 routed
  experts (top-10) + shared expert, 1,048,576 trained context, vocab 262,144;
  **no MTP tensors inside the `UD-Q8_K_XL` shards**.

## 30-Second Copy-Paste Quickstart

### 1. Download the model and projector

Pinned Hugging Face revision: **`230bd63684ec5070de38c6feecec8ce2767de429`**.
Model card: <https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF>.

| Component | Size | Bytes | SHA-256 | Needed for |
|---|---:|---:|---|---|
| `UD-Q8_K_XL/...-00001-of-00002.gguf` | 46.53 GiB (49.96 GB) | 49,963,182,176 | `6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392` | Required (shard 1 + split metadata) |
| `UD-Q8_K_XL/...-00002-of-00002.gguf` | 7.51 GiB (8.06 GB) | 8,061,577,568 | `9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26` | Required (shard 2) |
| `mmproj-BF16.gguf` | 3.14 GiB (3.38 GB) | 3,375,479,264 | `6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b` | Vision (optional for text-only) |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 3.53 GB | 3,530,492,736 | `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce` | Optional MTP drafter; **not downloaded/tested** |

```powershell
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF `
  --revision 230bd63684ec5070de38c6feecec8ce2767de429 `
  --include "UD-Q8_K_XL/*" "mmproj-BF16.gguf" `
  --local-dir C:\path\to\NemoChonk-Nano-95B-A7B-Preview-GGUF
```

Text-only minimum is two shards (54.04 GiB). The full text+vision set is
57.18 GiB. Keep model weights outside the repository (gitignored).

### 2. Portable config

Copy [`scripts/config.example.json`](scripts/config.example.json) to
`scripts/config.local.json` (gitignored) and set `llama_server_bin`,
`llama_bin_dir`, `models_dir`, `model_file`, `mmproj_file`, `default_port`
(default **18096**) and `alias`. Resolution order in all helper scripts is
**CLI parameter > environment variable > `scripts/config.local.json` >
actionable error**.

### 3. Launch llama-server

Requires a llama.cpp build with NemoChonk support (b13559 or newer; upstream
PR #35028 merged 2026-12-17). Prebuilt test binary: official
`llama-b13559-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip`.

```powershell
cd <REPO_DIR>
.\scripts\start_nemochonk.ps1 -Label nemochonk-q8kxl-ctx32768          # dry run
.\scripts\start_nemochonk.ps1 -Label nemochonk-q8kxl-ctx32768 -Run     # start
.\scripts\stop_nemochonk.ps1 -Label nemochonk-q8kxl-ctx32768           # stop
```

Equivalent raw command (32K context, routed experts kept in CPU RAM, all
non-expert weights + mmproj on the RTX 4090):

```powershell
$LlamaDir = 'C:\path\to\llama-b13559'
$ModelDir = 'C:\path\to\NemoChonk-Nano-95B-A7B-Preview-GGUF'
$Model = "$ModelDir\UD-Q8_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf"
& "$LlamaDir\llama-server.exe" `
  --model $Model `
  --mmproj "$ModelDir\mmproj-BF16.gguf" `
  --alias nemochonk-nano-95b-a7b-ud-q8_k_xl `
  --host 127.0.0.1 --port 18096 --ctx-size 32768 `
  --n-gpu-layers 99 --n-cpu-moe 999 --fit off --load-mode auto `
  --threads 16 --threads-batch 16 --batch-size 2048 --ubatch-size 512 `
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 0 `
  --parallel 1 --no-context-shift --jinja --reasoning-format auto `
  --reasoning-effort high --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 `
  --seed 42 --metrics
```

The helper refuses a busy port, waits for `/health` 200, `/v1/models` and VRAM
>= 8,000 MiB, and writes `logs\<label>.pid`, `logs\<label>-launch.json`,
`logs\<label>-stdout.log` and `logs\<label>-stderr.log`.

### 4. Client settings (OpenAI-compatible)

- Base URL: **`http://127.0.0.1:18096/v1`**; model alias
  **`nemochonk-nano-95b-a7b-ud-q8_k_xl`**.
- Upstream recommended sampling (all reasoning efforts): **`temperature=1.0`,
  `top_p=1.0`, `min_p=0.005`** (top-k disabled / 0 in the local calls).
- Reasoning effort: pass
  `"chat_template_kwargs": {"reasoning_effort": "low" | "high" | "max"}` per
  request; template default is `high`. `low` is fastest, `max` deepest.
- Tool calling and image input are supported by the chat template; local
  probes are listed below. Trained context is 1,048,576 tokens, but only the
  tiers actually measured here are claimed.

### 5. OpenCode one-file launcher

The single-file helper [`nemochonk.ps1`](nemochonk.ps1) starts/stops the
right server, checks readiness and pinned-RAM fallback, and prints the
matching OpenCode model:

```powershell
.\nemochonk.ps1              # interactive menu (1 = gsq recommended)
.\nemochonk.ps1 gsq          # recommended: Strata 0.2.44 GSQ-RCO-IQ3_S 256K, MTP on, reserve 4.0
opencode                     # then pick strata-nemochonk/nemochonk-gsq-rco-iq3s-256k
.\nemochonk.ps1 256k         # earlier: Strata 0.2.36 Compact 256K, MTP off
opencode                     # then pick strata-nemochonk/nemochonk-compact-256k
.\nemochonk.ps1 256k-mtp     # earlier: Strata 0.2.36 Compact 256K + DMTP-5, MTP on (tight VRAM)
opencode                     # then pick strata-nemochonk/nemochonk-compact-256k-mtp
.\nemochonk.ps1 ask "Reply with exactly: OK"
.\nemochonk.ps1 ask "Use MTP at 256K" -Mode 256k-mtp
.\nemochonk.ps1 ask "Explain this error" -Mode gsq -Variant low
.\nemochonk.ps1 status
.\nemochonk.ps1 stop
```

OpenCode is wired through the local model router on `:18095` (provider
`strata-nemochonk`, baseURL `http://127.0.0.1:18095/v1`): picking
**`strata-nemochonk/nemochonk-gsq-rco-iq3s-256k`** auto-switches the backend
with router option 23 (`choose-model.bat 23`) to `nemochonk.ps1 gsq`.
Base body is `reasoning_effort: high`; variants are `off`, `low`, `high`,
`max`, `greedy`. DMTP-5 drafts work at default temperature 1.0 (no greedy
needed; local smoke `OK`, exit 0 for base and `#low`; validation backup
`opencode.jsonc.bak-before-nemochonk-gsq-rco-20261229`).

Other profiles/options:

- `.\nemochonk.ps1 gsq` - **recommended NemoChonk quality profile:** Strata
  0.2.44 official **GSQ-RCO-IQ3_S** (3.25 bpw, 37.22 GiB), 256K, DMTP-5 MTP
  on, reserve 4.0 GiB (min free 1,007 MiB at 256K), vision CPU. Maps to
  `strata-nemochonk/nemochonk-gsq-rco-iq3s-256k`.
- `.\nemochonk.ps1 256k-mtp` - Strata 0.2.36 Compact 256K + DMTP-5 MTP on,
  reserve 3.0; **tight VRAM** (measured min free 482 MiB at 240K prompt,
  accepted risk). Maps to dedicated OpenCode model
  **`strata-nemochonk/nemochonk-compact-256k-mtp`**, whose base body is
  greedy (`reasoning_effort: low` + `temperature: 0`) and whose variants
  (`off/low/high/max/greedy`) all keep `temperature: 0`.
  `ask -Mode 256k-mtp` defaults to `#greedy`;
  `.\nemochonk.ps1 256k-mtp; opencode` then pick
  `strata-nemochonk/nemochonk-compact-256k-mtp` (no variant needed for MTP;
  default base is greedy).
- `.\nemochonk.ps1 128k` - Strata 0.2.36 Compact 128K + DMTP-5; use
  `.\nemochonk.ps1 ask "..." -Mode 128k -Variant greedy` (or pick
  `strata-nemochonk/nemochonk-compact-128k#greedy`) for MTP drafts.
- `.\nemochonk.ps1 q8` - llama.cpp `UD-Q8_K_XL` 32K reference/eval (slow).
- `.\nemochonk.ps1 logs [gsq|256k|256k-mtp|128k|q8] [-Lines 30]` and
  `.\nemochonk.ps1 ask "prompt" [-Mode auto|gsq|256k|256k-mtp|128k|q8] [-Variant ...]`;
  add `-DryRun` to print the commands without starting anything.
- Only one server may run on `:18096`; the launcher refuses a mismatched/busy
  profile and stops an engine that fell back to pageable/PACK instead of
  using it.

### 6. Repo helper scripts

| Script | Purpose |
|---|---|
| [`nemochonk.ps1`](nemochonk.ps1) | One-file OpenCode launcher: interactive menu plus `gsq`/`256k`/`256k-mtp`/`128k`/`q8`/`stop`/`status`/`logs`/`ask`, readiness checks and matching OpenCode model hint |
| [`scripts/start_nemochonk.ps1`](scripts/start_nemochonk.ps1) / [`stop_nemochonk.ps1`](scripts/stop_nemochonk.ps1) | Portable launch/stop with PID, launch JSON, logs, readiness and port/VRAM checks |
| [`scripts/run_cross_engine_eval.py`](scripts/run_cross_engine_eval.py) | Stdlib correctness gate: identity, `17x23=391`, strict JSON, `is_prime` 6/6, 3 x decode baseline |
| [`scripts/run_context_sweep.py`](scripts/run_context_sweep.py) | Stdlib calibrated 90-95% fill context sweep: 3-depth multi-needle, filled-context decode, warm-prefix append |
| [`scripts/nemochonk_probes.py`](scripts/nemochonk_probes.py) | Model-specific probes: identity/six-problem at low/high/max, OpenAI tool calling, PNG vision QA |
| [`scripts/make_vision_asset.py`](scripts/make_vision_asset.py) | Regenerates `assets/vision-test.png` (Pillow required) |
| [`scripts/sample-resources.ps1`](scripts/sample-resources.ps1) | Samples GPU VRAM and host RAM/working set during a run; stops on a sentinel file and writes CSV + summary JSON |

## Measured results

**Baseline live server:** llama.cpp b13559, `--ctx-size 32768`, `q8_0` K/V,
`--n-gpu-layers 99 --n-cpu-moe 999 --fit off --load-mode auto`, BF16
`mmproj` on GPU, `--cache-ram 0`, 16 threads, batch 2048 / ubatch 512.
Routed MXFP4 experts were in host RAM (47,232 MiB CPU-mapped buffers);
non-expert weights were in the CUDA0 model buffer (8,086.37 MiB). Raw:
[`results/nemochonk-2026-12/llamacpp/`](results/nemochonk-2026-12/llamacpp/).

- **Load:** ready in **33.99 s** (log timer); **VRAM 14,966 MiB used / 9,173
  MiB free** (includes desktop). A verbose 262,144-context restart loaded in
  27.99 s with **VRAM 16,736 / 7,403 MiB** (KV buffers 1,088.01 + 272.00 MiB,
  plus compute buffers) — see [docs/engines/llama-cpp.md](docs/engines/llama-cpp.md).
- **Correctness gate (`scripts/run_cross_engine_eval.py`, all 5 checks pass,
  reasoning effort `low`, temp 1.0 / top_p 1.0 / top_k 0 / min_p 0.005,
  seed 42, max_tokens 1024, `cache_prompt:false`, `cache_n=0`):**

| Cell | Prompt / completion | TTFT / prefill | Decode | Wall | Result |
|---|---:|---|---:|---:|---|
| Identity (temp 0) | 30 / 667 | 1.140 s; 27.37 tok/s | 22.17 tok/s | 31.140 s | `"I’m an AI assistant, but I don’t have reliable information about my specific model name or developer."` (gate pass: non-empty, no token leak) |
| `17 x 23` | 33 / 21 | 2.188 s; 15.59 tok/s | 11.63 tok/s | 3.828 s | `391` ✓ |
| Strict JSON | 82 / 245 | 14.125 s; 5.83 tok/s | 17.55 tok/s | 27.969 s | Valid 3-object array, exact keys ✓ |
| `is_prime` code | 52 / 210 | 5.656 s; 9.29 tok/s | 18.56 tok/s | 16.875 s | Local tests **6/6** ✓ |
| Decode 1 | 56 / 1,024 | 5.015 s; 11.31 tok/s | **23.81 tok/s** | 47.922 s | `finish_reason=length` |
| Decode 2 | 57 / 1,024 | 1.812 s; 32.58 tok/s | **26.13 tok/s** | 40.906 s | `finish_reason=length` |
| Decode 3 | 58 / 1,024 | 1.687 s; 35.71 tok/s | **26.36 tok/s** | 40.453 s | `finish_reason=length` |

  Mean baseline decode **25.43 tok/s** (range 23.81–26.36, sample SD 1.41;
  capped 1,024-token generations with unique nonces). Completion tokens
  include reasoning (llama.cpp returned it separately in
  `reasoning_content`; usage did not report `reasoning_tokens`). Raw:
  [`cross-engine-eval-llamacpp-20261221-062358.json`](results/nemochonk-2026-12/llamacpp/cross-engine-eval-llamacpp-20261221-062358.json).
- **Warm-up / page-cache caveat:** the first cold 256-token generation after
  load decoded at **9.71 tok/s** (prefill 3.03 tok/s, wall 36.15 s) while
  experts paged in; a short follow-up reached 22.24 tok/s. Short prompt prefill
  is slow in general (5.8–35.7 tok/s for 52–82 tokens; 14.1 s TTFT on the
  JSON probe) because a small batch touches CPU-resident experts across many
  layers. See the context sweep for longer prompts.
- **Memory caveat:** unrelated `kiri-win.exe --background` held ~54 GiB; system
  free physical RAM fell to ~8.7 GiB after warm-up and as low as ~0.5–1.3 GiB
  later (AvailableMBytes ~490–500 MiB) while llama-server working set was
  ~50.9 GiB. Everything passed, but this is not a clean-RAM benchmark.

## Context sweep

Calibrated sweep (`scripts/run_context_sweep.py`, `--tiers 4096 32768`,
reasoning effort `low`, `/tokenize` calibration) ran on the verbose
262,144-context server; raw:
[`context-sweep-20261221-063419.json`](results/nemochonk-2026-12/llamacpp/context-sweep/context-sweep-20261221-063419.json)
(+ `.md`). All executed tiers passed the 3-depth multi-needle
(10%/50%/90%) JSON check.

| Context tier | Actual prompt tokens / fill | Cold prefill (tok/s, TTFT) | Filled-context decode | Warm prefix + ~1K append | VRAM peak / min free | 3-depth needle |
|---|---|---|---|---|---|---|
| **4K** | 2,054 / **50.15%** (reserve-clamped target 2,048; `/tokenize` 2,039) | **14.84 tok/s**, TTFT 138.453 s (wall 144.563 s; cold page-in) | **21.39 tok/s** (256 completion, `length`; `cache_n=2050`, TTFT 1.109 s) | +877 tokens, TTFT **8.172 s** (108.52 tok/s), decode 25.12 tok/s, `WARM_ACK` true | 16,769 / 7,370 MiB | **all PASS** (128 completion, `stop`) |
| **32K** | 30,160 / **92.04%** (target 30,146; `/tokenize` 30,145) | **178.37 tok/s**, TTFT **169.188 s** (wall 173.563 s) | **25.58 tok/s** (213 completion, `stop`; `cache_n=30156`, TTFT 0.625 s) | +861 tokens, TTFT **5.484 s** (160.74 tok/s), decode 26.15 tok/s, `WARM_ACK` true | 16,769 / 7,370 MiB | **all PASS** (117 completion, `stop`) |
| **64K** | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) |
| **128K** | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) |
| **256K/262K** | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) |

- Sweep total duration 374.69 s; resource sampler (112 samples, 2 s):
  peak GPU 16,769 MiB, llama process VRAM 15,642.8 MiB, working set
  52,052.1 MiB, private 17,775.1 MiB; minimum free physical RAM 1,631.4 MiB,
  peak system RAM used 129,132.5 MiB (126.1 GiB); peak power 132.27 W, 43 °C.
  Raw: `sweep-resources-ctx262k.csv` / `-summary.json`.
- **Cold vs cached prompt:** 4K was the first large prompt after restart; its
  2,054 tokens paged ~46 GiB of expert data into RAM at 12–15 tok/s (TTFT
  138.5 s). Once cached, 32K prefill ran at 178.37 tok/s and warm append
  prefilled 861 tokens at 160.74 tok/s. Do not quote the cold 4K number as
  steady-state prefill.
- **Why 64K–256K are TBD:** at ~178 tok/s cached prefill, a single 256K
  prompt alone is ~26 min (plus decode/warm phases and any cold page-in); with
  the 1,200 s per-request timeout and RAM pressure, the long tiers were left
  explicitly unmeasured rather than partially reported or fabricated. The
  1,048,576 trained context was never attempted. Full notes:
  [docs/full-audit.md §9](docs/full-audit.md).

## Model-specific probes

`scripts/nemochonk_probes.py` ran on the same 32,768-context server
(`probes-llamacpp-20261221-062732.json`; follow-up
`probes-llamacpp-max4096-20261221.json`). Raw evidence is linked in
[docs/full-audit.md §8](docs/full-audit.md).

| Probe | Effort | Prompt / completion | Wall | Result |
|---|---|---:|---:|---|
| Identity | low | 30 / 667 | 25.844 s | `"I’m an AI assistant, but I don’t have reliable information about my specific model name or developer."` |
| Identity | max | 30 / 408 | 16.218 s | `"I’m an AI assistant developed by Mistral, with no specific model name provided."` |
| Six-problem suite | low | 250 / 631 | 30.735 s | **6/6** exact JSON `{"A":401,"B":4,"C":269,"D":385,"E":115,"F":89}` |
| Six-problem suite | high | 248 / 1,473 | 58.578 s | **6/6** exact JSON |
| Six-problem suite | max (cap 4096) | 248 / 2,424 | 92.954 s | **6/6** exact JSON (a 2,048-token cap truncated `max` mid-reasoning) |
| Tool calling (2 tools) | low | 201 / 67 | 6.594 s | **2/2** — `get_weather(Tokyo,celsius)`, `read_file(README.md)`; finish `tool_calls` |
| Synthetic PNG vision QA | low | 817 / 45 | 10.812 s | **4/4** — `48217`, red circle, blue square, green triangle |

- Reasoning effort trades wall time/tokens for no change on this six-problem
  suite: `low` 30.7 s / 631 tokens, `high` 58.6 s / 1,473, `max` 93.0 s /
  2,424. Decode stayed 25–27 tok/s across arms; prompt processing was 44–101
  tok/s for ~250-token prompts.
- Tool calling worked in one turn with exact arguments; vision worked via the
  BF16 mmproj on CUDA0 (817 prompt tokens, 9.234 s TTFT), despite a warmup
  warning about an unsupported CUDA `IM2COL` projector op.

## Latest Strata 0.2.44 GSQ-RCO GGUF check (IQ3_S, 2026-12-29)

Follow-up **2026-12-29** on the same RTX 4090 24 GB + 128 GB machine:
**Strata v0.2.44** (Control build **0.1.96**, `strata-nemochonk` **0.1.96**,
CUDA 13) with the official **ISTA-DASLab
`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`** revision
`e91443894077fb5c48c426c242fe05e277bf9137`. Raw evidence in
[`results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`](results/nemochonk-2026-12/strata-0.2.44-gsq-rco/),
full detail in
[docs/engines/strata-0.2.44-gsq-rco.md](docs/engines/strata-0.2.44-gsq-rco.md).

- **Build choice:** **`GSQ-RCO-IQ3_S`** (3.25 bpw, Smartest GGUF, 99.9% base
  task-average recovery upstream) over IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS; it is
  the largest/highest-quality official build and fits the 24 GB + 128 GB
  hybrid placement. File: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`,
  **39,965,122,144 bytes (37.22 GiB)**, SHA-256
  `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`
  (matches HF LFS; verified independently). Strata reused the existing
  `DMTP5.strata` and `Vision.strata` companions.
- **Strata 0.2.44 still refuses the Unsloth Q8 GGUF:** `strata scan` reads
  the Q8_K_XL shards (`complete`, `custom=true`, `can_start=false`), and
  `launch --model-path ... --plan` exits 5 (*"Unsupported community NemoChonk
  GGUF file ... runs ISTA-DASLab's official GSQ-RCO GGUFs ... and Strata's
  .strata packs"*).
- **Default-reserve server (256K configured, `--mtp on`, `--vision cpu`, port
  18096):** load **19.0 s**; `PLAN ... experts 16.27 (pool 6462) = 22.90 GiB
  of 23.28 GiB`; **6,367 hot slots** (14.85 GiB VRAM), pinned RAM 33.16 GiB,
  `reserve 0.375 GiB`; `DMTP-5 loaded` (delta 1.057 GiB), speculative decode
  on (44% experts in VRAM, 83% expected hit mass); `nvidia-smi` 23,428 used /
  711 free MiB. `/v1/models` id `nemochonk-gsq-rco-iq3_s`.
  - **Eval 5/5 passed** (`low`, top-level, temp 1.0): decode **107.0 / 107.8
    / 114.0 tok/s (mean 109.6, SD 3.83)**, walls 14.297 / 14.656 / 13.875 s;
    identity uncertain/no token leak; `17x23=391`; strict JSON valid; `is_prime`
    6/6; DMTP-5 drafted at T=1.0 (eval totals 3,730 / 1,590 = 42.6%).
  - **Probes:** six-problem **6/6 `low`**, **5/6 `high`** (E=155 vs 115, JSON
    valid, `stop`), **6/6 `max`**; tool **2/2**; CPU vision **4/4** (817
    prompt / 57 completion, wall 16.578 s).
  - **Default reserve stalled at 64K:** first sweep request 60,292 tokens
    stuck at 17,203 tokens after ~1,600 s (10.94 tok/s mean; VRAM 23,921 used /
    218 free MiB; `pp-pool` borrowed 2.32 GiB/1,072 slots; `[pp-pool] + 64
    staging slots`). Aborted/not completed; evidence
    `engine/server-gsq-rco-iq3_s-256k-default-64k-stall.txt`,
    `metrics-...-default-64k-stall.json`, `gpu-stall-snapshot-20261229.txt`.
- **Reserve fix + calibrated sweep:** fresh server with
  `--set NCX_RESERVE_GIB=4.0` (`reserve 4.000 GiB`, **5,134 hot slots** /
  12.00 GiB VRAM, READY 19.34 GiB, load 30.2 s, 20,743 used / 3,396 free
  MiB), `/tokenize` calibration, 3-depth needles all pass:

| Tier | Actual prompt / fill | Cold prefill & TTFT | Filled decode | Warm +~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---|---:|---|---:|---|
| **64K** | 60,195 / 91.85% | **3,978.0 tok/s**; 15.391 s | 107.0 tok/s | 1.515 s (120.4 tok/s) | 21,319 / 2,820 MiB | **all PASS** |
| **128K** | 120,146 / 91.66% | **3,783.3 tok/s**; 32.031 s | 113.3 tok/s | 1.250 s (137.7 tok/s) | 21,961 / 2,178 MiB | **all PASS** |
| **256K/262K** | 240,707 / 91.82% | **2,861.7 tok/s**; 84.531 s | 120.9 tok/s | 2.922 s (122.3 tok/s) | **23,132 / 1,007 MiB** | **all PASS** |

- **Comparison caveats:** reserve-4.0 sweep metrics 1,685 drafts offered /
  1,082 accepted (64.2%); sampler peak 23,227 MiB. Upstream 0.2.44 RTX 4090
  IQ3_S 64K claims (prefill 3,951, plain decode 161.7, T=1.0 chat 212.0,
  T=0 drafted 209.0) are not local proof: local prefill matched, but local
  T=1.0 decode was ~107-110 tok/s (not reproduced); cross-quant comparisons
  with 0.2.36 Compact (90.13 mean) and llama.cpp Q8 (25.43 mean) are
  indicative only. Eval/probes used the default-reserve server; the sweep
  used the reserve-4.0 relaunch; 4K/32K tiers, 512K/1M, other GSQ-RCO quants
  and GPU vision were not run. Sibling Muse `llama-server` on :18097 was
  stopped for the test and restored afterwards; Strata was stopped at the end
  (ports 18096-18099 free; idle 1,478 MiB used / 22,661 MiB free; RAM 36,315
  used / 94,449 MiB free at 09:56:07 +07:00).

## Latest Strata 0.2.36 check (separate Compact pack)

Follow-up 2026-12-21: tested in an isolated install at `D:\Strata0236`
(**Strata v0.2.36**, terminal build **0.1.87**, `strata-nemochonk` **0.1.88**
Windows CUDA 13) on the same RTX 4090 + 128 GB machine; raw evidence in
[`results/nemochonk-2026-12/strata-0.2.36/`](results/nemochonk-2026-12/strata-0.2.36/),
full detail in [docs/engines/strata-0.2.36.md](docs/engines/strata-0.2.36.md).

- **Q8 GGUF is still rejected:** `strata scan` reads the two Unsloth
  `UD-Q8_K_XL` shards (`arch=nemochonk`, quant 38, complete), but
  `strata launch --model-path ... --plan` exits 5: *"NemoChonk GGUF files are
  not supported by the shipped NemoChonk engine (strata-nemochonk reads
  Strata's .strata packs only)."* Strata runs only its own packs: **Compact**
  (35.53 GiB, downloaded/tested), **Ultra** (47.22 GiB, not tested),
  **Vision** (1.62 GiB, used on CPU) and optional **DMTP-5** (1.00 GiB,
  downloaded, SHA-256 verified and tested in the MTP follow-up below).
- **Compact is a requantized Strata pack, not `UD-Q8_K_XL`:** the numbers
  below are cross-pack/cross-engine indicative only, not a controlled A/B.
- **32,768-context server (`--vision cpu`, `--parallel 1`, API key `local`,
  port 18096):** ready in **17.2 s** (engine log), **23,535 MiB VRAM used /
  604 MiB free**, pinned RAM 30.48 GiB, 6,738 hot expert slots; `/v1/models`
  id `nemochonk-compact`; metrics `drafting=off`, `mtp=0` (this 32K run is
  MTP off; not a DMTP-5 test).
  - **Correctness gate 5/5 passed** at `low`: identity response (uncertain,
    no token leak), `17x23=391`, strict JSON 3-object array, `is_prime` 6/6,
    3 x decode (`cache_n=0`).
  - **Decode 3 x 1,024 tokens: 90.6 / 89.7 / 90.1 tok/s (mean 90.13, sample
    SD 0.45)**, walls 11.578 / 11.657 / 11.656 s, all `length`. That is
    **3.54x** the llama.cpp Q8 mean (25.43 tok/s), **cross-pack only**.
  - **Probes:** six-problem **6/6 at `low` and `high`, 5/6 at `max`**
    (`D=1060` instead of `385`, valid JSON, `stop`); tool calling **2/2**;
    synthetic PNG vision **4/4** on CPU (`48217`, circle/square/triangle;
    12.719 s wall, 12.047 s TTFT). `all_available_gates_passed=false` only
    because of the `max` 5/6 arm.
- **Calibrated sweep on a fresh 262,144-context server** (no `/tokenize`, so
  usage-fallback calibration; JSON contains the 4K/32K/64K rows):

| Tier | Actual prompt / fill | Cold prefill & TTFT | Filled decode | Warm +~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---|---:|---|---:|---|
| **4K** | 2,053 / 50.12% (reserve-clamped; 2 attempts) | 3,696.4 tok/s; 0.609 s | 91.5 tok/s | 0.719 s | 23,500 / 639 MiB | **all PASS** |
| **32K** | 30,127 / 91.94% (2 attempts) | 4,753.7 tok/s; 6.516 s | 90.5 tok/s | 0.687 s | 23,772 / 367 MiB | **all PASS** |
| **64K** | 60,259 / 91.95% (2 attempts) | 363.4 tok/s; 166.297 s | 49.9 tok/s | 9.969 s | 23,867 / 272 MiB | **all PASS** |
| **128K** | TBD in default-reserve run (stopped; see headroom fix below) | — | — | — | — | TBD (Not Completed) |
| **256K/262K** | TBD in default-reserve run (see headroom fix below) | — | — | — | — | TBD (Not Completed) |

- **Headroom fix (fresh 262,144-context servers, same sweep protocol):** a
  default-reserve `--context 128k` re-test left only **296–349 MiB free** and
  stalled at **28,672/120,444 tokens** after 384 s (live mean **83.65 tok/s**;
  engine `pp-pool` **0.29 GiB/s**, 50,597 copies; PCIe **Gen4 x16** for all
  186 reading samples; power 108.5–125.7 W). Raising engine reserve via
  `--set NCX_RESERVE_GIB=3.0` / `4.0` fixed long prefills; both rows accepted
  on attempt 1 and passed all 3-depth needle facts:

| Tier | Reserve | Actual prompt / fill | Cold prefill & TTFT | Filled decode | Warm +~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---:|---|---:|---|---:|---|
| **128K** | `NCX_RESERVE_GIB=3.0` | 120,444 / 91.89% | **3,625.8 tok/s**; 33.547 s | 72.5 tok/s | 1.125 s (91.0 tok/s) | 22,858 / 1,281 MiB | **all PASS** |
| **256K/262K** | `NCX_RESERVE_GIB=4.0` | 240,844 / 91.87% | **2,744.4 tok/s**; 88.250 s | 67.5 tok/s | 3.281 s (81.5 tok/s) | 23,098 / 1,041 MiB | **all PASS** |

- **DMTP-5 MTP follow-up:** added the 1,075,544,064-byte DMTP-5 shard
  (SHA-256
  `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`)
  and launched a fresh 128K server with
  `--mtp on --set NCX_RESERVE_GIB=3.0`: POOL 5,184 (36%), `DMTP-5 loaded:
  512/512 experts ... total delta 1095.6 MiB (1.070 GiB)`, READY 19.99 GiB,
  `nvidia-smi` 21,186 used / 2,953 free MiB, metrics `mtp=1`. Eval 5/5
  passed; greedy identity **152.9 tok/s** with **314 drafted / 183 accepted
  (58.3%)**, while temp 1.0 probes/decode stayed **80.0-83.2 tok/s** with
  `draft_n=0`. The MTP 128K sweep (one run) passed all 3 needle depths:
  120,445 prompt (91.89%), prefill **3,572.9 tok/s** / TTFT **34.063 s**,
  filled decode **77.1 tok/s** (`draft_n=0`), warm decode **112.1 tok/s**
  (282/175 drafts), VRAM peak 22,548 / min free 1,591 MiB; eval+sweep
  metrics 435/712 drafts accepted (61.1%). 256K `--mtp on` + reserve 4.0
  loaded DMTP-5 but only 33% hot experts and logged `speculative decode
  off`; two earlier 256K MTP-on reserve-3.0 attempts hit pinned-RAM failure
  and are unmeasured. A later fresh **256K MTP-on reserve-3.0 full sweep
  (10:43:26)** succeeded: POOL 5,184 (36%), READY 19.96 GiB (pinned RAM
  30.48 GiB), 240,845 prompt (91.88%), prefill **2,962.0 tok/s / TTFT
  81.766 s**, filled decode **71.1 tok/s** (`draft_n=0`), warm greedy
  **113.0 tok/s** (323 completion, 313/173 drafts), cold drafts 128/76,
  metrics 441/249 accepted (56.5%), 3-depth all pass. Peak VRAM **23,657 /
  min free 482 MiB** (tight; 1,041 MiB at MTP-off reserve 4.0). Default
  256K stays `--mtp off` + reserve 4.0; the MTP-on reserve-3.0 run is now
  available as launcher profile **`256k-mtp`** (accepted 482 MiB margin
  risk). OpenCode 256K model gained a `greedy` variant; live
  `.\nemochonk.ps1 ask "Reply with exactly: OK" -Mode 256k-mtp` auto-started
  the server (initial model `nemochonk-compact-256k#greedy`), returned `OK`
  exit 0 in 74.3 s, and metrics showed **28 drafted / 18 accepted** (64.3%);
  stopped afterwards. The model mapping was then upgraded to dedicated
  `strata-nemochonk/nemochonk-compact-256k-mtp` (base greedy + temp 0; all
  variants keep temp 0). Re-validation against an already-running 256k-mtp
  server (started 11:57:16, **left running**): direct new model with no
  variant returned `OK` exit 0 in 12.1 s with **32 drafted / 20 accepted**
  on the 24,370-token main request (decode 109.8 tok/s); launcher
  `ask -Mode 256k-mtp` used `...-256k-mtp#greedy`, returned `OK` exit 0 in
  19.7 s with **28 / 19 drafts** (decode 89.1 tok/s). Early OpenCode smoke
  hit engine `0xC0000409` (`ucrtbase.dll`) during peak machine commit
  pressure; a clean relaunch passed (see full report).
- **OpenCode entries (validated; latest 256k-mtp re-check reused a server
  started 11:57 and left it running):**
  `strata-nemochonk/nemochonk-compact-128k` (128K MTP-on, variants incl.
  `greedy` temp 0; default/#off/#greedy returned OK),
  `strata-nemochonk/nemochonk-compact-256k` (recommended OpenCode default
  temp 1.0; 256K `--mtp off` + reserve 4.0, default/#off OK; `greedy`
  allowed but no MTP drafts without DMTP-5),
  **`strata-nemochonk/nemochonk-compact-256k-mtp`** (dedicated for launcher
  `256k-mtp`; base greedy/temp 0; variants `off/low/high/max/greedy` all
  temp 0; live OK, drafts 32/20 direct and 28/19 via launcher) and
  `llamacpp-nemochonk/nemochonk-q8kxl-32k` (Q8 32K reference; default/#max
  OK, ~24 tok/s decode, ~155-159 tok/s prefill on 19K-token prompt).
  **One-file launcher:** `.\nemochonk.ps1` (menu) with `gsq` (recommended
  since 2026-12-29: Strata 0.2.44 GSQ-RCO-IQ3_S 256K, MTP on, reserve 4.0;
  maps to OpenCode `strata-nemochonk/nemochonk-gsq-rco-iq3s-256k` via router
  option 23), `256k` (earlier Compact 0.2.36 default), `256k-mtp` (maps to
  `nemochonk-compact-256k-mtp`), `128k`, `q8`, `stop`, `status`,
  `logs [profile]`, and `ask "prompt" [-Mode ...] [-Variant ...]`; it checks
  readiness/pinned-RAM fallback and prints the matching OpenCode model.
  Smoke-tested with 256k/256k-mtp/128k/q8 start, status, logs, ask, and stop;
  0.2.44 `gsq` OpenCode base and `#low` smokes both returned `OK` exit 0.
- **Long-prompt cliff and caveats:** default reserve allowed only 272–350 MiB
  free VRAM at 64K/128K. 64K attempt 1 (56,937 tokens) was fast (TTFT
  18.219 s; `pp-pool` PCIe 10.29 GiB/s), attempt 2 (60,259 tokens) slowed to
  166.297 s TTFT (1.18 GiB/s); the default 128K re-test stalled at
  28,672/120,444 tokens after 384 s (0.29 GiB/s; `--context 128k` alone did
  not change the expert pool because elastic KV is automatic on ≤24.5 GiB
  cards). With reserve 3.0, a same `--context 128k` diagnostic completed
  120,445 tokens in 31.766 s (**3,814.6 tok/s**, min free 1,265 MiB, PCIe
  Gen4 x16, power up to 252 W). Reserve shrinks the hot pool (6,732 →
  5,862/5,387 slots; 47% → 41%/38%); tier/settings differ so filled decode
  at 128K/256K (72.5/67.5) is not a single-variable comparison with 32K
  (90.5). `--kv q8_0` is ignored for `.strata` packs (engine stayed
  `kv=bf16`); `--restart`/relaunch ~3 s after stop failed pinned-RAM
  allocation (`resource already mapped`, fell back to pageable/PACK; recorded
  and not measured) — wait until `strata-nemochonk.exe` exits. Vision ran on
  CPU; DMTP-5 was tested later (see the MTP follow-up above); Ultra not
  tested; 512K/1M untested.
  Server stopped at the end (ports 18096–18099 free; latest idle snapshot
  1,358 MiB used / 22,781 MiB free; RAM 40,914 MiB used / 89,850 MiB free).

## Key Gotchas & limitations

- **"8-bit" is a lossless mixed-precision conversion, not uniform 8-bit.**
  `UD-Q8_K_XL` keeps native **MXFP4 experts** (56 tensors, ~44.6 GiB) and
  stores the rest in **BF16**; total 58.02 GB. Upstream KLD "lossless" and
  Q2/Q3/Q4 ranking claims were not re-measured.
- **24 GB cannot hold it on GPU.** The working split is `--n-gpu-layers 99
  --n-cpu-moe 999`: 47,232 MiB CPU-mapped model buffers (host RAM) + 8,086.37
  MiB CUDA0 model weights + BF16 mmproj. GPU headroom is healthy (9,173 MiB
  free at 32K; 7,403 MiB free at 262K), but host RAM/page-cache is the
  bottleneck.
- **Human RAM competition matters:** unrelated Kiri used ~54 GiB; free
  physical RAM dipped to ~0.5–1.3 GiB (AvailableMBytes ~490–500 MiB) while
  Windows trimmed Kiri to ~44 GiB. The 4K cold prefill took **138.5 s**
  (14.84 tok/s) because expert pages were paged in from NVMe; cached prompt
  batches ran 160–178 tok/s (178.37 tok/s cold 32K prefill; 160.74 tok/s warm append). Do not treat the cold 4K number as steady-state
  prefill, or the warm decode as cold-start latency.
- **`--load-mode auto` warns:** CPU tensor overrides with mmap are slower than
  `--load-mode none`; pinned `none` was not tested (would need ~46 GiB host
  allocation and risks pagefile/RAM pressure with Kiri).
- **Short prompt prefill is slow** (5.8–35.7 tok/s for 52–82 prompt tokens,
  up to 14.1 s TTFT on the JSON probe); use the cached 32K/4K sweep rows and
  do not benchmark only a tiny prompt.
- **Context scope (llama.cpp Q8):** 32,768 configured and calibrated 4K + 32K
  rows measured; **64K / 128K / 256K and 1M are untested (`TBD (Not Run)`)** —
  cached prefill ~160–178 tok/s makes a 256K prompt ~23–26 min alone, and cold
  pages add minutes. No llama.cpp long-context claim above 32K is made. Strata
  0.2.36 Compact has its own sweeps in
  [docs/engines/strata-0.2.36.md](docs/engines/strata-0.2.36.md): default
  reserve passed 4K/32K/64K and stalled at 128K; with `NCX_RESERVE_GIB=3.0`
  (128K) / `4.0` (256K), both 128K and 256K passed; 512K/1M untested. Strata
  0.2.44 GSQ-RCO-IQ3_S passed the canonical **64K/128K/256K** tiers after the
  same reserve fix (`NCX_RESERVE_GIB=4.0` on a fresh 256K-context server);
  default reserve stalled at 64K. 4K/32K and 512K/1M were not run in the
  0.2.44 follow-up.
- **Strata 0.2.44 accept/reject split (latest):** Strata 0.2.44
  (`strata-nemochonk` **0.1.96**) **runs the official ISTA-DASLab GSQ-RCO
  GGUFs** (IQ3_S live-tested; also `.strata` packs), but **still refuses the
  Unsloth `UD-Q8_K_XL` community GGUF** (`strata launch --model-path ... --plan`
  exits 5; `scan-q8kxl-strata-0.2.44.*`, `launch-plan-q8kxl-strata-0.2.44.txt`).
  The earlier Strata 0.2.36 (`strata-nemochonk` 0.1.88) refused all NemoChonk
  GGUFs (exit 5; `.strata` packs only) and was tested with a separate 35.53
  GiB Compact requantization — **not** a quant-only A/B with llama.cpp Q8.
  Long-context rows needed extra VRAM reserve in both Strata versions
  (`NCX_RESERVE_GIB=3.0` for 128K, `4.0` for 256K; default reserve left
  ~218–300 MiB free and collapsed/stalled). In 0.2.36 DMTP-5 drafted only at
  greedy; in 0.2.44 it drafts at T=1.0 (local eval 42.6% accepted; sweep
  64.2%). Ultra, other GSQ-RCO quants, 512K/1M and `NCX_KV_TYPE` were not
  validated.
- **Reasoning effort:** six-problem **6/6** at `low`, `high`, and `max` with
  enough output budget; completion tokens grow 631 → 1,473 → 2,424
  (30.7 → 58.6 → 93.0 s). A 2,048-token cap truncated `max` mid-reasoning, so
  leave headroom (`>=4096` for six-problem at max). Identity is weak at low
  effort and says "developed by Mistral" at max.
- **Not tested:** llama.cpp MTP/speculative decoding (separate MTP head not
  downloaded; Strata Compact DMTP-5 was tested at 128K and 256K, with
  greedy-only drafts and a tight 482 MiB free minimum on the single 256K
  MTP-on reserve-3.0 sweep; default 256K stays MTP off), Unsloth llama.cpp
  fork/Desktop, Mistral/vLLM, Basalt, Strata Ultra, video, real screenshots,
  multi-turn tool flows, concurrent requests (`--parallel 1`), and
  quant/engine A/Bs. OpenCode validation was smoke only (single `OK`-style
  replies at default/#off/#max/#greedy for Compact and base/#low for the
  0.2.44 GSQ-RCO entry; not a coding-agent benchmark).
  Unsloth's 172 tok/s RTX 5090 and 301/301 template-parity claims are
  upstream, not local.
- **Vision warning:** mmproj warmup reports unsupported CUDA `IM2COL` f32 and
  warns projector performance is suboptimal; synthetic PNG QA still passed
  4/4 (10.812 s). Image tokens default to a 2,116 cap (model supports 3,025).
- **Single samples:** probe arms and one six-problem suite are not general
  quality proof; six-problem 6/6 is a smoke check. Model weights are under
  the Mistral 5 Ecosystem Open-Weight License (not redistributed here).

## Reproducibility & exact test machine state

- **Date:** 2026-12-21 (local time). **OS:** Windows 11; i9-13900K 24C/32T;
  127.7 GiB visible RAM in 4 x 32 GB Corsair CMK64GX5M2B5200C40 running at
  **4000 MT/s** (not 5200); RTX 4090 24,564 MiB, driver **616.92**; idle VRAM
  before load **1,132 MiB used / 23,007 MiB free** (includes desktop).
- **RAM caveat:** unrelated `kiri-win.exe --background` held ~54 GiB working
  set during testing; system available RAM before load was only **~39 GiB**.
  It was left running (not killed); page-cache/RAM figures include this
  pressure and are not directly comparable to a clean 128 GB machine.
- **Model provenance:** `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` revision
  `230bd63684ec5070de38c6feecec8ce2767de429`; SHA-256 hashes of both shards
  and `mmproj-BF16.gguf` were verified against Hugging Face LFS OIDs after
  download (table above).
- **Engine provenance:** official llama.cpp **b13559** (`1.2.0-dev`, commit
  `6a72ead81`, Clang 22.1.8, Windows x86_64 CUDA 12.4 release);
  `llama-b13559-bin-win-cuda-12.4-x64.zip` SHA-256
  `c17e364dd0e6c81c05fb2216486a383db5f53b65eb650224225b43cec9383439`;
  `cudart-llama-bin-win-cuda-12.4-x64.zip` SHA-256
  `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`.
  No patches; stock upstream release.
- **Artifacts:** raw JSON, Markdown summaries, copied launch configs and
  server/engine logs are under
  [`results/nemochonk-2026-12/llamacpp/`](results/nemochonk-2026-12/llamacpp/)
  and [`results/nemochonk-2026-12/strata-0.2.36/`](results/nemochonk-2026-12/strata-0.2.36/).
  `logs/` and `scripts/config.local.json` are gitignored and never committed.
- **Strata provenance:** isolated **Strata v0.2.36** install at `D:\Strata0236`
  (terminal build 0.1.87; `strata-nemochonk` 0.1.88 CUDA 13; model packs under
  `D:\Strata0236\data\models\nemochonk\`). The original 0.1.83 terminal was
  left in place; shared component/launch files were written under
  `C:\Users\MSI\AppData\Local\Strata\`. Raw evidence includes the Q8 refusal
  (`launch-q8kxl-refusal.*`), launch configs, engine logs as `.txt`, eval,
  probes, the default-reserve 4K/32K/64K sweep, the stalled default-reserve
  128K diagnostic, and the reserve-adjusted 128K (`NCX_RESERVE_GIB=3.0`) /
  256K (`4.0`) sweep rows plus diagnostics.
- **Strata 0.2.44 GSQ-RCO follow-up provenance (2026-12-29):** signed-feed
  update moved Control 0.1.89 -> **0.1.96**, `strata-nemochonk` 0.1.88 ->
  **0.1.96** and shared Qwen4 0.1.89 -> 0.1.94 (old versions kept). Model
  `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` rev
  `e91443894077fb5c48c426c242fe05e277bf9137`, `GSQ-RCO-IQ3_S` 39,965,122,144
  bytes, SHA-256 `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`,
  at `D:\Strata0236\data\models\nemochonk\`. Default-reserve launch, eval,
  probes, 64K stall evidence, reserve-4.0 relaunch and 64K/128K/256K sweep
  raw files: `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`.
- **Server state at end of audit:** No LLM server left running (both
  llama.cpp and Strata stopped). All ports 18096/18097/18098/18099 are free;
  latest idle snapshot (2026-12-21 09:07:52, after reserve follow-up):
  VRAM **1,358 MiB used / 22,781 MiB free**; RAM **40,914 MiB used /
  89,850 MiB free**. Follow-up end state (09:56:30, after MTP/OpenCode
  smokes): ports 18096-18099 free, no `strata-nemochonk`/`strata-vision`/
  `serve.server`/`llama-server.exe` processes; VRAM **1,235 MiB used /
  22,904 MiB free**; RAM **35.3 GiB used / 92.4 GiB free**
  (`results/nemochonk-2026-12/opencode-smoke/machine-state-20261221-opencode-end.txt`).
  Unrelated Kiri and the `:8080` WSL app were left running; no
  Muse/Qwen4/DeepSeek server was running at audit start, so none was
  restored.
- **2026-12-29 Strata 0.2.44 end state:** Strata server stopped; ports
  18096-18099 free; no `strata-nemochonk`/`strata-vision`/`llama-server`
  processes at 09:56:07 +07:00; idle VRAM **1,478 MiB used / 22,661 MiB
  free**; RAM **36,315 MiB used / 94,449 MiB free**
  (`results/nemochonk-2026-12/strata-0.2.44-gsq-rco/machine-state-20261229-after-stop.txt`).
  A sibling Muse `muse-chat-q4-32k` `llama-server.exe` that was running on
  :18097 at task start was stopped to free the single GPU and then restored
  with the sibling launcher (READY, 18,399 MiB VRAM); Kiri and the `:8080`
  WSL app stayed running.

## Related audit repositories

All four audits run on the same RTX 4090 24 GB + 128 GB machine and share the
context standard:

| Repository | Focus / when to use |
|---|---|
| [`muse-glimmer-1.5-30b-rtx4090-audit`](https://github.com/adeism/muse-glimmer-1.5-30b-rtx4090-audit) | Multimodal image/video 30B audit: Q4/Q5 llama.cpp baseline, Q4-DFlash, Basalt-RTX40 NVFP4. Pick Muse for image/video input or highest local NVFP4/structured speed on this GPU. |
| [`qwen4-35b-a3b-rtx4090-audit`](https://github.com/adeism/qwen4-35b-a3b-rtx4090-audit) | Daily 262K-context coding/agent driver: Swift IQ3_S + MTP on Strata 0.1.83; 262,144 default context. Pick Qwen4/Swift for routine long-context agent work. |
| [`deepseek-v4.1-flash-1214-rtx4090-audit`](https://github.com/adeism/deepseek-v4.1-flash-1214-rtx4090-audit) | Memory-bound large-model feasibility: Strata-only context <=32K; official ISTA-DAS-Coder 20.93 tok/s mean or patched Strata 5.97 tok/s mean. Feasibility/quality work, not a daily driver. |
| **This repository** (`mistral-5-nano-nemochonk-95b-rtx4090-audit`) | Mistral 5 Nano / NemoChonk Nano 95B-A7B Preview: 8-bit `UD-Q8_K_XL` lossless conversion (MXFP4 experts + BF16 rest), 95.2B total / 6.7B active, 1M-context multimodal MoE on llama.cpp with CPU expert offload. Latest **Strata 0.2.44 + official GSQ-RCO-IQ3_S GGUF** (2026-12-29): eval 5/5, decode 109.6 tok/s mean, probes low 6/6 / high 5/6 / max 6/6, tools 2/2, vision 4/4; default reserve stalled at 64K and `NCX_RESERVE_GIB=4.0` passed 64K/128K/256K (prefill 3,978.0/3,783.3/2,861.7 tok/s). Earlier Strata 0.2.36 refused all NemoChonk GGUFs and was tested with its own Compact `.strata` pack (128K/256K passed with extra reserve; DMTP-5 greedy-only then). Pick it to evaluate this model family, 8-bit MoE CPU+GPU offload on 24 GB, or Strata GSQ-RCO/Compact feasibility. |

Only one of these servers can own the GPU/ports at a time: this audit uses
`:18096`; Muse/DeepSeek use `:18097`, Basalt `:18098`, Qwen4/Strata `:18099`.
Stop one before starting another.

## Repository Map

| Path | Contents |
|---|---|
| [`docs/`](docs/) | [full-audit.md](docs/full-audit.md) (complete report) |
| [`docs/engines/`](docs/engines/) | [llama-cpp.md](docs/engines/llama-cpp.md), [strata-0.2.44-gsq-rco.md](docs/engines/strata-0.2.44-gsq-rco.md), [strata-0.2.36.md](docs/engines/strata-0.2.36.md), [comparison-matrix.md](docs/engines/comparison-matrix.md) |
| [`patches/`](patches/) | [README.md](patches/README.md) - upstream provenance and patch index (no local patches) |
| [`nemochonk.ps1`](nemochonk.ps1) | One-file OpenCode launcher: menu plus `gsq`/`256k`/`128k`/`q8` start, `stop`, `status`, `logs`, `ask` with options |
| [`scripts/`](scripts/) | launch/stop helpers, portable config, eval/sweep/probe clients, vision asset generator |
| [`assets/`](assets/) | `vision-test.png` deterministic QA image |
| [`results/nemochonk-2026-12/`](results/nemochonk-2026-12/) | llama.cpp, Strata 0.2.36 and Strata 0.2.44 GSQ-RCO raw JSON/Markdown, copied configs/logs as `.txt`, default-reserve sweeps/stall diagnostics, reserve-adjusted 128K/256K follow-ups, 0.2.44 64K/128K/256K reserve-4.0 sweep, DMTP-5 MTP eval/sweep, OpenCode smoke logs/metrics, provenance |
| [`LICENSE`](LICENSE) | MIT for scripts/patches; CC BY 4.0 for reports/measurement data |

## License

- **MIT** for scripts, launcher files and patches (see [LICENSE](LICENSE)).
- **CC BY 4.0** for reports, documentation and measurement data.
- Model weights and third-party engine binaries are **not redistributed**;
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` and the Unsloth GGUF are under
  the **Mistral 5 Ecosystem Open-Weight License** (see the upstream model
  card). Review that license before commercial or high-revenue MaaS use.
