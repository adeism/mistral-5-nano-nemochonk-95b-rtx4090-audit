# Mistral 5 Nano Preview (NemoChonk Nano 95B-A7B) — UD-Q8_K_XL 8-bit audit on one RTX 4090 + 128 GB RAM

**Report date:** 2026-12-21 (local).
**Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview`, converted by Unsloth as
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, revision
`230bd63684ec5070de38c6feecec8ce2767de429`, quant **`UD-Q8_K_XL`**.
**Engine:** upstream `llama.cpp` **b13559** (`1.2.0-dev`, commit `6a72ead81`,
Clang 22.1.8, Windows x86_64 CUDA 12.4 release), no local patches.
**Hardware:** RTX 4090 24 GB (driver 616.92), i9-13900K 24C/32T, 128 GB DDR5
(4 x 32 GB running at 4000 MT/s), Windows 11 Pro Education build 26300.
**Raw evidence:** `results/nemochonk-2026-12/llamacpp/`.

> Every number below is a local measurement unless the row/sentence is
> explicitly labelled **upstream**. Upstream figures are from the Unsloth
> model card/guide and were not treated as local proof. Unmeasured items are
> marked `TBD (Not Run)`.

## 1. Executive summary

**Verdict:** Mistral 5 Nano Preview (`NemoChonk-Nano-95B-A7B-Preview`) in the
Unsloth **`UD-Q8_K_XL`** 8-bit conversion **loads and runs correctly on one
RTX 4090 24 GB + 128 GB DDR5** with upstream **llama.cpp b13559**. The build
is a **lossless mixed-precision conversion** (MXFP4 expert tensors kept,
non-expert weights BF16), not an all-tensor 8-bit quant. The working split is
`--n-gpu-layers 99 --n-cpu-moe 999 --fit off`: llama.cpp reports 41/41 layers
offloaded with CPU tensor overrides putting **47,232 MiB (46.125 GiB)** in
CPU-mapped model buffers and **8,086.37 MiB** in the CUDA0 model buffer, plus
**3,219.09 MiB** mmproj on CUDA0. Ready in **28–34 s**; VRAM headroom was
**14,966 used / 9,173 free MiB** at 32K and **16,736 / 7,403 MiB** at 262,144
configured context.

- **Correctness gate:** all 5 checks passed at `reasoning_effort=low`
  (`cache_n=0`, temp 1.0, top_p 1.0, top_k 0, min_p 0.005, seed 42, max 1024):
  identity content non-empty/no special-token leak (observed `"I’m an AI
  assistant, but I don’t have reliable information about my specific model
  name or developer."`), `17x23=391`, strict JSON exact keys, `is_prime` local
  **6/6**, and 3 x decode. Baseline decode **23.81 / 26.13 / 26.36 tok/s**
  (mean **25.43**, 3 x 1,024 tokens, all `length`); first cold 256-token
  request was 9.71 tok/s while pages faulted in.
- **Capabilities:** six-problem reasoning **6/6** at `low` (631 completion,
  30.735 s), `high` (1,473, 58.578 s), `max` (2,424, 92.954 s with 4,096 cap;
  a 2,048 cap truncated mid-reasoning, not a wrong answer); tool calling
  **2/2** (6.594 s, finish `tool_calls`); synthetic PNG vision **4/4**
  (10.812 s). Identity at max: `"I’m an AI assistant developed by Mistral,
  with no specific model name provided."`
- **Calibrated context sweep:** **4K and 32K passed the 3-depth multi-needle
  gate** at actual prompts **2,054** (50.15%, reserve-clamped) and **30,160**
  (92.04%) tokens. 4K was cold-page-bound: prefill 14.84 tok/s, TTFT 138.453 s
  (filled decode 21.39, warm +877 TTFT 8.172 s). 32K: prefill **178.37 tok/s**
  (TTFT 169.188 s), filled decode **25.58 tok/s**, warm append +861 TTFT
  **5.484 s** (prefill 160.74 tok/s); VRAM peak/min free **16,769 / 7,370
  MiB**. **64K / 128K / 256K and 1M were not run (`TBD (Not Run)`)**.
- **Key caveat:** unrelated `kiri-win.exe --background` held ~54 GiB; free
  physical RAM dipped to ~8.7 GiB, then ~1.3 GiB, then ~0.5 GiB
  (`AvailableMBytes` 490–500 MiB) while Windows trimmed Kiri to ~44 GiB and
  llama-server working set reached ~50.9 GiB. The bottleneck is host
  RAM/page-cache bandwidth (plus cold NVMe page-in), not GPU compute.
  llama.cpp MTP, other engines, upstream KLD "lossless" verification, the
  Unsloth fork 301/301 template-parity claim and 172 tok/s RTX 5090 claim were
  not tested or reproduced (Strata DMTP-5 is covered in §11).

**Bottom line:** a valid, reproducible 8-bit NemoChonk testbed on a 24 GB RTX
4090 + 128 GB RAM, with good warm decode (~25 tok/s) and passing smoke/tool/
vision/short-context checks, but heavy host-RAM reliance, slow cold/short
prompt prefill, and unvalidated long-context (>32K) performance. For daily
262K coding work the sibling Qwen4/Swift stack remains faster on this PC.

**Latest Strata follow-up (2026-12-21):** Strata **0.2.36**
(`strata-nemochonk` **0.1.88**) **rejects this Unsloth `UD-Q8_K_XL` GGUF**
(`strata launch --model-path` exits 5; the shipped engine reads `.strata`
packs only). It was tested instead with Strata's own requantized **Compact**
pack (35.53 GiB) + Vision on CPU: eval **5/5**, decode **90.13 tok/s** mean
(3 x 1,024; cross-pack 3.54x, **not** a controlled A/B), six-problem
**6/6** at low/high and **5/6** at max, tools **2/2**, vision **4/4**;
calibrated sweep **4K/32K/64K pass** (actual prompts 2,053/30,127/60,259;
filled decode 91.5/90.5/49.9 tok/s); default-reserve 128K stalled (28,672 of
120,444 tokens after 384 s, engine 0.29 GiB/s, only 296–349 MiB free; PCIe
Gen4 x16 throughout) and 256K was not completed. **Headroom fix:** fresh
262,144-context servers with `--set NCX_RESERVE_GIB=3.0` (128K) and `4.0`
(256K) passed both tiers on attempt 1 with all 3-depth needle facts:
**128K** 120,444 prompt, prefill **3,625.8 tok/s**, filled decode 72.5 tok/s;
**256K** 240,844 prompt, prefill **2,744.4 tok/s**, filled decode 67.5 tok/s.
`--context 128k` alone did not fix it; 512K/1M and Ultra remain untested.
**DMTP-5 follow-up:** 128K `--mtp on --set NCX_RESERVE_GIB=3.0` loaded the
1.070 GiB drafter; eval 5/5 (greedy identity 152.9 tok/s, 314 drafts / 183
accepted; temp 1.0 requests got 0 drafts) and the 128K sweep passed all 3
needle depths (120,445 prompt, prefill 3,572.9 tok/s, TTFT 34.063 s, filled
decode 77.1, warm 112.1 tok/s; 435/712 drafts accepted across eval+sweep).
256K `--mtp on` fell to 33% hot experts at reserve 4.0 and logged
`speculative decode off`. A later fresh 256K MTP-on reserve-3.0 full sweep
(single run, 10:43:26) passed: 240,845 prompt (91.88%), prefill 2,962.0
tok/s, TTFT 81.766 s, filled decode 71.1, warm greedy 113.0 tok/s, 441/249
drafts (56.5%), 3-depth all pass, peak VRAM 23,657 / min free 482 MiB.
Because that headroom is tight, default 256K stays `--mtp off` + reserve
4.0; the reserve-3.0 MTP-on run is an experimental greedy option. OpenCode
entries were added and validated for Strata Compact 128K/256K and llama.cpp
Q8 32K (all servers stopped). See §11 and
[engines/strata-0.2.36.md](engines/strata-0.2.36.md); raw evidence under
`results/nemochonk-2026-12/strata-0.2.36/` and
`results/nemochonk-2026-12/opencode-smoke/`.

**Latest Strata follow-up (2026-12-29, Strata 0.2.44 + official GSQ-RCO
GGUF):** Strata **0.2.44** (`strata-nemochonk` **0.1.96**, Control
**0.1.96**) added support for the official
**ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF** builds while
still refusing the Unsloth `UD-Q8_K_XL` GGUF (exit 5; see §11.1). Selected
**`GSQ-RCO-IQ3_S`** (3.25 bpw, 37.22 GiB, upstream 99.9% base quality
recovery; revision `e91443894077`; SHA-256
`39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`). Default
reserve (256K configured): load 19.0 s, 6,367 hot slots, pinned RAM 33.16
GiB, 23,428 used / 711 free MiB; eval **5/5**, decode **107.0 / 107.8 /
114.0 tok/s (mean 109.6)**, DMTP-5 drafted at T=1.0 (eval 42.6% accepted);
probes six-problem **6/6 low, 5/6 high (E=155), 6/6 max**, tool **2/2**, CPU
vision **4/4**. **Default reserve stalled at 64K** (17,203/60,292 tokens
after ~1,600 s, ~218 MiB free VRAM); fresh **`NCX_RESERVE_GIB=4.0`** server
(pool 5,134, READY 19.34 GiB) passed **64K/128K/256K** with all 3-depth
needle facts: actual prompts 60,195 / 120,146 / 240,707; cold prefill
**3,978.0 / 3,783.3 / 2,861.7 tok/s** (TTFT 15.391 / 32.031 / 84.531 s);
filled decode **107.0 / 113.3 / 120.9 tok/s**; warm TTFT **1.515 / 1.250 /
2.922 s**; VRAM peak/min free 23,132 / 1,007 MiB at 256K. Upstream RTX 4090
IQ3_S 64K T=1.0 chat 212.0 tok/s was **not reproduced** (local ~107-110);
prefill matched (3,978 vs upstream 3,951). Full report:
[engines/strata-0.2.44-gsq-rco.md](engines/strata-0.2.44-gsq-rco.md); raw
evidence: `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`.

## 2. Upstream model and the "8-bit" `UD-Q8_K_XL` quant

Upstream specifications (model card/guide, not re-verified beyond GGUF
metadata):

| Property | Upstream value |
|---|---|
| Total parameters | 95.2B |
| Active parameters | 6.7B (MoE, 512 routed experts top-10 + shared expert) |
| Context window | 1,048,576 tokens |
| Native expert precision | MXFP4 |
| Modalities | Text + image input, text output |
| Reasoning effort | `low` / `high` (default) / `max` |
| Sampling | `temperature=1.0`, `top_p=1.0`, `min_p=0.005` |
| License | Mistral 5 Ecosystem Open-Weight License |
| Published hardware target | 1x H100/H200 (FP8) reference; guide mentions 64 GB+ memory for Q8 text |

Local GGUF metadata (parsed from the downloaded shards):

- Architecture `nemochonk`; `block_count=40`; `embedding_length=3072`;
  `expert_count=512`; `expert_used_count=10`; `expert_shared_count=1`;
  `context_length=1048576`; `vocab_size=262144`; tokenizer `tekken-num3`.
- Two shards, `split.count=2`, `split.tensors.count=1048`; `UD-Q8_K_XL` keeps
  **MXFP4 routed experts** (56 MXFP4 tensors, ~47.9 GB) and stores non-expert
  weights in **BF16** (~8.0 GB) plus small F32 tensors (~0.14 GB), with ~2.0 GB
  additional non-expert tensors in shard 1. It is **not** an all-tensor 8-bit
  quant. No MTP tensors are present in the two shards.
- Upstream describes `UD-Q8_K_XL` as a **lossless** conversion of the original
  checkpoint (KLD 0 reference). Upstream's KLD comparison table reports
  `UD-Q4_K_XL` 98.28% top-1 / KLD 0.0016, `UD-Q3_K_XL` 96.28% / 0.0081 and
  `UD-Q2_K_XL` 91.27% / 0.0512; these quality scores were **not re-measured
  locally**.

Downloaded files (all verified against Hugging Face LFS OIDs):

| File | Bytes | GiB | SHA-256 |
|---|---:|---:|---|
| `UD-Q8_K_XL/...-00001-of-00002.gguf` | 49,963,182,176 | 46.53 | `6ec65a7884ab65aa334d30bdfd8f918a779ee9d35745221f1950abf883701392` |
| `UD-Q8_K_XL/...-00002-of-00002.gguf` | 8,061,577,568 | 7.51 | `9186494fce5b6b12c1dd8a3dfc8ce05d28cc10bd8b6d5e82c95be21d1b286c26` |
| `mmproj-BF16.gguf` | 3,375,479,264 | 3.14 | `6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b` |
| **Text + vision total** | **61,400,239,008** | **57.18** | — |

## 3. Machine state and caveats

- **GPU:** NVIDIA GeForce RTX 4090, 24,564 MiB reported, driver 616.92, PCIe
  Gen 4 x16. Idle before load: **1,132 MiB used / 23,007 MiB free** (includes
  desktop; no display-setting change made).
- **CPU/RAM:** i9-13900K 24C/32T; 4 x 32 GB Corsair CMK64GX5M2B5200C40 running
  at **4000 MT/s** (not the 5200 audit baseline). 130,764 MiB visible
  (127.7 GiB).
- **RAM caveat:** unrelated `kiri-win.exe --background` (PID 22092) held
  **54.3 GiB working set**; before load, system had **~36.6–37.5 GiB free**
  physical RAM (91.1 GiB used). It was left running per safety rules. The
  model's ~47.9 GB CPU expert set therefore does not fit comfortably in free
  RAM alongside the background app; page-cache/mmap behaviour and speed are
  affected by this state and are not a clean 128 GB benchmark.
- **Pagefile:** `C:\pagefile.sys` allocated 59,127 MiB, current usage 4,179
  MiB, peak 45,566 MiB at pre-load snapshot.
- **Disk:** D: NVMe SSD; 98.4 GiB free before download, 41.2 GiB expected after
  ~57.2 GiB model set (verify in provenance).
- **Other audit servers:** none running on 18096/18097/18098/18099 at pre-load
  snapshot (ports free). No Muse/Qwen4/DeepSeek server was running at audit
  start and none was started/restored by this audit; this audit only ran the
  new NemoChonk server on 18096.

## 4. Engine setup and launch

Exact launch helper: `scripts/start_nemochonk.ps1 -Label
nemochonk-q8kxl-ctx32768 -Run`. Launch config:
`results/nemochonk-2026-12/llamacpp/launch-nemochonk-q8kxl-ctx32768.json`
(copy of `logs/...-launch.json`), server/engine logs copied to the same
results folder.

Key flags: `--ctx-size 32768 --n-gpu-layers 99 --n-cpu-moe 999 --fit off
--load-mode auto --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
--cache-ram 0 --parallel 1 --no-context-shift --jinja --reasoning-format auto
--reasoning-effort high --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005
--seed 42 --metrics --mmproj <mmproj-BF16.gguf>`. Routed experts stay in CPU
memory; non-expert weights and the BF16 vision projector go to the GPU. See
[engines/llama-cpp.md](engines/llama-cpp.md) for the full flag rationale.

## 5. Load behavior, placement and memory

- **Launch/load:** process started 2026-12-21 06:22:01 local; llama.cpp logged
  `model loaded` and `listening on http://localhost:18096` at **33.99 s**
  (server log timer); the helper then reported READY:`pid=66480`, model alias
  `nemochonk-nano-95b-a7b-ud-q8_k_xl`, **VRAM used 14,966 MiB / free 9,173 MiB**
  (desktop included). This is a fast load (58 GB set over NVMe + mmap) because
  routed experts are mmap'd, not copied into anonymous RAM.
- **Placement evidence:** `--n-gpu-layers 99 --n-cpu-moe 999 --fit off
  --load-mode auto` loaded both split shards (log shows shard-1 path;
  `split.count=2` metadata) + `mmproj-BF16.gguf` (`loaded multimodal model`).
  llama.cpp warned: `tensor overrides to CPU are used with mmap enabled -
  consider using --load-mode none for better performance`. At default
  verbosity 3 the log does not print per-buffer sizes; an `-lv 4` restart
  evidence run is recorded in [engines/llama-cpp.md](engines/llama-cpp.md).
- **Runtime `/props`:** `modalities: {vision: true, video: true, audio: false}`;
  `chat_template_caps` reports `supports_tools`, `supports_parallel_tool_calls`,
  `supports_typed_content`, `supports_preserve_reasoning`,
  `supports_reasoning_effort`, reasoning levels `['low','high','max']` and
  rejected `['minimal','medium','xhigh']`; `default_generation_settings.n_ctx
  = 32768`.
- **Warnings to keep:** (1) `image max tokens is capped to 2116 by default, the
  model supports up to 3025`; (2) mmproj warmup reports unsupported CUDA ops
  `IM2COL: type = f32, ne = [8192 46 46 1]` and says the mmproj graph
  performance will be suboptimal; (3) reasoning preservation is enabled by
  default (`chat template supports preserving reasoning`).
- **Runtime memory observed:** after warm requests GPU stayed **14,992 MiB
  used / 9,147 MiB free** (delta ~26 MiB vs READY); system RAM rose from
  **93,296 MiB used / 37,468 MiB free** before load to as low as **8.7 GiB
  free / 119.0 GiB used** during the first long generation (page cache +
  working sets, with unrelated Kiri already holding 54.3 GiB). Later free RAM
  recovered to ~15.2 GiB during requests. Full peak/end sampling is in the
  results JSON and §10.
- **Verbose placement run (`-lv 4`, 262,144-context server, label
  `nemochonk-q8kxl-ctx262144-v4`):** ready in **27.99 s**; **VRAM 16,736 MiB
  used / 7,403 MiB free**. llama.cpp logs `offloaded 41/41 layers to GPU`,
  CPU-mapped model buffers **45,696.00 + 1,536.00 MiB**, CUDA0 model buffer
  **8,086.37 MiB**, CUDA0 KV buffers **1,088.01 + 272.00 MiB** (indexer),
  RS buffer 54.19 MiB, CUDA0 compute buffer 1,634.01 MiB, CUDA_Host compute
  286.02 MiB, mmproj model 3,219.09 MiB on CUDA0 with 812.55 MiB compute and
  25.32 MiB output. Raw excerpt:
  `results/nemochonk-2026-12/llamacpp/load-evidence-verbose-ctx262144.txt`.
  See [engines/llama-cpp.md](engines/llama-cpp.md) for all buffer lines.

## 6. Correctness gate (baseline eval)

`scripts/run_cross_engine_eval.py --engine llamacpp --reasoning-effort low
--effort-style chat-template --temperature 1.0 --top-p 1.0 --top-k 0 --min-p
0.005` completed with **`all_checks_passed=true`**. Raw:
`results/nemochonk-2026-12/llamacpp/cross-engine-eval-llamacpp-20261221-062358.json`.
Identity used temperature 0.0; probes/decode used 1.0; seed 42; max_tokens
1024; cache_prompt false; all requests returned `cache_n=0`.

| Cell | Prompt / completion tokens | TTFT / prefill | Decode | Wall | Result |
|---|---:|---|---:|---:|---|
| Identity (`low`, temp 0) | 30 / 667 (finish `stop`; reasoning_content 3,058 chars) | TTFT 1.140 s; 27.37 tok/s | 22.17 tok/s | 31.140 s | Pass (content non-empty, no special-token leak) — observed `"I’m an AI assistant, but I don’t have reliable information about my specific model name or developer."` |
| `17 x 23` (`low`, temp 1) | 33 / 21 (reasoning 55 chars) | TTFT 2.188 s; 15.59 tok/s | 11.63 tok/s | 3.828 s | Pass — content `391` |
| Strict JSON (`low`, temp 1) | 82 / 245 (reasoning 451 chars) | TTFT 14.125 s; 5.83 tok/s | 17.55 tok/s | 27.969 s | Pass — valid 3-object array with exact keys (`Tokyo/Japan/14.0/Asia/Tokyo`, `Lima/Peru/11.0/America/Lima`, `Cairo/Egypt/10.0/Africa/Cairo`) |
| `is_prime` code (`low`, temp 1) | 52 / 210 (reasoning 485 chars) | TTFT 5.656 s; 9.29 tok/s | 18.56 tok/s | 16.875 s | Pass — local execution 6/6 (1, 2, 17, 21, 97, 100) |
| Decode 1 (temp 1, max 1024) | 56 / 1024 (finish `length`; reasoning 3,678 chars, content 1,331 chars) | TTFT 5.015 s; 11.31 tok/s | **23.81 tok/s** | 47.922 s | Pass |
| Decode 2 (temp 1, max 1024) | 57 / 1024 (finish `length`; reasoning 4,096 chars, content 695 chars) | TTFT 1.812 s; 32.58 tok/s | **26.13 tok/s** | 40.906 s | Pass |
| Decode 3 (temp 1, max 1024) | 58 / 1024 (finish `length`; reasoning 4,258 chars, content 372 chars) | TTFT 1.687 s; 35.71 tok/s | **26.36 tok/s** | 40.453 s | Pass |

Notes:

- `usage` did not populate `completion_tokens_details.reasoning_tokens` or a
  `reasoning_tokens` field (JSON null); llama.cpp did return the reasoning
  trace separately in `message.reasoning_content` / stream deltas, and the
  client recorded its character length. **Reasoning tokens are included in the
  reported `completion_tokens` and decode tok/s.**
- **Identity caveat:** unlike upstream's named model identity, at `low` effort
  this checkpoint answered that it did not have reliable information about its
  own model name or developer. The gate only checks a non-empty response
  without special-token/template leakage, so it passed; this is recorded as an
  observed behaviour, not a failure of the checkpoint.
- Short prompts had unusually slow prefill (5.8–35.7 tok/s for 30–82 prompt
  tokens) because a tiny batch touches routed experts across the CPU-resident
  MoE layers; see the context sweep for longer prompts.

## 7. Throughput and decode measurements

Baseline decode was measured as **3 runs x 1,024 output tokens** with a unique
6-byte nonce per run and `cache_prompt:false`, temperature 1.0, top_p 1.0,
top_k 0, min_p 0.005, seed 42, reasoning effort `low`. All three hit
`finish_reason=length` (the 1,024-token cap), so these are capped-generation
throughput cells, not early-stop prose lengths.

| Run | Nonce | Prompt tokens | Completion tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Wall (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `bbbbb7594d41` | 56 | 1,024 | 5.015 | 11.31 | 23.81 | 47.922 |
| 2 | `eb71cd253a1e` | 57 | 1,024 | 1.812 | 32.58 | 26.13 | 40.906 |
| 3 | `987ac0d83c94` | 58 | 1,024 | 1.687 | 35.71 | 26.36 | 40.453 |
| **Mean** | — | 57 | 1,024 | 2.838 | 26.53 | **25.43** | **43.09** |

- Decode mean **25.43 tok/s** (range 23.81–26.36, sample SD 1.41 tok/s,
  ~5.5% of mean) on short prompts after model warm-up. The server-reported and
  client-measured decode matched (client 23.84 / 26.17 / 26.39 tok/s).
- **Warm-up effect:** the very first on-demand request after load (manual
  identity probe, 256-token cap) decoded at **9.71 tok/s** over 256 tokens
  (prefill 3.03 tok/s, wall 36.15 s) while expert pages were faulted in under
  the RAM pressure; a short follow-up (`Reply with exactly: OK`) decoded at
  **22.24 tok/s** (second immediate repeat; first was 14.36 tok/s).
  Treat the 9.7 tok/s first-touch number as cold-page-cache, not steady-state.
- Short prompt prefill is not representative of long-context prefill: TTFT
  varied from 1.69 s to 5.02 s for 56–58 prompt tokens (11–36 tok/s) and up to
  14.13 s for the 82-token strict-JSON probe. The calibrated sweep tests
  larger prompts under the same offload split.

## 8. Model-specific probes

`scripts/nemochonk_probes.py` ran at 32,768-token configured context
(`--ctx-size 32768`) with reasoning effort arms `low`/`high`/`max`, per-request
`chat_template_kwargs.reasoning_effort`, and model-recommended sampling
(temperature 1.0, top_p 1.0, top_k 0, min_p 0.005, seed 42), unique nonce per
six-problem request. Raw: `results/nemochonk-2026-12/llamacpp/probes-llamacpp-20261221-062732.json`.

| Probe | Effort | Prompt / completion | TTFT / prefill | Decode | Wall | Result |
|---|---|---:|---|---:|---:|---|
| Identity | low | 30 / 667 (reasoning 3,058 chars) | 0.641 s; 55.20 tok/s | 26.35 tok/s | 25.844 s | `"I’m an AI assistant, but I don’t have reliable information about my specific model name or developer."` |
| Six-problem reasoning | low | 250 / 631 (reasoning 1,322 chars) | 5.735 s; 44.01 tok/s | 25.14 tok/s | 30.735 s | **6/6** exact JSON `{"A":401,"B":4,"C":269,"D":385,"E":115,"F":89}` |
| Six-problem reasoning | high | 248 / 1,473 (reasoning 3,017 chars) | 3.188 s; 78.70 tok/s | 26.56 tok/s | 58.578 s | **6/6** exact JSON |
| Six-problem reasoning (cap 2048) | max | 246 / 2,048 (finish `length`; reasoning 4,552 chars) | 2.688 s; 93.24 tok/s | 26.65 tok/s | 79.438 s | **Truncated at cap — no final JSON** (reasoning cut while still calculating problem F); not scored as a wrong answer |
| Six-problem reasoning (follow-up cap 4096) | max | 248 / 2,424 (reasoning 4,969 chars) | 2.516 s; 100.99 tok/s | 26.78 tok/s | 92.954 s | **6/6** exact JSON; finish `stop` |
| Tool calling (OpenAI tools) | low | 201 / 67 (reasoning 162 chars) | 4.078 s; 50.03 tok/s | 25.89 tok/s | 6.594 s | **2/2** — `get_weather({"city":"Tokyo","unit":"celsius"})`, `read_file({"path":"README.md"})`; finish `tool_calls` |
| Synthetic PNG vision QA | low | 817 / 45 (reasoning 92 chars) | 9.234 s; 89.21 tok/s | 27.05 tok/s | 10.812 s | **4/4** — `{"code":"48217","red_shape":"circle","blue_shape":"square","green_shape":"triangle"}` |

Notes:

- The six-problem answers were exact `6/6` at `low`, `high`, and `max`
  (the latter with a 4,096-token cap). For the same 6/6 score: `low` took
  30.7 s / 631 completion tokens, `high` 58.6 s / 1,473, `max` 93.0 s / 2,424.
  Reasoning effort trades wall time and tokens for no change on this suite.
- The first `max` run was capped at 2,048 completion tokens and ended in
  `finish_reason=length` with empty content while still reasoning about
  problem F; it must not be read as a 0/6 knowledge failure. A second `max` run with cap 4,096
  (`probes-llamacpp-max4096-20261221.json`) finished at 2,424 completion
  tokens and also scored **6/6** exact JSON (92.954 s). The same follow-up
  also re-ran identity at `max`: 30 / 408 completion tokens (reasoning 1,770
  chars), 16.218 s, content `"I’m an AI assistant developed by Mistral, with no
  specific model name provided."`.
- Tool calling works via the embedded template and llama.cpp's parallel
  tool-call parser; the 201-token prompt included the two OpenAI tool schemas.
- Vision uses `mmproj-BF16.gguf` offloaded to CUDA0 (with the unsupported-op
  warning noted above); the deterministic `assets/vision-test.png`
  (16,251 bytes, SHA-256
  `9a8a0e1c5eacda5e441f7c0b4a1a4f6d4927dd849ef89937e2a94fef59022f38`) was
  encoded in 9.234 s (817 prompt tokens) and answered correctly in 10.812 s.
- Probe-start system memory was at the edge: `FreePhysicalMemory` reported
  **1.34 GiB free / 126.36 GiB used** (Windows `AvailableMBytes` later dipped
  to **490 MiB** during the follow-up max probe while `llama-server.exe`
  working set was ~50.9 GiB; Kiri held ~54 GiB). Operations still passed; see
  §10 for memory details.

## 9. Calibrated context sweep

`scripts/run_context_sweep.py` ran on the verbose 262,144-context server
(`--ctx-size 262144 -lv 4`, b13559, `q8_0` KV, all experts CPU, BF16 mmproj
on CUDA0) against `http://127.0.0.1:18096` with reasoning effort `low`,
temperature 1.0 for filled decode / 0.0 for cold needles, top_p 1.0, top_k 0,
min_p 0.005, max_tokens 1024, decode 256 tokens, warm append ~1000 tokens,
and `/tokenize` binary-search calibration. Raw:
`results/nemochonk-2026-12/llamacpp/context-sweep/context-sweep-20261221-063419.json`
(+ `.md`); resource samples: `sweep-resources-ctx262k.csv` / `-summary.json`.

| Context tier | Actual prompt tokens / fill | Cold prefill & TTFT | Filled-context decode | Warm prefix + ~1K append | VRAM peak / min free | 3-depth needle 10/50/90% |
|---|---|---|---|---|---|---|
| **4K** | 2,054 / **50.15%** (reserve-clamped target 2,048; `/tokenize` 2,039) | **14.84 tok/s**, TTFT **138.453 s** (cold first-touch page-in; wall 144.563 s) | **21.39 tok/s** (256 completion, `length`; `cache_n=2050`, TTFT 1.109 s, wall 12.968 s) | **+877 tokens**, TTFT **8.172 s** (108.52 tok/s), decode 25.12 tok/s, `WARM_ACK` true, wall 18.797 s | **16,769 / 7,370 MiB** | **all PASS** (`10%=PASS / 50%=PASS / 90%=PASS`; JSON all 6 facts correct; finish `stop`, 128 completion incl. 238 reasoning chars) |
| **32K** | 30,160 / **92.04%** (target 30,146; `/tokenize` 30,145; 1 attempt) | **178.37 tok/s**, TTFT **169.188 s** (wall 173.563 s) | **25.58 tok/s** (213 completion, `stop`; `cache_n=30156`, TTFT 0.625 s, wall 8.860 s) | **+861 tokens**, TTFT **5.484 s** (160.74 tok/s), decode 26.15 tok/s, `WARM_ACK` true, wall 14.625 s | **16,769 / 7,370 MiB** | **all PASS** (`10%=PASS / 50%=PASS / 90%=PASS`; JSON all 6 facts correct; finish `stop`, 117 completion incl. 187 reasoning chars) |
| **64K** | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) |
| **128K** | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) |
| **256K/262K** | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) | TBD (Not Run) |

Notes:

- The 4K tier is reserve-clamped to 50.15% fill because `--reserve-tokens
  2048` must leave room for `max_tokens=1024` in a 4,096-token tier; this is
  expected by the sweep protocol, not a 90–95% calibrated cell.
- Cold prefill at 4K was **page-cache-bound** after the fresh 262K-context
  server start: `llama-server.exe` working set grew from ~17 GiB to ~47 GiB
  while the prompt processed at 12–15 tok/s (TTFT 138.5 s). Once expert pages
  were cached, prompt batches ran at 160–178 tok/s (178.37 tok/s 32K cold prefill; 160.74 tok/s warm append) and the warm
  appended 877-token suffix prefilled at 108.5 tok/s. This is the same RAM
  pressure caveat as §5/§10, not a stable long-context throughput estimate.
- 32K tier details: `/tokenize` calibration hit the target in 1 attempt; actual prompt
  **30,160 tokens** = **92.04%** of 32,768. Cold prefill took 169.188 s
  (178.37 tok/s) and produced 117 completion tokens (`stop`) with all six
  facts in content JSON (187 reasoning chars). Filled-context decode reused
  `cache_n=30156` and stopped at 213 tokens (`stop`) in 8.860 s = 25.58 tok/s
  (TTFT 0.625 s); warm append reused `cache_n=30156`, added 861 tokens and
  prefilled at 160.74 tok/s (TTFT 5.484 s), decoded 241 tokens at 26.15 tok/s
  with `WARM_ACK` present in 14.625 s. Tier duration 197.92 s; peak power
  132.27 W, peak temp 43 °C. 4K tier peak power 126.37 W, 43 °C.
- **64K / 128K / 256K were not run.** With ~160–178 tok/s cached prefill, a
  single 30K prompt is already ~3.2 min and a 256K prompt would be ~26 min
  before decode/warm phases; combined with the RAM-pressure cold-page effect
  above and the 1,200 s per-request timeout, the long tiers were left
  explicitly `TBD (Not Run)` rather than reported partially or fabricated.
  The 1,048,576 trained context was not tested.

## 10. VRAM / RAM summary

### GPU

| Observation | VRAM used / free (MiB) | Notes |
|---|---|---|
| Pre-load idle | 1,132 / 23,007 | desktop included; no settings changed |
| 32K server READY | 14,966 / 9,173 | 58 GB set + BF16 mmproj loaded; routed experts CPU |
| Probes start (32K) | 14,998 / 9,141 | `nvidia-smi` at probe start; GPU util 1%, 47.1 W, 39 °C reported |
| 262K verbose READY | 16,736 / 7,403 | +1,770 MiB vs 32K for 1,088.01 + 272.00 MiB KV/indexer + rotation/RS/compute deltas |
| 4K sweep peak/min free | 16,769 / 7,370 | sample around sweep phases |
| Sweep sampler (112 x 2 s samples) | 16,769 / 7,370 (peak/min free) | llama process VRAM peak 15,642.8 MiB; WS peak 52,052.1 MiB; private 17,775.1 MiB; power peak 132.27 W; 43 °C |

Verbose placement (`-lv 4`, 262K server) shows what consumes VRAM: CUDA0
model buffer **8,086.37 MiB**, KV buffers **1,088.01 + 272.00 MiB** (indexer),
RS buffer **54.19 MiB**, compute buffer **1,634.01 MiB**, mmproj model
**3,219.09 MiB** plus projector compute **812.55 MiB** and output **25.32 MiB**
(plus host-side compute ~418 MiB). The remaining VRAM stays free; GPU compute
is not the bottleneck during CPU-offloaded MoE decode.

### Host RAM and page cache

- **Before load:** 93,296 MiB used / 37,468 MiB free (`FreePhysicalMemory`);
  unrelated `kiri-win.exe --background` working set **54.29 GiB**, WSL
  `vmmemWSL` 5.37 GiB; pagefile 59,127 MiB allocated, 4,179 MiB used, peak
  45,566 MiB.
- **Loaded 262K layout:** CPU-mapped model buffers **45,696.00 + 1,536.00 MiB**
  = **47,232 MiB (46.125 GiB)**; after warm-up the llama-server working set
  reached **~50.9 GiB** (mmap expert pages count in the working set). Windows trimmed Kiri's
  working set from 54.3 GiB to **~43.9 GiB** during the sweep to make room;
  Kiri's private commit is large (126.6 GiB). No process was killed or
  reconfigured by this audit.
- **Free physical RAM observed:** fell to **8.7 GiB** during the first long
  generation, **1.34 GiB** at probe start, and **0.46–0.50 GiB** during the max
  follow-up; Windows `AvailableMBytes` was **490–500 MiB** around those
  dips. These are free/standby-inclusive Windows counters, not model-alone
  memory. The system remained responsive and no OOM occurred, but a clean
  128 GB machine would have very different page-cache behaviour.
- **Sweep sampler:** `sample-resources.ps1` collected 112 samples at 2 s interval over
  the sweep (374.69 s total for both tiers): peak GPU 16,769 MiB, llama
  process VRAM 15,642.8 MiB, process working set **52,052.1 MiB**, private
  **17,775.1 MiB**; minimum `FreePhysicalMemory` **1,631.4 MiB**, peak system
  RAM used **129,132.5 MiB (126.1 GiB)**. (The sampler field is named
  `ram_min_avail_mib` but its PowerShell source reads `FreePhysicalMemory`,
  not Windows `AvailableMBytes`; earlier max-probe AvailableMBytes snapshots
  were ~490–500 MiB.)
- **Cold vs warm:** first long cold prompt after the fresh 262K server start
  read expert pages from NVMe (working set grew ~17 → ~47 GiB) giving
  12–15 tok/s prompt processing; once cached, 32K prompt batches ran at
  ~160–178 tok/s. Decode stayed ~21–27 tok/s in sweep/probes. Treat all
  cold-start/warm-cache numbers separately.

## 11. Strata 0.2.36 check (separate Compact `.strata` pack)

Tested 2026-12-21 with an isolated install at `D:\Strata0236` (**Strata
v0.2.36**, terminal build **0.1.87**, control 0.1.87, Python 3.12.15) and
**`strata-nemochonk` 0.1.88** (`windows-x86_64`, CUDA 13, `sm_89`), on the
same RTX 4090 24 GB + 128 GB machine (RAM at 4000 MT/s). `STRATA_NO_PATH=1`
kept the original 0.1.83 terminal in place; engine/launch logs went to shared
`C:\Users\MSI\AppData\Local\Strata\`. Full detail:
[engines/strata-0.2.36.md](engines/strata-0.2.36.md); raw evidence:
`results/nemochonk-2026-12/strata-0.2.36/`.

**GGUF compatibility — rejected.** `strata scan` reads the two Unsloth
`UD-Q8_K_XL` shards as `arch=nemochonk`, quant 38, split 2, complete,
`custom=true`, but `strata launch --model-path ... --plan` exits **5**:
`NemoChonk GGUF files are not supported by the shipped NemoChonk engine
(strata-nemochonk reads Strata's .strata packs only). Use Strata's
NemoChonk-Nano-95B-A7B Compact (35.5 GiB) or Ultra (47.2 GiB) .strata pack
instead`. So latest Strata does **not** run the Unsloth/community Q8 GGUF.

**Packs.** Downloaded and tested Strata-native `...-Compact.strata`
(38,153,666,560 bytes / 35.53 GiB; part of experts recoded to 3/2 bits per
the upstream pack notes) and `...-Vision.strata` (1,742,110,720 bytes /
1.62 GiB). `...-DMTP5.strata` (1,075,544,064 bytes / 1.00 GiB, SHA-256
`af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`) was
downloaded and tested in the MTP follow-up below. Not downloaded/tested:
`...-Ultra.strata` (50,699,124,736 bytes / 47.22 GiB).
**Compact is a requantized Strata pack, not the Unsloth `UD-Q8_K_XL`
weights**; every comparison with §2–§10 is cross-pack/cross-engine
indicative only.

### Load, correctness and probes (32,768-context server)

Launch: `strata launch --family nemochonk --model Compact --context 32k
--data-dir D:\Strata0236\data --port 18096 --parallel 1 --api-key local
--tune skip --access local --vision cpu --no-tui --yes` (API key `local`,
model id `nemochonk-compact`).

- Engine load **17.2 s** (launcher shows 15 s). `PLAN: context 0.78 + trunk
  4.33 + state 0.04 (kv_max 0.31 elastic) + scratch 2.29 + experts 15.46
  (pool 4967) = 22.90 GiB of budget 23.28 GiB`; `POOL 6738 exact-size hot
  slots + 128 scratch x 3.19 MiB (15.11 GiB VRAM)`; `pinned RAM 30.48 GiB,
  pageable RAM 0.24 GiB`; `READY: trunk 4.33 GiB + experts 15.11 GiB (pool)
  + state 0.03 GiB; GPU used 23.30 GiB of 23.99 GiB (plan 22.90 GiB, delta
  404 MiB)`. Vision encoder on CPU (`1.75 GiB RAM`, `VRAM 0.00 GiB`).
  `nvidia-smi` after ready: **23,535 MiB used / 604 MiB free** (with desktop).
- `/v1/models`: `nemochonk-compact`, `n_ctx=32768`; metrics `mtp=0`,
  `drafting=off`; every request timing had `draft_n=0`. Engine log prints
  internal `serve: speculative decode on` and `spec ... lookup` lines; this
  32K run is **not** a DMTP-5 test (MTP off, metrics `mtp=0`). DMTP-5 was
  tested later in the MTP follow-up below. Engine KV was `kv=bf16`.
- **Correctness gate** (`cross-engine-eval-strata-0.2.36-compact-20261221-080709.json`;
  `low`, top-level effort, temp 1.0, top_p 1.0, top_k 0, min_p 0.005, seed
  42, max 1024, `cache_prompt:false`): **5/5 checks pass**, all `cache_n=0`.

| Cell | Prompt / completion | TTFT / prefill | Decode | Wall | Result |
|---|---:|---|---:|---:|---|
| Identity (temp 0) | 30 / 349 (reasoning 1,544 chars) | 0.516 s; 62.1 tok/s | 116.8 tok/s | 3.500 s | Pass; `"I’m an AI assistant, but I don’t have reliable details about my specific model or developer."` |
| `17 x 23` | 33 / 28 | 0.219 s; 202.5 tok/s | 84.3 tok/s | 0.547 s | Pass — `391` |
| Strict JSON | 82 / 279 | 0.297 s; 328.3 tok/s | 88.7 tok/s | 3.453 s | Pass — valid 3-object array exact keys |
| `is_prime` | 52 / 318 | 0.281 s; 232.2 tok/s | 90.6 tok/s | 3.781 s | Pass — local execution 6/6 |
| Decode 1 | 56 / 1,024 (reasoning 2,549 chars) | 0.360 s; 157.7 tok/s | **90.6 tok/s** | 11.578 s | Pass — finish `length` |
| Decode 2 | 59 / 1,024 (reasoning 2,277 chars) | 0.313 s; 170.3 tok/s | **89.7 tok/s** | 11.657 s | Pass — finish `length` |
| Decode 3 | 56 / 1,024 (reasoning 2,296 chars) | 0.390 s; 140.3 tok/s | **90.1 tok/s** | 11.656 s | Pass — finish `length` |

  Decode mean **90.13 tok/s** (sample SD 0.45). That is **3.54x** the
  llama.cpp `UD-Q8_K_XL` mean (25.43 tok/s) — **cross-pack**, not quant-only.
- **Probes** (`probes-llamacpp-20261221-080805.json`; inner engine label
  says Strata 0.2.36 Compact): six-problem `low` **6/6** (250 / 1,298,
  14.484 s, 92.8 tok/s decode), `high` **6/6** (248 / 1,589, 17.157 s,
  94.6), `max` **5/6** (246 / 1,590, 16.890 s, 96.3; `D=1060` instead of
  `385`, JSON valid, finish `stop`); tool calling **2/2** (201 / 92,
  1.578 s, finish `tool_calls`); synthetic PNG vision **4/4** (817 / 60,
  TTFT **12.047 s**, wall 12.719 s, 87.9 tok/s decode) running on **CPU**.
  `all_available_gates_passed=false` only because of the `max` 5/6 arm.

### Calibrated context sweep (262,144-context server) and limits

Strata exposes no `/tokenize`, so the sweep uses usage-fallback calibration
(8,000-char sample with `max_tokens=1`, up to 2 corrective attempts). A new
optional `--fallback-scale` (default 1.0) scales only that char estimate;
`1.059` was used for the fresh 128K attempt. Run parameters: 262,144
configured context, `--vision cpu`, `--parallel 1`, top-level
`reasoning_effort=low`, temp 1.0, top_p 1.0, top_k 0, min_p 0.005,
`decode_tokens=256`, `warm_append_tokens=1000`, `reserve_tokens=2048`,
timeout 1200 s. Raw: `context-sweep/context-sweep-20261221-081127.json`
(+ `.md`), which contains only the default-reserve 4K/32K/64K rows; the
headroom follow-up below completes 128K and 256K (fresh servers with extra
reserve).

| Tier | Actual prompt / fill (attempts) | Cold prefill & TTFT | Filled-context decode | Warm +~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---|---:|---|---:|---|
| **4K** | 2,053 / 50.12% (reserve-clamped target 2,048; attempt 1 1,985 rejected) | **3,696.4 tok/s**, TTFT 0.609 s (wall 1.516 s; 103 completion, `stop`) | **91.5 tok/s** (256, `length`, `cache_n=0`; wall 3.453 s) | +1,006, TTFT 0.719 s (4,823.2 tok/s), decode 120.9, `WARM_ACK` true | 23,500 / 639 MiB | **all PASS** |
| **32K** | 30,127 / 91.94% (target 30,146; attempt 1 28,491 rejected) | **4,753.7 tok/s**, TTFT 6.516 s (wall 7.703 s; 129 completion, `stop`) | **90.5 tok/s** (256, `length`, `cache_n=28,672`; wall 3.391 s) | +995, TTFT 0.687 s (4,227.5 tok/s), decode 121.1, `WARM_ACK` true | 23,772 / 367 MiB | **all PASS** |
| **64K** | 60,259 / 91.95% (target 60,293; attempt 1 56,937 rejected) | **363.4 tok/s**, TTFT 166.297 s (wall 168.234 s; 129 completion, `stop`) | **49.9 tok/s** (256, `length`, `cache_n=57,344`; wall 13.000 s) | +982, TTFT 9.969 s (420.7 tok/s), decode 41.6, `WARM_ACK` true | 23,867 / 272 MiB | **all PASS** |
| **128K** | **TBD (Not Completed, default reserve)** — fresh attempt 120,443 tokens (band 117,965–124,518); earlier same-server calibration 113,745; see follow-up | fresh stopped while reading (12,288 read at 46.7 s; 238–325 tok/s mean; `pp-pool` 1.24 GiB/s at 67.07 s); same-server attempt 0.30 GiB/s / 135.30 s | — | — | — | **TBD (Not Completed)** |
| **256K/262K** | **TBD (Not Completed, default reserve)**; see follow-up | Not run in default run | — | — | — | **TBD (Not Completed)** |

- **Long-prompt cliff:** 64K attempt 1 (56,937 tokens) was fast — wall
  20.375 s, TTFT 18.219 s, `pp-pool` PCIe **10.29 GiB/s** — but attempt 2
  (60,259 tokens) took TTFT **166.297 s** (363.4 tok/s) with `pp-pool` PCIe
  **1.18 GiB/s** (195.81 GiB in 166.08 s), and its filled/warm requests
  decoded at 49.9/41.6 tok/s. At 28,491/30,127 tokens the same log showed
  15.75/16.01 GiB/s. VRAM headroom at 64K was only 272 MiB (`elastic pool
  shrink`/restore). The cause was not isolated; these numbers are not a
  clean 128K/256K throughput claim.
- **128K attempts:** on the same 08:10:54 server right after the slow 64K
  tier, an in-sweep calibration request reached 113,745 tokens at **0.30
  GiB/s** (41.08 GiB in 135.30 s) and was stopped. After a fresh
  stop/start/relaunch (08:18:41, load 31.2 s, `pinned RAM 30.48 GiB`), an
  attempt with `--fallback-scale 1.059` landed in band at 120,443 actual
  tokens; the engine mapped 1.172 GiB KV and shrank hot slots 6,732 ->
  6,455, logged `pp-pool` **1.24 GiB/s** (83.39 GiB in 67.07 s), and live
  metrics showed only 12,288 prompt tokens read at 46.7 s when stopped.
  No completed row exists. **256K was never requested.** 1M is untested.
- **Pinned-RAM restart bug:** immediate `--restart` at 08:09:49 failed with
  `pinned RAM tier: 30.48 GiB allocation failed (resource already mapped);
  backing off` down to 0 GiB pinned and expert staging failed; that run was
  not used. A full `launch --stop`, wait and fresh launch succeeded with
  pinned RAM 30.48 GiB. The same race recurred in the follow-up when relaunch
  came ~3 s after stop (engine process still exiting; section 09:04:00,
  `engine-compact-256k-reserve4-pinned-fail-attempt.txt`, not measured);
  waiting until no `strata-nemochonk.exe` remained succeeded (09:04:59).
- **`--kv q8_0` ignored for packs:** the CLI accepted it, but engine args
  had no `--kv` (log section 08:20:45) and the engine started `kv=bf16`.
  No q8_0/q4_0 KV measurement.
- **No DMTP-5 in this initial run:** launch config `drafting=off`, metrics
  `mtp=0`, request `draft_n=0`; the DMTP-5 shard was downloaded and tested
  only in the MTP follow-up below. Upstream v0.2.36 release notes list RTX
  4090 Compact 128K writing at 114.84 tok/s plain / 210.3 DMTP-5 on
  Linux/CUDA 12.8 — **upstream claim, not reproduced here**.
- **No controlled A/B:** different pack, quantization, engine, runtime, KV
  behavior and flags vs §2; 3.54x decode is cross-pack only.
- **End state (latest follow-up, 2026-12-21T09:07:52+07:00):** Stopped with
  `STRATA_DATA_DIR=D:\Strata0236 strata launch --stop`; ports 18096–18099
  free; no `strata-*` / `serve.server` / `strata_control.runtime` processes;
  idle VRAM **1,358 MiB used / 22,781 MiB free**; RAM **40,914 MiB used /
  89,850 MiB free** (`machine-state-strata-20261221-reserve-end.txt`; earlier
  08:22:31 snapshot 1,094/23,045 MiB is in
  `machine-state-strata-20261221-end.txt`). Original 0.1.83 terminal left in
  place; unrelated Kiri and `:8080` app left running.

### Headroom follow-up: 128K and 256K pass with `NCX_RESERVE_GIB`

**Default-reserve 128K re-test (fresh `--context 128k` server, 0.375 GiB
reserve).** READY used **23.21 GiB of 23.99 GiB**; KV mapping for 120,444
tokens mapped **1.172 GiB** after shrinking hot pool 6,732 -> 6,502 (freed
0.484 GiB), driving device used to **23.89 GiB of 23.99 GiB**. `nvidia-smi`
showed **23,790–23,843 MiB used / 296–349 MiB free** during reading, GPU
util 100%, power **108.5–125.7 W** (avg 111.7 W), SM 2,760–2,775 MHz, mem
10,251 MHz, and PCIe **Gen4 x16 in all 186 reading samples**. The prompt did
not complete: at 382.8 s live metrics showed **28,672 of 120,444 tokens
read** (mean 83.65 tok/s); the engine log at stop showed `[pp-pool] PCIe ...
110.62 GiB of expert slabs uploaded in 383.72s = 0.29 GiB/s`, 50,597 expert
copies. Raw: `diag-default-128k-context128k-result.json`,
`-samples.csv`, `-engine.txt`. This is consistent with Windows WDDM
VRAM-paging/ shared-memory back-pressure at ~300 MiB free (no OS page
counter sampled); the PCIe link did not downshift. `--context 128k` alone
did not change the pool (elastic KV is auto-enabled on ≤24.5 GiB cards).

**Fix and completed rows.** Fresh 262,144-context servers were run with
`strata launch --set NCX_RESERVE_GIB=3.0` (128K) and `=4.0` (256K), same
sweep protocol and `--fallback-scale 1.059`. Both prompts accepted on attempt
1 and passed all 3-depth needle facts:

| Tier (config) | Reserve | Actual prompt / fill | Cold prefill & TTFT | Filled decode | Warm +~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---:|---|---:|---|---:|---|
| **128K** (262,144) | `NCX_RESERVE_GIB=3.0` | 120,444 / **91.89%** (target 120,586) | **3,625.8 tok/s**, TTFT **33.547 s** (wall 35.141 s; 129 completion, `stop`, 72 reasoning) | **72.5 tok/s** (256, `length`, `cache_n=118,784`; TTFT 0.906 s, wall 4.437 s) | prompt 121,461, +~1K, TTFT **1.125 s** (2,900.9 tok/s), decode 91.0 tok/s, completion 445 `stop`, `WARM_ACK` true, wall 5.985 s | 22,858 / **1,281 MiB** | **all PASS** |
| **256K/262K** (262,144) | `NCX_RESERVE_GIB=4.0` | 240,844 / **91.87%** (target 241,172) | **2,744.4 tok/s**, TTFT **88.250 s** (wall 90.281 s; 140 completion, `stop`, 83 reasoning) | **67.5 tok/s** (256, `length`, `cache_n=237,568`; TTFT 2.297 s, wall 6.093 s) | prompt 241,861, +4,293, TTFT **3.281 s** (1,436.3 tok/s), decode 81.5 tok/s, completion 556 `stop`, `WARM_ACK` true, wall 9.937 s | 23,098 / **1,041 MiB** | **all PASS** |

- **128K row details** (`context-sweep-reserve3/context-sweep-20261221-090209.json`,
  duration 46.94 s): READY **21.40 GiB of 23.99 GiB**; plan `context 0.78 +
  trunk 4.33 + state 0.04 (kv_max 2.50 elastic) + scratch 2.30 + experts
  12.83 (pool 4120) = 20.28 GiB of budget 23.28 GiB` with `reserve 3.000
  GiB`; POOL **5,862 hot slots** + 128 scratch (13.24 GiB VRAM), pinned RAM
  30.48 GiB, pageable 0.24 GiB; KV mapped 1.172 GiB -> device used **22.59
  GiB**; `[pp-pool] PCIe ... 451.26 GiB in 33.23 s = 13.58 GiB/s (14.58
  GB/s), 207,500 expert copies`.
- **256K row details** (`context-sweep-256k-reserve4/context-sweep-20261221-090531.json`,
  duration 107.69 s): READY **20.40 GiB of 23.99 GiB**; plan experts 11.83
  GiB (`reserve 4.000 GiB`); POOL **5,387 hot slots** + 128 scratch (12.24
  GiB VRAM), pinned RAM 30.48 GiB, pageable 0.24 GiB; KV mapped 2.312 GiB ->
  device used **22.71 GiB**; `[pp-pool] PCIe ... 931.36 GiB in 87.75 s =
  10.61 GiB/s (11.40 GB/s), 429,783 copies`; warm short prefill logged 23.21
  GiB in 2.99 s = 7.75 GiB/s.
- **Same 128K-context cross-check with reserve 3.0**
  (`diag-reserve3-128k-context128k-result.json` / `-samples.csv`): 120,445
  tokens completed in **31.766 s = 3,814.6 tok/s**, READY 21.48 GiB used,
  POOL 5,862 slots, device used 22.65 GiB after KV map, `nvidia-smi` min
  free **1,265 MiB**, PCIe Gen4 x16, power up to 252.4 W (avg 217.2 W
  including start-up samples). Same-context default-reserve run had stalled
  at 28,672/120,444 tokens after 383.7 s (83.65 tok/s; 0.29 GiB/s), i.e.
  roughly **45× faster prefill mean / ~47× higher H2D rate** with the fix.
- **Costs/caveats:** reserve shrinks hot pool 6,732 -> 5,862 / 5,387 slots
  (47% -> 41% / 38% of experts); filled decode 72.5 / 67.5 tok/s vs 90.5 at
  32K on the earlier default run (different tier/settings, not
  single-variable). 128K used reserve 3.0, 256K used 4.0; no single reserve
  tested across both tiers and 128K not re-run at 4.0. One sweep run per row
  (no repeats); 512K/1M and Ultra untested; DMTP-5 follow-up is below.
  Launcher JSON `nemochonk_plan` still reports generic ~15 GiB hot-expert
  plan; engine log (`reserve 3.000/4.000 GiB`) is authoritative for actual
  pool/READY.

### MTP follow-up and OpenCode integration (2026-12-21)

Full detail and raw evidence index:
[engines/strata-0.2.36.md](engines/strata-0.2.36.md),
`results/nemochonk-2026-12/strata-0.2.36/` and
`results/nemochonk-2026-12/opencode-smoke/`.

- **DMTP-5 shard:** `NemoChonk-Nano-95B-A7B-DMTP5.strata`, 1,075,544,064
  bytes / 1.00 GiB, downloaded to `D:\Strata0236\data\models\nemochonk\`
  and SHA-256 verified against
  `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`.
- **128K MTP-on server** (`--context 128k --mtp on --set
  NCX_RESERVE_GIB=3.0`; fresh 09:49:55 launch): POOL 5,184 hot slots (36%),
  pinned RAM 30.48 GiB, READY 19.99 GiB; `DMTP-5 loaded: 512/512 experts
  ... total delta 1095.6 MiB (1.070 GiB)`; metrics `mtp=1`,
  `vram_experts 5312/14336`; `nvidia-smi` 21,186 used / 2,953 free MiB after
  load. `run_cross_engine_eval.py` (128K MTP on) **5/5 checks pass**:
  greedy identity 30/349, 0.422 s TTFT, **152.9 tok/s**, **314 drafted /
  183 accepted (58.3%)**; sampled temp 1.0 probes/decode (80.0 / 83.1 /
  83.2 tok/s decode, mean 82.1) all had `draft_n=0`. Engine log:
  `MTP_STATS used=138 accepted=183 drafted=314 cycles=151 emitted=348`.
- **128K MTP-on sweep** (`mtp-sweep-128k/context-sweep-20261221-092253.json`):
  actual prompt 120,445 (91.89%), cold prefill **3,572.9 tok/s** / TTFT
  **34.063 s** (wall 35.125 s; 129 completion, 72 reasoning, `stop`),
  filled-context decode **77.1 tok/s** (256, `length`, `cache_n=118,784`,
  `draft_n=0`), warm append +1,017 tokens at TTFT 1.125 s and **112.1
  tok/s** decode (439 completion, `WARM_ACK` true); 3-depth needle all
  **PASS**; VRAM peak **22,548** / min free **1,591 MiB**; drafts cold
  116/77, warm 282/175 (sweep 398/252 = 63.3%); metrics after eval+sweep
  435/712 accepted (61.1%). One run, no controlled MTP A/B; upstream 210.3
  tok/s DMTP-5 not reproduced.
- **256K MTP decision:** `--context 256k --mtp on --set NCX_RESERVE_GIB=4.0`
  loaded DMTP-5 (1.072 GiB delta) but POOL 4,706 (33%), and engine logged
  `serve: speculative decode off (experts in VRAM 33%)`. Two earlier 256K
  MTP-on reserve-3.0 attempts (09:38/09:39) hit pinned-RAM allocation
  failure (`resource already mapped`; pinned 0.00 GiB fallback) and are
  unmeasured. The default/recommended 256K config remains `--mtp off --set
  NCX_RESERVE_GIB=4.0` (POOL 5,387, 38%, `mtp=0`; peak 23,098 / min free
  1,041 MiB).
- **256K MTP-on reserve-3.0 full sweep (10:43:26, single run): PASS.**
  Fresh launch with pinned RAM 30.48 GiB: POOL 5,184 (36%), READY 19.96 GiB
  (plan 20.28 GiB, load 33.5 s), `DMTP-5 loaded` total delta 1,097.9 MiB
  (1.072 GiB), speculative decode on. `nvidia-smi` at ready 21,336 / 2,803
  MiB. Calibration usage-fallback accepted attempt 1: actual prompt 240,845
  (91.88%, target 241,172); cold prefill **2,962.0 tok/s** / TTFT **81.766
  s** (wall 83.0 s; 129 completion / 72 reasoning, `stop`); filled-context
  decode **71.1 tok/s** (256, `length`, `cache_n=237,568`, `draft_n=0`);
  warm append +1,017 tokens at TTFT **3.094 s** and **113.0 tok/s** decode
  (323 completion / 295 reasoning, `WARM_ACK` true); 3-depth needle all
  **PASS**; engine `[pp-pool] PCIe ... 952.60 GiB ... in 81.36s = 11.71
  GiB/s`, 440,233 copies; no engine restart. Drafts cold 128/76, warm
  313/173; metrics after sweep 441/249 accepted (56.5%). VRAM peak **23,657
  MiB / min free 482 MiB**, power peak 236.58 W, temp 52 °C. Headroom is much
  tighter than MTP-off reserve 4.0 (482 vs 1,041 MiB free) and this is one
  run; default 256K stays MTP off + reserve 4.0, while 256K MTP-on is an
  experimental greedy option. Compared with the earlier MTP-off reserve-4.0
  sweep (240,844 prompt, 2,744.4 tok/s prefill, 88.250 s TTFT, 67.5 filled
  decode, 81.5 warm decode with 556 completion, min free 1,041 MiB) the
  differences (prefill +7.9%, filled +5.3%, warm +38.7%) are cross-time,
  single-run, different completion lengths and hot pool 5,184 vs 5,387 —
  indicative only, not a controlled A/B. Raw:
  `mtp-sweep-256k-reserve3/context-sweep-20261221-104426.json` + `.md`,
  `engine-compact-256k-mtp-reserve3-full.txt`,
  `server-compact-256k-mtp-reserve3-full.txt`,
  `launch/choices-compact-256k-mtp-reserve3-full.json`,
  `metrics-strata-256k-mtp-reserve3-{before,after}-sweep.json`.
- **Crash caveat:** early OpenCode smoke on the 128K MTP-on server crashed
  on a 17,956-token prompt (`0xC0000409`, `ucrtbase.dll`, BEX64; engine log
  ended at `[pp-pool] + 64 staging slots`), auto-restarted and the retry
  passed. A subsequent 128K `--mtp off` reserve-3.0 launch crashed the same
  way three times at that prompt and exhausted restarts. Root cause not
  isolated; unrelated `kiri-win.exe` held ~134.7 GiB private commit and the
  system commit limit/load was tight (~237.9/235.5 GiB while pinned RAM
  30.48 GiB) at that time. A clean 09:49:55 relaunch of the MTP-on config
  passed default, `#off` and `#greedy` smoke without restart. Evidence:
  `engine-compact-128k-mtp-opencode-crash-restart.txt`,
  `server-compact-128k-mtp-opencode-crash-restart.txt`,
  `engine-compact-128k-mtp-opencode-clean.txt`.
- **OpenCode integration:** added providers `strata-nemochonk`
  (`nemochonk-compact-128k` with variants `off/low/high/max/greedy`;
  `nemochonk-compact-256k` with `off/low/high/max`) and `llamacpp-nemochonk`
  (`nemochonk-q8kxl-32k` with `low/high/max` via
  `chat_template_kwargs.reasoning_effort`), all on
  `http://127.0.0.1:18096/v1`, API key `local`; default model unchanged.
  Config backups: `.bak-before-nemochonk-20261221-092619`,
  `.bak-before-nemochonk-greedy-20261221`,
  `.bak-before-nemochonk-labels-20261221`,
  `.bak-before-nemochonk-256k-mtp-20261221`,
  `.bak-before-nemochonk-256k-mtp-model-20261221`. One-file launcher
  `nemochonk.ps1` (repo root) wraps start/stop/status/logs/ask for all
  profiles (see OpenCode section in
  [engines/strata-0.2.36.md](engines/strata-0.2.36.md)).
- **OpenCode validation:** `opencode debug config` exit 0; `opencode models`
  initially listed three entries, later four after adding
  `strata-nemochonk/nemochonk-compact-256k-mtp`; `opencode reload` ->
  `Configuration reloaded`.
  Strata 256K (`--mtp off`): default + `#off` `OK` exit 0, 5 requests /
  36,822 prompt / 236 output, 0 drafts, no restart. Strata 128K MTP-on clean
  server: default `OK` (wall 30.3 s), `#off` `OK` (10.3 s), `#greedy` `OK`
  (11.9 s; request 19,266 prompt / 18 completion, 68.5 tok/s, **10 drafted /
  6 accepted**; engine `MTP_STATS used=5 accepted=6 drafted=10 cycles=11
  emitted=17`); default temp 1.0 requests got 0 drafts. llama.cpp Q8 32K
  (`start_nemochonk.ps1`, ready 42.7 s, VRAM 15,045 / 9,094 MiB): default
  `OK` (151.5 s; prompt eval 154.72 tok/s, decode 24.33 tok/s) and `#max`
  `OK` (139.8 s; 159.11 tok/s prefill, 23.77 tok/s decode) on 19,254-token
  OpenCode prompts. `#greedy` (temp 0, effort low) is the only OpenCode
  variant that exercised DMTP-5; the 256K MTP-off entry remains recommended
  for ordinary default-sampling OpenCode use. The later 256K MTP-on
  reserve-3.0 test is wired as launcher profile `256k-mtp`; initial 11:01
  live check used a `greedy` variant on OpenCode
  `strata-nemochonk/nemochonk-compact-256k` (user accepted the 482 MiB
  free-VRAM risk): `.\nemochonk.ps1 ask "Reply with exactly: OK" -Mode
  256k-mtp` auto-started the server (engine start 11:01:49), status detected
  `Profile: 256k-mtp`, `mtp=1`, `drafting=True`; OpenCode printed `OK`, exit
  0, 74.3 s total (load 41.4 s); metrics 3 requests, 23,668 prompt / 126
  output, drafts **28 offered / 18 accepted (64.3%)**; greedy request 23,199
  prompt / 36 output, decode 104.7 tok/s, 7.2 s, 28/18 drafts; engine
  `MTP_STATS used=11 accepted=18 drafted=28 cycles=17 emitted=35`; stopped
  via `nemochonk.ps1 stop`. The mapping was then upgraded to dedicated
  OpenCode model `strata-nemochonk/nemochonk-compact-256k-mtp` (base body
  `reasoning_effort: low` + `temperature: 0`; variants off/low/high/max keep
  temp 0 plus `greedy` alias) while `nemochonk-compact-256k` remains MTP-off
  default. Re-validation reused an already-running 256k-mtp server (started
  11:57:16, pid 28788/engine 50680; **left running**): direct new model with
  no variant printed `OK` exit 0 in 12.1 s, main 24,370 prompt / 36 output,
  decode 109.8 tok/s, 7.4 s, **32 offered / 20 accepted**; metrics after
  direct 3 requests / 24,839 prompt / 113 output / 105 / 61 drafts. Launcher
  `ask -Mode 256k-mtp` used `nemochonk-compact-256k-mtp#greedy`, printed
  `OK` exit 0 in 19.7 s, main 24,370 / 36 decode 89.1 tok/s, 28/19 drafts;
  metrics immediately after 6 requests / 63,308 / 528 / 490 / 263 (53.7%).
  Saved snapshot includes one extra 12:00:07 request on the running server:
  7 requests / 75,707 prompt / 589 output / 538 offered / 296 accepted
  (55.0%). Evidence:
  `opencode-smoke/opencode-256k-mtp-validation.txt`,
  `opencode-smoke/opencode-256k-mtp-model-validation.txt`,
  `metrics-strata-256k-mtp-after-opencode-greedy.json`,
  `metrics-strata-256k-mtp-after-opencode-256k-mtp-model.json`,
  `engine/server-compact-256k-mtp-opencode-greedy.txt`,
  `engine/server-compact-256k-mtp-opencode-256k-mtp-model.txt`.
- **End state (09:56:30 +07:00):** all servers stopped; ports 18096-18099
  free; no engine/llama-server processes; idle VRAM 1,235 used / 22,904 free
  MiB; RAM 35.3 GiB used / 92.4 GiB free
  (`opencode-smoke/machine-state-20261221-opencode-end.txt`).
- **256K MTP-on test end state (10:48:24 +07:00):** an already-running 128K
  MTP-on server (started 10:24; pinned RAM 30.48 GiB) was stopped first to
  free :18096; the 256K MTP-on reserve-3.0 server (pinned RAM 30.48 GiB) was
  stopped after the sweep via `nemochonk.ps1 stop`. Ports 18096-18099 free;
  no engine/llama processes; idle VRAM 1,239 used / 22,900 free MiB; RAM
  32.2 GiB used / 95.5 GiB free; commit 45.96/185.44 GiB
  (`strata-0.2.36/machine-state-20261221-256k-mtp-end.txt`).
- **256k-mtp OpenCode smoke end state (11:03:43 +07:00):** stopped via
  `nemochonk.ps1 stop`; ports 18096-18099 free; no engine/llama processes;
  idle VRAM 1,388 used / 22,751 free MiB; RAM 33.5 GiB used / 94.2 GiB free;
  commit 46.61/185.44 GiB
  (`opencode-smoke/machine-state-20261221-256k-mtp-opencode-end.txt`).
- **Dedicated-model re-validation (11:59–12:00, latest state):** a 256k-mtp
  server already started at 11:57:16 (pid 28788/engine 50680) was reused and
  **left running**; only OpenCode model mapping/validation was performed.
  VRAM after ask 21,241 used / 2,898 free MiB; do not assume port 18096 free
  without checking. Evidence:
  `opencode-smoke/opencode-256k-mtp-model-validation.txt`,
  `metrics-strata-256k-mtp-after-opencode-256k-mtp-model.json`.

### 11.1 Strata 0.2.44 + official GSQ-RCO-IQ3_S GGUF (2026-12-29)

Full detail and artifact index:
[engines/strata-0.2.44-gsq-rco.md](engines/strata-0.2.44-gsq-rco.md); raw
evidence: `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`.

- **Update / provenance:** signed-feed `strata update` moved Control
  0.1.89 -> **0.1.96**, `strata-nemochonk` 0.1.88 -> **0.1.96** (CUDA 13,
  `sm_89`, build `3cc82e5a4e61+cuda13.0-win-x86_64`) and shared Qwen4
  0.1.89 -> 0.1.94; feed sequence 170, generated 2026-12-25T18:04:46Z.
  Models/data stay in `D:\Strata0236`. HF repo
  `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` rev
  `e91443894077fb5c48c426c242fe05e277bf9137`; file
  `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` 39,965,122,144 bytes
  (37.22 GiB); SHA-256 verified independently
  `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`;
  reused `DMTP5.strata` and `Vision.strata`.
- **Unsloth Q8 still refused on 0.2.44:** `strata scan` reads Q8_K_XL as
  complete/custom/can_start=false; `strata launch --model-path ... --plan`
  exits 5 with `Unsupported community NemoChonk GGUF file ... official
  GSQ-RCO GGUFs ... .strata packs`. Evidence:
  `scan-q8kxl-strata-0.2.44.json` / `-human.txt` /
  `launch-plan-q8kxl-strata-0.2.44.txt`.
- **Default-reserve 256K server:** load 19.0 s; PLAN `context 0.78 + trunk
  2.45 + state 0.04 (kv_max 2.50 elastic) + scratch 2.29 + experts 16.27
  (pool 6462) = 22.90 GiB of 23.28 GiB`; 6,367 hot slots (14.85 GiB VRAM),
  pinned RAM 33.16 GiB, `reserve 0.375 GiB`; `DMTP-5 loaded` delta 1.057
  GiB; speculative decode on (44% experts in VRAM, 83% expected hit mass);
  `nvidia-smi` 23,428 used / 711 free MiB; `/tokenize` available; model id
  `nemochonk-gsq-rco-iq3_s`.
  - **Eval 5/5 pass** (`cross-engine-eval-strata-0.2.44-gsq-rco-iq3_s-20261229-091935.json`):
    identity `"I’m an AI assistant, but I can’t confirm my exact model name
    or developer from the information provided."` (551 completion / 527
    reasoning), `17x23=391`, strict JSON valid 3 objects, `is_prime` 6/6,
    decode 3x1,024 all `length`: **107.0 / 107.8 / 114.0 tok/s (mean 109.6,
    SD 3.83)**, walls 14.297 / 14.656 / 13.875 s, drafts 3,730 offered /
    1,590 accepted (42.6%, temp 1.0 now drafts unlike 0.2.36).
  - **Probes** (`probes-strata-0.2.44-gsq-rco-iq3_s-20261229.json`):
    six-problem **6/6 low** (992 completion, 16.750 s, 113.0 tok/s), **5/6
    high** (E=155 vs 115, JSON valid, stop; 1,578 / 16.312 s, 167.1 tok/s),
    **6/6 max** (1,578 / 12.688 s, 164.7 tok/s); tool **2/2** (201/104,
    3.422 s, 114.5 tok/s); CPU vision **4/4** (817/57, TTFT 15.937 s, wall
    16.578 s). `all_available_gates_passed=false` only because high was 5/6.
  - **Default-reserve 64K stall:** request 60,292 tokens stuck at 17,203
    after 1,598.9 s (`prefill_tok_s_mean 10.94`); VRAM 23,921 used / 218 free
    MiB, 100% GPU, 106.6 W; `[pp-pool] prefill chunk 4096 ... 2.32 GiB
    borrowed from 1072 hot slots (1072 evicted, 17%)`, `+64 staging slots`;
    sampler peak 23,946 MiB. Aborted; no completed row. Same failure mode as
    0.2.36 default reserve.
- **Reserve-4.0 256K server + calibrated sweep**
  (`context-sweep-reserve4/context-sweep-20261229-095212.json` + `.md`,
  164.45 s total, `/tokenize` calibration attempt 1 accepted all tiers):
  `reserve 4.000 GiB`, PLAN experts 12.65 (pool 5022) = 19.28 GiB, POOL
  **5,134 hot slots** (12.00 GiB VRAM), pinned RAM 33.16 GiB, READY 19.34
  GiB, load 30.2 s, `nvidia-smi` 20,743 used / 3,396 free MiB; DMTP-5 loaded
  delta 1.093 GiB; speculative decode on (36% experts, 76% hit mass).

| Tier | Actual prompt / fill | Cold prefill & TTFT | Filled decode | Warm +~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---|---:|---|---:|---|
| **64K** | 60,195 / 91.85% | **3,978.0 tok/s**; 15.391 s | 107.0 tok/s | 1.515 s (120.4 tok/s) | 21,319 / 2,820 MiB | **all PASS** |
| **128K** | 120,146 / 91.66% | **3,783.3 tok/s**; 32.031 s | 113.3 tok/s | 1.250 s (137.7 tok/s) | 21,961 / 2,178 MiB | **all PASS** |
| **256K/262K** | 240,707 / 91.82% | **2,861.7 tok/s**; 84.531 s | 120.9 tok/s | 2.922 s (122.3 tok/s) | **23,132 / 1,007 MiB** | **all PASS** |

- **Metrics / sampler:** reserve-4.0 sweep totals 10 requests, 1,265,909
  prompt tokens (827,392 reused), 2,334 output, 1,685 drafts offered /
  1,082 accepted (64.2%); sampler 67 samples, peak GPU 23,227 MiB, peak
  engine VRAM 21,791 MiB, peak WS 3,444.7 MiB, peak private 63,882.3 MiB,
  RAM min available 48,371.7 MiB.
- **Upstream vs local:** upstream 0.2.44 RTX 4090 24 GB IQ3_S at 64K claims
  prefill 3,951, plain decode 161.7, T=1.0 chat 212.0, T=0 drafted 209.0 and
  100% parity. Local prefill matched; local T=1.0 decode 107.0-109.6 was
  **not reproduced** (~50%); plain MTP-off not measured; upstream quality
  99.9% base recovery and parity not re-run. Eval/probes used default
  reserve and sweep used reserve 4.0 (not single-variable). Other four
  GSQ-RCO quants, 4K/32K tiers, 512K/1M, GPU vision, upstream mmproj/mtp
  GGUFs and OpenCode with the new model id were not tested.
- **End state (09:56:07 +07:00):** Strata stopped; ports 18096-18099 free;
  no engine/llama processes; idle VRAM 1,478 used / 22,661 free MiB; RAM
  36,315 used / 94,449 free MiB
  (`results/nemochonk-2026-12/strata-0.2.44-gsq-rco/machine-state-20261229-after-stop.txt`).
  A sibling Muse `muse-chat-q4-32k` server on :18097 that was running at
  task start was stopped for the test and restored afterwards.

## 12. Limitations and untested items

1. **8-bit is not literal uniform 8-bit weights:** `UD-Q8_K_XL` keeps native
   MXFP4 experts and stores non-expert weights in BF16. Only this quant was
   downloaded/tested; Q2/Q3/Q4 quality, speed and memory trade-offs were not
   measured locally, and the upstream KLD "lossless" claim was not re-verified.
2. **RAM pressure dominates this run:** unrelated `kiri-win.exe` held
   ~54 GiB; free physical RAM dropped to ~0.5–1.3 GiB and Windows trimmed
   Kiri's working set. Cold prompt latency (4K TTFT 138.5 s) is a
   page-cache/NVMe effect, not a steady-state speed. `--load-mode none`
   (pinned host experts, advised by llama.cpp's log) was **not tested** because
   it would require ~46 GiB of private host allocations under this pressure.
3. **llama.cpp context sweep is partial by scope:** 4K (2,054 tokens,
   reserve-clamped to 50.15%) and 32K (see §9) were run on a 262,144-context
   server. **64K, 128K and 256K calibrated rows were left `TBD (Not Run)`**
   (the 1M trained context was never attempted) because cached prefill is
   ~160–178 tok/s and the cold first tier took 138 s TTFT under RAM pressure;
   a 256K prompt alone would take ~26 min at the measured cached rate. No
   llama.cpp long-context retrieval claim beyond the tested 32K tier is made.
   Strata Compact has its own sweeps in §11: default-reserve 4K/32K/64K pass;
   128K/256K passed with `NCX_RESERVE_GIB` 3.0/4.0 on fresh servers (default
   reserve stalled at 128K); 512K/1M untested. It is a separate pack, not Q8.
4. **MTP/speculative decoding:** the `UD-Q8_K_XL` shards contain no MTP
   tensors; optional llama.cpp MTP heads (Q8_0 3.53 GB, BF16 5.11 GB) were not
   downloaded, so no llama.cpp MTP measurement exists. Strata DMTP-5 was
   tested in §11: 128K MTP on reserve 3.0 passed (greedy identity 314
   drafted / 183 accepted; sampled temp 1.0 got `draft_n=0`; sweep 3-depth
   pass, 435/712 drafts across eval+sweep); 256K MTP on reserve 4.0 logged
   `speculative decode off` at 33% hot experts; a later single 256K MTP-on
   reserve-3.0 full sweep also passed (240,845 prompt, prefill 2,962.0 tok/s,
   filled decode 71.1, warm greedy 113.0, drafts 441/249 = 56.5%, 3-depth
   pass) with peak VRAM 23,657 / min free 482 MiB. Because headroom is only
   482 MiB, 256K default stays MTP off + reserve 4.0; no controlled
   MTP-on-vs-off A/B, no repeated 256K MTP-on run, and 512K/1M untested.
5. **Other engines:** Unsloth's llama.cpp fork, Unsloth Desktop, Mistral
   native/vLLM and Basalt were not run. Strata 0.2.36 was run only with its
   own Compact `.strata` pack in §11; its shipped engine **rejects** the
   Unsloth Q8 GGUF, so there is no Strata Q8 result or controlled A/B. The
   upstream 255/292/301-of-301 chat-template parity claim and 172 tok/s RTX
   5090 claim are not locally reproduced. Strata v0.2.36's upstream RTX 4090
   128K figures (4,120.4/7,959.3 prefill, 114.84 plain / 210.3 DMTP-5 decode
   on Linux CUDA 12.8) are also not reproduced exactly: local Compact 128K
   with reserve 3.0 measured 3,625.8 tok/s prefill and 72.5 tok/s plain
   decode (MTP off); the MTP-on 128K sweep measured 3,572.9 tok/s prefill,
   103.8 tok/s cold greedy decode and 112.1 tok/s warm greedy decode, and
   152.9 tok/s only on the short greedy identity probe. The 256K MTP-on
   reserve-3.0 sweep measured 2,962.0 tok/s prefill, 71.1 filled / 113.0
   warm greedy decode — far from 210.3 tok/s, on Windows CUDA 13; upstream
   sampling/template caveats remain untested beyond the smoke/tool/vision
   probes here.
6. **Reasoning effort is not free:** six-problem 6/6 required 631 completion
   tokens at `low`, 1,473 at `high`, and 2,424 at `max` (with 4,096 cap);
   `max` was truncated at a 2,048 cap (no final JSON, not a wrong answer). A
   single six-problem suite is not general quality evidence.
7. **Identity behaviour:** at `low` the model denied having reliable
   information about its specific model name/developer; at `max` it said
   "developed by Mistral, with no specific model name provided." This is
   recorded verbatim, not "fixed". The identity gate only checks non-empty
   content/no token leak.
8. **Vision/tool coverage is a smoke test:** one deterministic synthetic PNG
   (4/4) and one two-tool turn (2/2) passed; real screenshots, video (advertised
   `video=true`, untested), more complex tool flows, and larger image token
   budgets (`--image-max-tokens`, default cap 2,116 vs 3,025 supported) were
   not tested. mmproj warmup warns of unsupported CUDA `IM2COL`.
9. **Single-sample / single-config limits:** probes were one sample per arm
   at one seed/temperature; no controlled quant/engine A/B, no partial expert
   offload tuning, no batch/ubatch tuning, no concurrency (`--parallel 1`),
   no `24 GB VRAM` fit variants (e.g. CPU mmproj), and no controlled MTP
   comparison (MTP-on runs are separate suites). OpenCode validation was
   smoke-tier only (single `OK`-style replies at default/#off/#greedy/#max,
   not a coding-agent benchmark) and its early 128K run hit an engine
   `0xC0000409` crash/exhausted restart under peak system commit pressure;
   see §11.
   Strata Compact is a different pack/quant/engine (not a single-variable
   comparison); its max-effort probe scored 5/6, so even one suite is not a
   general quality verdict for either stack.
10. **Machine state:** 128 GB DDR5 runs at 4000 MT/s (not 5200); `FreePhysicalMemory`
    vs `AvailableMBytes` counters differ; VRAM includes desktop (~1.1 GiB);
    RAM numbers are whole-system, not model-attributable.

## 13. Conclusions and recommendations

`UD-Q8_K_XL` **loads and runs correctly on one RTX 4090 24 GB + 128 GB
DDR5** with upstream **llama.cpp b13559**: ready in 28–34 s, **14,966 MiB used
/ 9,173 MiB free VRAM** at 32K and **16,736 / 7,403 MiB** at 262K configured
context, with 56 MXFP4 expert tensors (~46.1 GiB CPU-mapped) in host memory
and non-expert weights + BF16 mmproj on GPU. All five correctness-gate checks
passed; six-problem reasoning was **6/6 at low/high/max** with enough token
budget; one-turn tool calling was **2/2**; synthetic PNG vision was **4/4**.
Warm short-prompt decode is **~25.4 tok/s** (20–27 tok/s across runs), and
filled-context decode was 21.39 tok/s at 4K and 25.58 tok/s at 32K. The main costs are host-RAM
pressure (the unrelated Kiri app plus mmap expert pages drove free RAM near
zero) and slow short-prompt/cold prefill; cached prompt batches reached
~160–178 tok/s. Long-context tiers above 32K are not validated here and long
agent contexts cannot be recommended until tested.

**Recommendation:** keep this repository as the reproducible 8-bit NemoChonk
reference and tooling (`config.local.json` + launch/stop helper + eval/sweep/
probe scripts). For daily 262K coding/agents on this machine, the sibling
Qwen4/Swift audit remains the faster default; for 24 GB long-context long-run
work, re-test only after freeing host RAM/using pinned load mode and measuring
64K–256K. If publishing further claims, fill the `TBD (Not Run)` context rows
rather than extrapolating from 32K.

The calibrated sweep passed both executed tiers (4K and 32K, 3-depth needle all pass) with 178.37 tok/s cold prefill at 32K; 64K–256K and 1M remain `TBD (Not Run)` on llama.cpp (Strata Compact follow-up in §11 passed 128K and 256K with extra `NCX_RESERVE_GIB` headroom).

**Latest Strata verdict (0.2.36):** Strata's shipped `strata-nemochonk` 0.1.88
engine **cannot run the Unsloth/community `UD-Q8_K_XL` GGUF** — `strata
launch --model-path` exits 5 and requires Strata's own `.strata` packs. Its
requantized **Compact** pack (35.53 GiB) loads on the same 24 GB card and is
much faster on warm decode (90.13 tok/s mean vs 25.43 tok/s llama.cpp Q8) with
all 5 eval checks, tools 2/2 and vision 4/4 passing; it scored 5/6 at `max`
on the six-problem suite. Its initial default-reserve long-context run
degraded sharply (64K filled decode 49.9 tok/s; 64K attempt 2 prefill
166.3 s; default-reserve 128K stalled at 28,672/120,444 tokens after 384 s;
256K not completed). **Follow-up showed this was a VRAM-headroom setting:**
default reserve left only ~300 MiB free, with PCIe Gen4 x16 throughout and
0.29 GiB/s H2D; setting `NCX_RESERVE_GIB=3.0` (128K) / `4.0` (256K) on fresh
262,144-context servers made both tiers pass the 3-depth needle gate at
**3,625.8 / 2,744.4 tok/s** prefill and **72.5 / 67.5 tok/s** filled decode
(min free 1,281 / 1,041 MiB). Treat Strata Compact as a **separate,
tunable runtime** — not a validated Q8 replacement or controlled comparison —
with 512K/1M and Ultra still untested; DMTP-5 MTP-on added greedy-only
drafts at 128K and a single 256K MTP-on reserve-3.0 sweep also passed
(240,845 prompt, 3-depth pass) with only 482 MiB free at peak, so default
256K remains MTP off + reserve 4.0. OpenCode
entries for Strata 128K/256K and llama.cpp Q8 32K are configured and
smoke-tested; all servers stopped. Full evidence in §11 and
[engines/strata-0.2.36.md](engines/strata-0.2.36.md).

**Recommendation (updated):** for 32K-class work on this model, Strata
Compact is the faster measured runtime; for 128K/256K on this 24 GB Windows
box it works with extra VRAM reserve (`NCX_RESERVE_GIB=3.0` for 128K,
`4.0` for 256K) but needs that tuning and fresh servers. It still uses a
different quant, and 512K/1M/Ultra are untested; MTP-on is greedy-only at
128K and passed one tight-headroom 256K reserve-3.0 sweep (482 MiB free),
so default 256K stays MTP off + reserve 4.0. For the lossless
`UD-Q8_K_XL` reference keep llama.cpp b13559. For daily 262K coding/agents on
this machine, the sibling Qwen4/Swift audit remains the faster default;
before relying on NemoChonk at long context, verify reserve per tier and wait
for the old engine process to exit before relaunching.

## 14. Artifact index

All llama.cpp raw paths are relative to
`results/nemochonk-2026-12/llamacpp/` unless noted. Strata 0.2.36 paths begin
with `../strata-0.2.36/` (i.e. `results/nemochonk-2026-12/strata-0.2.36/`);
see [engines/strata-0.2.36.md](engines/strata-0.2.36.md). Existing result
files were never modified; new runs add timestamped files.

| Artifact | Contents |
|---|---|
| `provenance-20261221.json` | Machine, model revision/hashes, engine release hashes, launch metadata |
| `machine-state-20261221-preload.txt`, `machine-state-20261221-end.txt` | GPU/RAM/disk/ports snapshots before load and after server stop |
| `models-llamacpp.json`, `props-llamacpp.json` | `/v1/models` and `/props` snapshots (modalities, chat template caps, n_ctx) |
| `launch-nemochonk-q8kxl-ctx32768.json` | Baseline 32K launch config (exact args) |
| `launch-nemochonk-q8kxl-ctx262144-v4.json` | Verbose 262K launch config (`-lv 4`) |
| `load-evidence-verbose-ctx262144.txt` | Tensor/Buffer/placement log excerpt |
| `server-stderr-nemochonk-q8kxl-ctx32768.txt`, `server-stdout-...txt` | Baseline server logs (copy) |
| `server-stderr-nemochonk-q8kxl-ctx262144-v4.txt` | Verbose 262K server log copy 55,151 bytes (trailing whitespace normalized; original remains in gitignored `logs/`) |
| `metrics-ctx32768-final.txt`, `metrics-midrun.txt` | Prometheus metrics snapshots |
| `cross-engine-eval-llamacpp-20261221-062358.json` | Correctness gate + 3x1024 decode raw JSON |
| `probes-llamacpp-20261221-062732.json` | Low/high/max probes (+2048-capped max), tool, vision |
| `probes-llamacpp-max4096-20261221.json` | Max-effort follow-up with 4,096 cap (6/6 + identity) |
| `context-sweep/context-sweep-20261221-063419.json` + `.md` | Calibrated 4K/32K sweep raw + generated summary |
| `sweep-resources-ctx262k.csv` / `-summary.json` | 2-second GPU/RAM sampler during sweep |
| `../strata-0.2.36/scan-q8kxl-strata-0.2.36.json`, `scan-q8kxl-human.txt` | Strata scan of Unsloth shards (`arch=nemochonk`, quant 38, own build) |
| `../strata-0.2.36/launch-plan-q8kxl-unsupported.json`, `launch-q8kxl-refusal.json` / `.txt` | `launch --model-path` exit-5 refusal (packs only) |
| `../strata-0.2.36/launch-compact-32k.json`, `launch-compact-256k.json`, `launch-plan-compact-32k.json`, `choices-compact-*.json` | Compact pack launch configs/choices (no `--kv` arg; `vision-mode cpu`) |
| `../strata-0.2.36/engine-compact-32k.txt`, `engine-compact-32k-final.txt`, `engine-compact-256k.txt`, `engine-compact-256k-all-runs.txt`, `engine-compact-256k-4k-64k-run.txt`, `engine-compact-256k-128k-attempt.txt`, `engine-compact-256k-kvflag-ignored-attempt.txt` | Engine logs copied as `.txt` (32K run; all 262K launches; 4K–64K run + abandoned 128K calibration; fresh 128K attempt; q8_0-ignored launch) |
| `../strata-0.2.36/cross-engine-eval-strata-0.2.36-compact-20261221-080709.json` | Strata Compact correctness gate + 3x1024 decode |
| `../strata-0.2.36/probes-llamacpp-20261221-080805.json` | Strata Compact probes (engine label inside); max 5/6, tools 2/2, CPU vision 4/4 |
| `../strata-0.2.36/context-sweep/context-sweep-20261221-081127.json` + `.md` | Default-reserve calibrated sweep: 4K/32K/64K rows only; 128K incomplete, 256K not run |
| `../strata-0.2.36/context-sweep-reserve3/context-sweep-20261221-090209.json` + `.md` | Headroom follow-up 128K row: 120,444 actual, `NCX_RESERVE_GIB=3.0`, prefill 3,625.8 tok/s, 3-depth pass |
| `../strata-0.2.36/context-sweep-256k-reserve4/context-sweep-20261221-090531.json` + `.md` | Headroom follow-up 256K row: 240,844 actual, `NCX_RESERVE_GIB=4.0`, prefill 2,744.4 tok/s, 3-depth pass |
| `../strata-0.2.36/diag-default-128k-context128k-*`, `diag-reserve3-128k-context128k-*` | Default-reserve 128K stall diagnostics (samples CSV/JSON/engine) and reserve-3.0 same-context cross-check (3,814.6 tok/s) |
| `../strata-0.2.36/engine-compact-256k-reserve3-128k.txt`, `engine-compact-256k-reserve4-256k.txt`, `engine-compact-256k-reserve4-pinned-fail-attempt.txt` | Engine logs for reserve runs and unmeasured pinned-RAM relaunch race |
| `../strata-0.2.36/launch-compact-256k-reserve3.json`, `launch-compact-256k-reserve4.json`, `choices-compact-256k-reserve3.json`, `choices-compact-256k-reserve4.json`, `models-strata-256k-reserve3.json`, `models-strata-256k-reserve4.json`, `metrics-strata-256k-reserve3-after128k.json`, `metrics-strata-256k-reserve4-after256k.json`, `machine-state-strata-20261221-reserve-end.txt` | Reserve run configs/choices/API snapshots and latest end state |
| `../strata-0.2.36/models-strata-32k.json`, `props-strata-32k.json`, `metrics-strata-32k.json`, `metrics-strata-32k-final.json`, `models-strata-256k.json`, `machine-state-strata-20261221-end.txt` | API snapshots and earlier end machine state |
| `../strata-0.2.36/strata-version.txt`, `strata-engines.txt`, `strata-doctor.txt`, `update-check-v0.2.36.json` | Strata 0.2.36 version/engine/doctor/update evidence |
| `../strata-0.2.36/mtp-eval/`, `mtp-sweep-128k/`, `launch-compact-128k-mtp*.json`, `choices-compact-128k-mtp*.json`, `models-strata-128k-mtp*.json`, `metrics-strata-128k-mtp-*.json`, `engine-compact-128k-mtp-*.txt`, `server-compact-128k-mtp-*.txt`, `launch-compact-256k-mtp-reserve4.json`, `engine-compact-256k-mtp-*.txt` | DMTP-5 follow-up eval/128K sweep, OpenCode 128K MTP-on smoke (clean and crash/restart) and 256K MTP-off smoke/caveat artifacts |
| `../strata-0.2.36/mtp-sweep-256k-reserve3/context-sweep-20261221-104426.json` + `.md`, `launch/choices-compact-256k-mtp-reserve3-full.json`, `models-strata-256k-mtp-reserve3-full.json`, `metrics-strata-256k-mtp-reserve3-{before,after}-sweep.json`, `engine/server-compact-256k-mtp-reserve3-full.txt`, `machine-state-20261221-256k-mtp-end.txt` | 256K MTP-on reserve-3.0 full sweep (single run, 3-depth pass, 240,845 prompt, 482 MiB min free) and end state |
| `../strata-0.2.36/engine/server-compact-256k-mtp-opencode-greedy.txt`, `metrics-strata-256k-mtp-after-opencode-greedy.json`, `models-strata-256k-mtp-opencode-greedy.json`, `../opencode-smoke/opencode-256k-mtp-validation.txt`, `../opencode-smoke/machine-state-20261221-256k-mtp-opencode-end.txt`, `engine/server-compact-256k-mtp-opencode-256k-mtp-model.txt`, `metrics-strata-256k-mtp-after-opencode-256k-mtp-model.json`, `opencode-256k-mtp-model-validation.txt` | `256k-mtp` launcher + OpenCode `#greedy` and dedicated `nemochonk-compact-256k-mtp` model live smokes (OK, exit 0, drafts 28/18 and 32/20 / 28/19) and end states |
| `../opencode-smoke/llamacpp-q8kxl-32k-launch.json`, `llamacpp-q8kxl-32k-stderr.txt`, `opencode-validation.txt`, `machine-state-20261221-opencode-end.txt` | llama.cpp Q8 OpenCode smoke launch/server log, OpenCode config validation and final machine state |
| `../strata-0.2.44-gsq-rco/model-provenance.json`, `sha256-model-verification.json`, `strata-version.txt`, `strata-engines.txt`, `engine-version.txt`, `engine-build.json`, `update-v0.2.44.txt`, `update-check-v0.2.44.json` | Strata 0.2.44 / `strata-nemochonk` 0.1.96 provenance and GSQ-RCO-IQ3_S file hash/size verification |
| `../strata-0.2.44-gsq-rco/cross-engine-eval-strata-0.2.44-gsq-rco-iq3_s-20261229-091935.json`, `probes-strata-0.2.44-gsq-rco-iq3_s-20261229.json`, `launch-gsq-rco-iq3_s-256k.json`, `choices-gsq-rco-iq3_s-256k.json`, `engine-gsq-rco-iq3_s-256k.txt`, `server-gsq-rco-iq3_s-256k.txt`, `models/props/health/metrics-*.json` | Default-reserve eval 5/5, probes, launch/logs/API snapshots |
| `../strata-0.2.44-gsq-rco/context-sweep-reserve4/context-sweep-20261229-095212.json` + `.md`, `context-sweep/sweep-resources-gsq-rco-iq3_s-256k-reserve4.{csv,json}`, `launch/choices/engine/server-gsq-rco-iq3_s-256k-reserve4.*`, `metrics-...-reserve4-after-sweep.json` | Relaunched `NCX_RESERVE_GIB=4.0` 256K server and 64K/128K/256K calibrated sweep (all 3-depth pass) + sampler |
| `../strata-0.2.44-gsq-rco/engine/server-gsq-rco-iq3_s-256k-default-64k-stall.txt`, `metrics-...-default-64k-stall.json`, `health-...-stall.json`, `gpu-stall-snapshot-20261229.txt`, `context-sweep/sweep-resources-gsq-rco-iq3_s-256k.{csv,json}` | Default-reserve 64K stall evidence (17,203/60,292 tokens after ~1,600 s, ~218 MiB free) |
| `../strata-0.2.44-gsq-rco/scan-q8kxl-strata-0.2.44.*`, `launch-plan-q8kxl-strata-0.2.44.txt`, `machine-state-20261229-*.txt` | Unsloth Q8 still refused on 0.2.44 (exit 5) and machine-state snapshots |
| `../cross-engine-eval-...` sibling paths | See repository map in [README.md](../README.md) |

Scripts: `nemochonk.ps1` (one-file OpenCode launcher),
`scripts/start_nemochonk.ps1`, `stop_nemochonk.ps1`,
`config-resolve.ps1`, `config.example.json`, `run_cross_engine_eval.py`,
`run_context_sweep.py` (now supports `--fallback-scale` for engines without
`/tokenize`), `nemochonk_probes.py`, `sample-resources.ps1`,
`make_vision_asset.py`. Gitignored local artifacts: `scripts/config.local.json`,
`logs/` (server logs, PID, launch JSON). OpenCode config stays outside the
repo at `C:\Users\MSI\.config\opencode\opencode.jsonc` (local backups kept
alongside it). No models or engine binaries are tracked; model weights/Strata
packs stay outside the repo (`D:\Strata0236\data\models\nemochonk\`).
