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
  RAM/page-cache bandwidth (plus cold NVMe page-in), not GPU compute. MTP,
  other engines, upstream KLD "lossless" verification, the Unsloth fork
  301/301 template-parity claim and 172 tok/s RTX 5090 claim were not tested
  or reproduced.

**Bottom line:** a valid, reproducible 8-bit NemoChonk testbed on a 24 GB RTX
4090 + 128 GB RAM, with good warm decode (~25 tok/s) and passing smoke/tool/
vision/short-context checks, but heavy host-RAM reliance, slow cold/short
prompt prefill, and unvalidated long-context (>32K) performance. For daily
262K coding work the sibling Qwen4/Swift stack remains faster on this PC.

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

## 11. Limitations and untested items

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
3. **Context sweep is partial by scope:** 4K (2,054 tokens, reserve-clamped
   to 50.15%) and 32K (see §9) were run on a 262,144-context server. **64K,
   128K and 256K calibrated rows were left `TBD (Not Run)`** (the 1M trained
   context was never attempted) because cached prefill is ~160–178 tok/s and
   the cold first tier took 138 s TTFT under RAM pressure; a 256K prompt alone
   would take ~26 min at the measured cached rate. No long-context retrieval
   claim beyond the tested 32K tier is made.
4. **MTP/speculative decoding not tested:** the `UD-Q8_K_XL` shards contain no
   MTP tensors; optional MTP heads (Q8_0 3.53 GB, BF16 5.11 GB) were not
   downloaded. No `accepted/offered` measurements exist for this audit.
5. **Only upstream llama.cpp b13559 tested:** Unsloth's llama.cpp fork,
   Unsloth Desktop, Mistral native/vLLM, Strata and Basalt were not run. The
   upstream 255/292/301-of-301 chat-template parity claim and the 172 tok/s
   RTX 5090 claim are not locally reproduced; upstream sampling/template
   caveats remain untested beyond the smoke/tool/vision probes here.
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
   no `24 GB VRAM` fit variants (e.g. CPU mmproj), and no MTP comparison.
10. **Machine state:** 128 GB DDR5 runs at 4000 MT/s (not 5200); `FreePhysicalMemory`
    vs `AvailableMBytes` counters differ; VRAM includes desktop (~1.1 GiB);
    RAM numbers are whole-system, not model-attributable.

## 12. Conclusions and recommendations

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

The calibrated sweep passed both executed tiers (4K and 32K, 3-depth needle all pass) with 178.37 tok/s cold prefill at 32K; 64K–256K and 1M remain `TBD (Not Run)`.

## 13. Artifact index

All raw paths are relative to `results/nemochonk-2026-12/llamacpp/` unless
noted. Existing result files were never modified; new runs add timestamped
files.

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
| `../cross-engine-eval-...` sibling paths | See repository map in [README.md](../README.md) |

Scripts: `scripts/start_nemochonk.ps1`, `stop_nemochonk.ps1`,
`config-resolve.ps1`, `config.example.json`, `run_cross_engine_eval.py`,
`run_context_sweep.py`, `nemochonk_probes.py`, `sample-resources.ps1`,
`make_vision_asset.py`. Gitignored local artifacts: `scripts/config.local.json`,
`logs/` (server logs, PID, launch JSON). No models or engine binaries are
tracked.
