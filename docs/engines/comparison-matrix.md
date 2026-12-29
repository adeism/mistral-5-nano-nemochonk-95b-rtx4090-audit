# Engine & Option Comparison Matrix — Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview) on RTX 4090 (24 GB)

This reference separates **local measurements in this repository** from
**upstream claims** and explicit **`TBD (Not Run)`** cells. Executed locally:
upstream **llama.cpp b13559** with Unsloth **`UD-Q8_K_XL`**; **Strata
0.2.36 / `strata-nemochonk` 0.1.88** with its own **Compact `.strata` pack**
(requantized; §2.2), including a DMTP-5 MTP follow-up (128K greedy-only
drafts; a later single 256K MTP-on reserve-3.0 sweep also passed with tight
482 MiB free, while default 256K MTP stays off) and OpenCode smoke
validation; and **Strata 0.2.44 / `strata-nemochonk` 0.1.96** with the
official ISTA-DASLab **GSQ-RCO-IQ3_S** GGUF (§2.3; 64K/128K/256K passed with
`NCX_RESERVE_GIB=4.0`; default reserve stalled at 64K). Unsloth `UD-Q8_K_XL`
is still refused by Strata 0.2.44 (exit 5). The Unsloth llama.cpp
fork, Unsloth Desktop, native vLLM/Mistral, Basalt, Ultra `.strata`, other
GSQ-RCO quants, llama.cpp MTP heads and other quantizations were not tested
here.

Sources:

- [Full audit](../full-audit.md)
- [llama.cpp engine detail](llama-cpp.md)
- [Unsloth Mistral 5 Nano (NemoChonk 95B) guide](https://unsloth.ai/docs/models/mistral-5-nemochonk)
  and [model card / GGUF README](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)
  (upstream claims, not local measurements)
- Upstream llama.cpp PRs: [#35028](https://github.com/ggml-org/llama.cpp/pull/35028)
  (NemoChonk Nano/Flash support, merged 2026-12-17) and
  [#35052](https://github.com/ggml-org/llama.cpp/pull/35052) (built-in MTP,
  merged 2026-12-18)
- Raw evidence (llama.cpp): `results/nemochonk-2026-12/llamacpp/`
- [Strata 0.2.36 check and Compact pack test](strata-0.2.36.md); raw evidence:
  `results/nemochonk-2026-12/strata-0.2.36/`; upstream release notes:
  <https://github.com/Niko1221/Strata/releases/tag/v0.2.36> (not local proof)
- [Strata 0.2.44 GSQ-RCO-IQ3_S follow-up](strata-0.2.44-gsq-rco.md); raw
  evidence: `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`; upstream
  release notes: <https://github.com/Niko1221/Strata/releases/tag/v0.2.44>
  (not local proof); HF model card:
  <https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF>
  (upstream quality/claims, not local proof)
- Sibling audits on the same RTX 4090: [Muse Glimmer 1.5 30B](https://github.com/adeism/muse-glimmer-1.5-30b-rtx4090-audit),
  [Qwen4-35B-A3B](https://github.com/adeism/qwen4-35b-a3b-rtx4090-audit),
  [DeepSeek-V4.1-Flash-1214](https://github.com/adeism/deepseek-v4.1-flash-1214-rtx4090-audit)

---

## 1. Support and Readiness Matrix

| Dimension | `llama.cpp` b13559 (this repo) | Unsloth llama.cpp fork | Unsloth Desktop / native vLLM | Other local engines (Strata 0.2.36 and 0.2.44 live; Basalt not tested) |
|---|---|---|---|---|
| **Upstream support** | Upstream official release **b13559** (`1.2.0-dev`, commit `6a72ead81`, Clang 22.1.8, Windows x86_64 CUDA 12.4) includes NemoChonk architecture support via merged PR #35028 (2026-12-17); built-in MTP via PR #35052 (2026-12-18). | Unsloth model card says their fork's chat-template changes fix template parity from 292/301 to 301/301 against `mistral_common`; **not independently verified here**. | Upstream guide lists Unsloth Desktop and standard llama.cpp; model card lists H100/H200 (FP8) as reference hardware and claims **172 tok/s on RTX 5090** in Unsloth Desktop. **Upstream claim, not local**. | **Strata 0.2.36** (`strata-nemochonk` **0.1.88**) has a NemoChonk engine but **rejects community/Unsloth GGUF**, including `UD-Q8_K_XL`, with an explicit error; it reads only Strata `.strata` packs (`Compact` 35.53 GiB / `Ultra` 47.22 GiB). `strata scan` reads `arch=nemochonk`, `quant=38`, `complete`, `custom=true`; `launch --model-path` exits 5. Raw: `scan-q8kxl-*`, `launch-q8kxl-*`. **Strata 0.2.44** (`strata-nemochonk` **0.1.96**) adds the five official ISTA-DASLab **GSQ-RCO GGUFs** (IQ3_S live-tested in §2.3) plus `.strata` packs, but still refuses Unsloth `UD-Q8_K_XL` (exit 5; `scan-q8kxl-strata-0.2.44.*`, `launch-plan-q8kxl-strata-0.2.44.txt`). |
| **Model format / quant tested** | Unsloth `UD-Q8_K_XL` 2 shards: 49,963,182,176 + 8,061,577,568 bytes = **58,024,759,744 bytes (54.04 GiB / 58.02 GB decimal)**; MXFP4 experts kept + BF16 non-expert; plus `mmproj-BF16.gguf` 3,375,479,264 bytes. | `TBD (Not Run)` | Upstream lists Q2/Q3/Q4/Q8 table: `UD-Q8_K_XL` 58.02 GB lossless, memory 64 GB+; **upstream estimate only**. | Strata-native requantized packs: **Compact** `NemoChonk-Nano-95B-A7B-Compact.strata` 38,153,666,560 bytes (35.53 GiB; part of experts recoded to 3/2 bits) + **Vision** 1,742,110,720 bytes (1.62 GiB) downloaded and tested on CPU; **DMTP-5** 1,075,544,064 bytes (1.00 GiB, SHA-256 verified) downloaded and tested in the MTP follow-up; Ultra 50,699,124,736 bytes (47.22 GiB) not tested. Not the Unsloth `UD-Q8_K_XL` weights. |
| **Native runtime on 24 GB RTX 4090 + 128 GB RAM** | **Measured** with routed experts kept on CPU (`--n-cpu-moe 999`) and non-expert weights + BF16 mmproj on GPU; see §2. | `TBD (Not Run)` | Upstream does not publish RTX 4090 24 GB numbers; **not measured here**. | **Measured:** Strata 0.2.36 + `strata-nemochonk` 0.1.88, Compact 32K configured: load 17.2 s, VRAM 23,535 used / 604 free MiB; eval **5/5**, decode **90.13 tok/s** mean (3 x 1,024); tool 2/2; CPU vision 4/4; six-problem low/high 6/6, **max 5/6 (`D=1060`)**. No controlled A/B vs llama.cpp Q8 (different pack/quant). |
| **Vision (`mmproj`) support** | **Yes, measured locally:** `mmproj-BF16.gguf` on CUDA0 (`/props` reports vision=true and video=true; video not tested). Synthetic PNG QA **4/4** (code `48217`, red circle, blue square, green triangle) with 817 prompt tokens, 45 completion tokens, 9.234 s TTFT, 10.812 s wall. Warmup warns of an unsupported CUDA mmproj op (`IM2COL` f32) and suboptimal projector performance; image tokens are capped at 2,116 by default. | `TBD (Not Run)` | Upstream says text + image input supported; model card lists multimodal text+image. | **Yes via Strata Vision shard on CPU** (`--vision cpu`; engine log 1.75 GiB RAM, VRAM 0): synthetic PNG QA **4/4** (`48217`, circle/square/triangle), 817 prompt / 60 completion, 87.9 tok/s decode, **12.047 s TTFT / 12.719 s wall**. Upstream `--vision-mode auto` would use GPU on 24 GB; not tested here. Video not tested. |
| **Reasoning effort** | Template supports `low`/`high`/`max` via `chat_template_kwargs.reasoning_effort`; six-problem suite **6/6** at all three arms when given enough output budget: `low` 631 completion tokens / 30.735 s, `high` 1,473 / 58.578 s, `max` 2,424 / 92.954 s (max run with 4,096 cap; a 2,048 cap truncated `max` mid-reasoning). Identity observed low `"I’m an AI assistant, but I don’t have reliable information about my specific model name or developer."`, max `"I’m an AI assistant developed by Mistral, with no specific model name provided."` | `TBD (Not Run)` | Upstream: low/high(default)/max. | Strata API accepts top-level `reasoning_effort`: `low`/`high` 6/6; `max` **5/6** (`D=1060` vs expected `385`, JSON valid, finish `stop`; 1,590 completion tokens, 16.890 s). `off`/`none` supported by engine alias table but not tested. Reasons/effort names low/high/max match the model template. |
| **Tool calling** | **Yes, measured 2/2:** one turn called `get_weather({"city":"Tokyo","unit":"celsius"})` and `read_file({"path":"README.md"})`; 201 prompt / 67 completion tokens, 4.078 s TTFT, 25.89 tok/s decode, 6.594 s wall, finish `tool_calls`. The embedded template advertises parallel tool calls and typed content. | `TBD (Not Run)` | Upstream says supports tool calling. | **Yes, measured 2/2:** one turn called `get_weather({"city":"Tokyo","unit":"celsius"})` and `read_file({"path":"README.md"})`; 201 prompt / 92 completion, TTFT 0.500 s, 83.8 tok/s decode, 1.578 s wall, finish `tool_calls`. `/props` advertises tools and parallel tool calls. |
| **MTP / speculative decoding** | **Not tested.** `UD-Q8_K_XL` shards contain no MTP tensors; optional separate MTP GGUFs listed upstream (Q8_0 3.53 GB / BF16 5.11 GB) not downloaded. Built-in MTP support exists in b13559 per PR #35052. | `TBD (Not Run)` | Upstream lists optional MTP files for speculative decoding; not measured here. | **DMTP-5 measured (128K MTP on, reserve 3.0):** 1.00 GiB shard loaded `512/512 experts` (delta 1.070 GiB, `mtp=1`, POOL 5,184 = 36%). Drafts are **greedy-only**: eval 5/5 with identity temp 0 **152.9 tok/s**, **314 drafted / 183 accepted (58.3%)**; temp 1.0 probes/decode got `draft_n=0` (80.0 / 83.1 / 83.2 tok/s, mean 82.1). 128K sweep passed 3-depth needle: 120,445 prompt (91.89%), prefill 3,572.9 tok/s / TTFT 34.063 s, filled decode 77.1 (`draft_n=0`), warm greedy 112.1 (282/175 drafts); metrics 435/712 accepted (61.1%) across eval+sweep. **256K MTP on + reserve 4.0** loaded DMTP-5 but only 4,706 hot slots (33%) and logged `speculative decode off`; two earlier reserve-3.0 attempts hit pinned-RAM failure (unmeasured). A later fresh **256K MTP-on reserve-3.0** single run passed: POOL 5,184 (36%), 240,845 prompt (91.88%), prefill **2,962.0 tok/s** / TTFT **81.766 s**, filled decode **71.1**, warm greedy **113.0 tok/s**, cold drafts 128/76 + warm 313/173, metrics 441/249 accepted (56.5%), 3-depth all pass, VRAM peak 23,657 / min free **482 MiB** (tight; default 256K stays MTP off + reserve 4.0). OpenCode default temp 1.0 gets 0 drafts; `#greedy` variant got 10/6 drafts on 128K, and 256K now also has a dedicated `nemochonk-compact-256k-mtp` model (base greedy/temp 0; variants carry temp 0) + launcher profile `256k-mtp`: direct base `OK` exit 0 (12.1 s, drafts 32/20 on main request), launcher `ask -Mode 256k-mtp` `OK` exit 0 (19.7 s, drafts 28/19); 3-depth sweep pass; accepted 482 MiB margin risk; earlier `256k#greedy` live check 28/18. Upstream RTX 4090 Compact 128K 114.84 plain / 210.3 DMTP-5 (Linux, CUDA 12.8) not reproduced. |
| **Context** | Trained 1,048,576. 32,768 configured for baseline eval/probes and calibrated **4K** (2,054 actual, 50.15% reserve-clamped) + **32K** (30,160 actual, 92.04%) sweep rows; both pass the 3-depth 10/50/90% needle gate with `cache_n=0` on cold prompts: 4K cold prefill 14.84 tok/s (TTFT 138.453 s, page-in), filled decode 21.39, warm +877 TTFT 8.172 s; 32K cold prefill 178.37 tok/s (TTFT 169.188 s), filled decode 25.58, warm +861 TTFT 5.484 s; VRAM peak/min free 16,769/7,370 MiB. Configured 262,144 verbose server loaded (27.99 s, VRAM 16,736/7,403 MiB) but **64K / 128K / 256K and 1M `TBD (Not Run)`** on llama.cpp (cached prefill ~178 tok/s alone implies ~23 min for 256K; see [full audit](../full-audit.md)). | `TBD (Not Run)` | Upstream lists 1,048,576 max context; not independently verified. | Compact 32,768 configured eval/probes and 262,144 configured sweep server: calibrated **4K/32K/64K pass** 3-depth needle - actual prompts **2,053** (50.12% reserve-clamped), **30,127** (91.94%), **60,259** (91.95%); cold prefill **3,696.4 / 4,753.7 / 363.4 tok/s** (TTFT 0.609 / 6.516 / 166.297 s); filled decode **91.5 / 90.5 / 49.9 tok/s**; warm append TTFT **0.719 / 0.687 / 9.969 s**; VRAM peak/min free 23,867 / 272 MiB. **128K attempt incomplete; 256K not completed; 1M untested** (`TBD (Not Completed)`). Headroom follow-up with `NCX_RESERVE_GIB=3.0` (128K) / `4.0` (256K) on fresh 262,144-context servers completed both tiers (120,444 / 240,844 prompt, both 3-depth pass); the MTP follow-up sweep passed 128K at 120,445 prompt with DMTP-5, and a later single 256K MTP-on reserve-3.0 sweep passed at 240,845 prompt (min free 482 MiB, tight). 512K/1M untested. 64K attempt 2 showed a long-prompt slowdown (pp-pool PCIe 1.18 GiB/s); not extrapolated. See [strata-0.2.36.md](strata-0.2.36.md). |
| **License** | Mistral 5 Ecosystem Open-Weight License (Mistral/NVIDIA; weights not redistributed). Repository code MIT / reports CC BY 4.0. | Same model license; fork code under its own license. | Same model license. | Mistral 5 Ecosystem Open-Weight License applies to the model and Strata packs; Strata terminal/engine software has its own license; weights not redistributed here. Full live results in [strata-0.2.36.md](strata-0.2.36.md). |

---

## 2. Local Measurements

### 2.1 llama.cpp b13559 + `UD-Q8_K_XL` (this audit baseline)

All rows below are local measurements on the reference RTX 4090 24 GB +
128 GB machine (Windows 11, driver 616.92, i9-13900K, RAM at 4000 MT/s, with
unrelated Kiri holding ~54 GiB). Only one quant (`UD-Q8_K_XL`) and one engine
(llama.cpp b13559) were tested, so this is **not** a controlled quant or
cross-engine A/B; upstream Unsloth claims are listed separately in §3.

| Dimension | Measured result (`llama.cpp` b13559, `UD-Q8_K_XL`) |
|---|---|
| Launch / placement | `--ctx-size 32768` baseline: ready **33.99 s**, VRAM **14,966 used / 9,173 free MiB**. Verbose `--ctx-size 262144 -lv 4`: ready **27.99 s**, VRAM **16,736 / 7,403 MiB**; logs show **41/41 layers offloaded to GPU**, CPU-mapped model buffers **45,696.00 + 1,536.00 MiB**, CUDA0 model buffer **8,086.37 MiB**, KV buffers **1,088.01 + 272.00 MiB**, compute **1,634.01 MiB** CUDA0 + 286.02 MiB host, mmproj **3,219.09 MiB** on CUDA0. Routed experts stayed in host memory via `--n-cpu-moe 999`; `--load-mode auto` (mmap). |
| Correctness gate (`run_cross_engine_eval.py`, `low`, temp 1.0, max 1024, `cache_n=0`) | **All 5 checks pass** (`all_checks_passed=true`): identity content non-empty/no special-token leak (observed `"I’m an AI assistant, but I don’t have reliable information about my specific model name or developer."`); `17x23=391`; strict JSON valid 3-object array exact keys; `is_prime` local **6/6**; 3 decode runs passed. |
| Baseline decode (3 x 1,024 tokens, unique nonces, `cache_prompt:false`) | **23.81 / 26.13 / 26.36 tok/s**, mean **25.43 tok/s** (range 23.81–26.36, sample SD 1.41); walls 47.922 / 40.906 / 40.453 s; all `finish_reason=length`; completion 1,024 each. First cold 256-token request after load: **9.71 tok/s** (cold page-in caveat). |
| Short prompt prefill (small probes) | 201–817 prompt tokens: **50.0–89.2 tok/s** (TTFT 4.08–9.23 s) for tool/vision probes; 30–82 prompt tokens: 5.8–55.2 tok/s (TTFT 0.64–14.13 s) depending warm-up/cache; short prompt prefill is memory-bandwidth-bound. |
| Reasoning suite (six problems, exact JSON) | **6/6 at `low`, `high`, `max`** when enough output budget: low 631 completion / 30.735 s / 44.01 tok/s prefill / 25.14 tok/s decode; high 1,473 / 58.578 s / 78.70 / 26.56; max 2,424 / 92.954 s / 100.99 / 26.78 (4,096 cap). Initial max with 2,048 cap truncated mid-reasoning (0/6 only because no final JSON). |
| Identity across efforts | `low` 667 completion tokens, 25.844 s: `"I’m an AI assistant, but I don’t have reliable information about my specific model name or developer."`; `max` 408 tokens, 16.218 s: `"I’m an AI assistant developed by Mistral, with no specific model name provided."` |
| Tool calling | **2/2**: 201 prompt / 67 completion, 6.594 s, finish `tool_calls`; calls `get_weather({"city":"Tokyo","unit":"celsius"})` and `read_file({"path":"README.md"})`. |
| Vision (synthetic PNG) | **4/4**: 817 prompt / 45 completion, 10.812 s, 89.21 tok/s prefill, 27.05 tok/s decode; output JSON code `48217`, red circle, blue square, green triangle. `mmproj-BF16.gguf` loaded on CUDA0 with an `IM2COL` unsupported-op warning. |
| Context sweep (calibrated 4K and 32K on 262,144-context server) | **4K:** 2,054 actual / 50.15% reserve-clamped, cold prefill **14.84 tok/s** / TTFT **138.453 s** (page-in), filled decode **21.39 tok/s** (256, length), warm +877 TTFT **8.172 s** / 108.52 tok/s, 3-depth needle **all pass**, VRAM 16,769/7,370 MiB. **32K:** 30,160 actual / 92.04%, cold prefill **178.37 tok/s** / TTFT **169.188 s**, filled decode **25.58 tok/s** (213, stop), warm +861 TTFT **5.484 s** / 160.74 tok/s, 3-depth needle **all pass**, VRAM 16,769/7,370 MiB. **64K / 128K / 256K: TBD (Not Run)**. Raw: `context-sweep-20261221-063419.json` (+ `.md`, `sweep-resources-ctx262k.*`). |
| Memory / caveats | Before load: 93,296 MiB RAM used / 37,468 MiB free (Kiri 54.29 GiB WS). During tests free physical RAM dipped to ~8.7 GiB, later ~1.3 GiB, and Windows `AvailableMBytes` ~490–500 MiB; llama-server working set reached ~50.9 GiB. `load_mode=auto` warned CPU tensor overrides with mmap are slower than `--load-mode none` (pinned variant not tested). |

---

### 2.2 Strata 0.2.36 + Compact `.strata` pack (separate pack/quant — **not** controlled A/B)

Tested 2026-12-21 in isolated `D:\Strata0236` (Strata **v0.2.36**, terminal
build **0.1.87**, `strata-nemochonk` **0.1.88** Windows CUDA 13) on the same
RTX 4090 24 GB + 128 GB machine; port 18096, API key `local`, `--parallel 1`,
`--tune skip`, `--vision cpu`. **Compact is a different, Strata-requantized
pack (35.53 GiB)**, not the Unsloth `UD-Q8_K_XL`; treat all comparisons with
§2 as cross-pack/cross-engine indicative only. The initial default-reserve
sweep passed 4K/32K/64K and stalled at 128K/256K; the headroom follow-up with
`--set NCX_RESERVE_GIB=3.0` (128K) and `4.0` (256K) on fresh 262,144-context
servers completed and passed both tiers (see Context/Caveats rows). A further
follow-up tested the 1.00 GiB **DMTP-5** drafter (128K MTP on, greedy-only;
default 256K stays MTP off + reserve 4.0, while a later single 256K MTP-on
reserve-3.0 sweep also passed with tight 482 MiB free VRAM) and smoke-tested
OpenCode entries for Strata 128K/256K and llama.cpp Q8 32K. Full detail:
[strata-0.2.36.md](strata-0.2.36.md); raw evidence:
`results/nemochonk-2026-12/strata-0.2.36/` and
`results/nemochonk-2026-12/opencode-smoke/`.

| Dimension | Measured result (Strata 0.2.36 Compact) |
|---|---|
| GGUF compatibility | `strata scan` reads `UD-Q8_K_XL` metadata (`nemochonk`, quant 38) but `launch --model-path` **refuses**: engine reads `.strata` packs only. No Q8 GGUF result on Strata. |
| Load / placement (32K) | Load 17.2 s; plan `context 0.78 + trunk 4.33 + state 0.04 + scratch 2.29 + experts 15.46 (pool 4967) = 22.90 GiB of 23.28 GiB`; **6,738 hot expert slots**, **pinned RAM 30.48 GiB** + pageable 0.24 GiB; vision CPU 1.75 GiB RAM. `nvidia-smi`: **23,535 used / 604 free MiB**. |
| Correctness gate (`low`, top-level effort, max 1024) | **5/5 pass**: identity `"I’m an AI assistant, but I don’t have reliable details about my specific model or developer."`; `17x23=391`; strict JSON valid 3 objects exact keys; `is_prime` **6/6**; decode passed. All `cache_n=0`. |
| Decode 3 x 1,024 tokens | **90.6 / 89.7 / 90.1 tok/s** (mean **90.13**, sample SD 0.45), walls 11.578 / 11.657 / 11.656 s, finish `length`; 3.54x llama.cpp Q8 mean cross-pack. |
| Six-problem reasoning | **6/6** at `low` (1,298 completion, 14.484 s) and `high` (1,589, 17.157 s); **5/6** at `max` (1,590, 16.890 s; `D=1060` wrong, JSON valid, `stop`). |
| Tool calling / vision | Tools **2/2** (1.578 s); synthetic PNG vision **4/4** on **CPU** encoder (12.719 s; 12.047 s TTFT; 817 prompt / 60 completion). |
| Context sweep (262,144 configured) | **Default reserve (0.375 GiB) initial run:** **4K** 2,053 actual / 50.12% (reserve-clamped; 2 calibration attempts), prefill **3,696.4 tok/s** TTFT 0.609 s, filled decode **91.5**, warm +1,006 TTFT 0.719 s, 3-depth pass, VRAM 23,500 / 639 MiB. **32K** 30,127 / 91.94%, prefill **4,753.7 tok/s** TTFT 6.516 s, filled decode **90.5**, warm +995 TTFT 0.687 s, pass, VRAM 23,772 / 367 MiB. **64K** 60,259 / 91.95%, prefill **363.4 tok/s** TTFT 166.297 s (attempt 1 at 56,937 tokens fast: 18.219 s; attempt 2 slow), filled decode **49.9**, warm +982 TTFT 9.969 s, pass, VRAM 23,867 / 272 MiB. Default-reserve 128K stalled (Caveats); 256K not completed. **Headroom follow-up (fresh 262,144-context servers, same sweep protocol):** **128K** with `NCX_RESERVE_GIB=3.0`: 120,444 / **91.89%**, prefill **3,625.8 tok/s** TTFT **33.547 s**, filled decode **72.5**, warm TTFT **1.125 s** decode 91.0, VRAM 22,858 / 1,281 MiB, 3-depth **PASS**. **256K** with `NCX_RESERVE_GIB=4.0`: 240,844 / **91.87%**, prefill **2,744.4 tok/s** TTFT **88.250 s**, filled decode **67.5**, warm TTFT **3.281 s** decode 81.5, VRAM 23,098 / 1,041 MiB, 3-depth **PASS**. **MTP follow-up 128K** with DMTP-5 (reserve 3.0, MTP on, greedy-only drafts) also passed: 120,445 / **91.89%**, prefill **3,572.9 tok/s** TTFT **34.063 s**, filled decode **77.1** (`draft_n=0`), warm **112.1** (282/175 drafts), VRAM 22,548 / 1,591 MiB, 3-depth **PASS**. **512K/1M untested.** |
| MTP (DMTP-5) + OpenCode smoke | **128K MTP on, reserve 3.0:** DMTP-5 loaded 512/512 experts (delta 1.070 GiB), POOL 5,184 (36%), READY 19.99 GiB, `nvidia-smi` 21,186 / 2,953 MiB, metrics `mtp=1`. Eval 5/5: greedy identity 152.9 tok/s, 314 drafted / 183 accepted (58.3%); temp 1.0 probes/decode 80.0 / 83.1 / 83.2 tok/s with `draft_n=0`. Sweep 128K: 120,445 prompt (91.89%), prefill 3,572.9 tok/s / TTFT 34.063 s, filled decode 77.1 (`draft_n=0`), warm 112.1 (282/175 drafts), VRAM peak 22,548 / min free 1,591 MiB, 3-depth all pass; eval+sweep 435/712 (61.1%). **256K MTP on + reserve 4.0:** POOL 4,706 (33%) → `speculative decode off`; two reserve-3.0 attempts hit pinned-RAM fallback (unmeasured). Later single **256K MTP-on reserve-3.0 full sweep:** POOL 5,184 (36%), DMTP-5 loaded, prefill 2,962.0 tok/s, TTFT 81.766 s, filled decode 71.1 (`draft_n=0`), warm 113.0 (313/173 drafts), 3-depth all pass, 441/249 drafts (56.5%), VRAM peak 23,657 / min free **482 MiB** (tight; default 256K stays MTP off + reserve 4.0). **OpenCode:** `strata-nemochonk/nemochonk-compact-128k` (MTP-on; default/#off OK with 0 drafts, `#greedy` 10/6 drafts), `nemochonk-compact-256k` (MTP-off, default/#off OK, recommended for default temp 1.0), `llamacpp-nemochonk/nemochonk-q8kxl-32k` (default/#max OK, ~24 tok/s decode, ~155-159 tok/s prefill on 19K prompt). `opencode debug config`/`models`/`reload` passed; all servers stopped. Later `256k-mtp` profile + OpenCode 256K `#greedy` live smoke: OK, exit 0, drafts 28/18 (64.3%); later dedicated `nemochonk-compact-256k-mtp` model live: base no-variant OK 12.1 s drafts 32/20, launcher ask OK 19.7 s drafts 28/19; server left running as found. |
| Caveats | **Default-reserve VRAM headroom was the long-context blocker:** default reserve left only ~300 MiB free at 128K; fresh `--context 128k` re-test stalled at 28,672/120,444 tokens after 383.7 s (engine 0.29 GiB/s, 50,597 copies; 296–349 MiB free, PCIe Gen4 x16 throughout, 108.5–125.7 W). Raising reserve fixed it: 128K off `3.0` (451.26 GiB in 33.23 s = 13.58 GiB/s H2D, min free 1,265–1,281 MiB) and 256K off `4.0` (931.36 GiB in 87.75 s = 10.61 GiB/s, min free 1,041 MiB); reserve shrinks hot pool to 5,862 / 5,387 slots (47%→41%/38%). Earlier default-reserve 64K+ slowdown is consistent with the same headroom issue. `--context 128k` alone did not change the pool (elastic KV auto on ≤24.5 GiB cards); `--kv q8_0` is ignored for `.strata` packs. Immediate `--restart`/3 s relaunch failed pinned-RAM allocation (`resource already mapped`, fell back to pageable/PACK); wait until `strata-nemochonk.exe` exits. DMTP-5 follow-up: drafts only at temp 0 (OpenCode default temp 1.0 gets none); early OpenCode 128K smoke hit engine `0xC0000409` (`ucrtbase.dll`) at 17,956-token prompt during high unrelated commit pressure (`kiri-win` ~134.7 GiB), auto-restarted/retried OK once, later MTP-off attempt crashed 3x and exhausted restarts, and a clean 09:49:55 MTP-on relaunch passed. 256K MTP on auto-disabled at 33% with reserve 4.0; a later single reserve-3.0 MTP-on full sweep passed but left only 482 MiB free at peak (default 256K stays MTP off). Ultra/512K/1M untested; OpenCode validation is smoke-only. |

### 2.3 Strata 0.2.44 + official ISTA-DASLab GSQ-RCO-IQ3_S GGUF (2026-12-29)

Tested on the same RTX 4090 24 GB + 128 GB machine, 2026-12-29, isolated
`D:\Strata0236` data with **Strata v0.2.44** (Control/build **0.1.96**,
`strata-nemochonk` **0.1.96** CUDA 13), model repo
`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` revision
`e91443894077fb5c48c426c242fe05e277bf9137`, file
`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` 39,965,122,144 bytes
(37.22 GiB; SHA-256
`39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`), reusing
`DMTP5.strata` and `Vision.strata`; port 18096, API key `local`,
`--parallel 1`, `--tune skip`, `--vision cpu`, `--mtp on`. Raw evidence:
`results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`; full detail:
[strata-0.2.44-gsq-rco.md](strata-0.2.44-gsq-rco.md). Comparisons with
llama.cpp Q8, 0.2.36 Compact and upstream are across quant/format/engine and
are indicative only.

| Dimension | Measured result (Strata 0.2.44 GSQ-RCO-IQ3_S) |
|---|---|
| Build choice / GGUF support | Selected **IQ3_S** (3.25 bpw, Smartest GGUF, upstream 99.9% base task recovery) over IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS. 0.2.44 supports the five official ISTA-DASLab GSQ-RCO GGUFs and `.strata` packs; **still refuses Unsloth `UD-Q8_K_XL`** (`scan` complete/custom/can_start=false; `launch --model-path --plan` exit 5: "Unsupported community NemoChonk GGUF file ... official GSQ-RCO GGUFs ... .strata packs"). |
| Load / placement (default reserve, 256K configured) | Load **19.0 s**; `PLAN context 0.78 + trunk 2.45 + state 0.04 (kv_max 2.50 elastic) + scratch 2.29 + experts 16.27 (pool 6462) = 22.90 GiB of 23.28 GiB`; **6,367 hot slots** (14.85 GiB VRAM) + pinned RAM **33.16 GiB**; `reserve 0.375 GiB`; `DMTP-5 loaded` delta 1.057 GiB; speculative decode on (44% experts in VRAM, 83% expected hit mass); `/v1/models` id `nemochonk-gsq-rco-iq3_s`; `nvidia-smi` **23,428 used / 711 free MiB**; `/tokenize` available. |
| Correctness gate (`low`, top-level effort, max 1024) | **5/5 pass**: identity `"I’m an AI assistant, but I can’t confirm my exact model name or developer from the information provided."`; `17x23=391`; strict JSON valid 3 objects; `is_prime` 6/6; decode 3x1,024 all `length`. Decode **107.0 / 107.8 / 114.0 tok/s (mean 109.6, SD 3.83)**, walls 14.297 / 14.656 / 13.875 s; **DMTP-5 drafts at T=1.0** (eval 3,730 / 1,590 = 42.6%). Short-prompt TTFT 2.5–4.4 s (30–82 tokens). |
| Probes | Six-problem **6/6 `low`** (992 completion, 16.750 s, decode 113.0), **5/6 `high`** (E=155 vs 115, valid JSON, `stop`, 1,578 completion, 16.312 s, 167.1 tok/s), **6/6 `max`** (1,578, 12.688 s, 164.7 tok/s); tool **2/2** (3.422 s, decode 114.5); CPU vision **4/4** (817 / 57, TTFT 15.937 s, wall 16.578 s). `all_available_gates_passed=false` only due to high 5/6. |
| Default-reserve 64K sweep | **FAIL / not completed:** first request 60,292 tokens stuck at **17,203** tokens after **1,598.9 s** (`prefill_tok_s_mean 10.94`); `pp-pool` borrowed 2.32 GiB from 1,072 hot slots (17%), `+ 64 staging slots`; VRAM **23,921 used / 218 free MiB**, 100% GPU, 106.6 W; sampler peak 23,946 MiB. Aborted/cancelled; same headroom failure mode as 0.2.36. |
| Reserve-4.0 256K server + calibrated sweep | `--set NCX_RESERVE_GIB=4.0`: `reserve 4.000 GiB`, PLAN experts 12.65 (pool 5022) = 19.28 GiB, **POOL 5,134 hot slots** (12.00 GiB VRAM), pinned RAM 33.16 GiB, READY 19.34 GiB, load 30.2 s, **20,743 used / 3,396 free MiB**; DMTP-5 loaded delta 1.093 GiB, speculative decode on (36% experts, 76% hit mass), `/tokenize` calibration accepted all tiers on attempt 1 (164.45 s total). **64K:** 60,195 / 91.85%, prefill **3,978.0 tok/s** TTFT 15.391 s, filled decode **107.0**, warm TTFT 1.515 s (120.4), VRAM 21,319 / 2,820 MiB, 3-depth PASS. **128K:** 120,146 / 91.66%, prefill **3,783.3** / TTFT 32.031 s, decode **113.3**, warm 1.250 s (137.7), VRAM 21,961 / 2,178, PASS. **256K/262K:** 240,707 / 91.82%, prefill **2,861.7** / TTFT 84.531 s, decode **120.9**, warm 2.922 s (122.3), VRAM **23,132 / 1,007 MiB**, PASS. Sweep metrics 1,685 / 1,082 drafts (64.2%); sampler peak 23,227 MiB. |
| Upstream vs local | Upstream 0.2.44 RTX 4090 64K IQ3_S headlines: prefill 3,951, plain 161.7, T=1.0 chat 212.0, T=0 drafted 209.0, 100% parity. Local prefill **matched (3,978.0)**; local T=1.0 decode **107.0–109.6 tok/s** (**not reproduced**, ~50% of 212.0); quality/parity tables not re-run. Upstream IQ3_S quality recovery 99.9% is an upstream claim. |
| Caveats | Eval/probes used default reserve, sweep used fresh reserve 4.0 (hot pool 6,367 -> 5,134); not a single-variable comparison. 4K/32K tiers, other four GSQ-RCO builds, 512K/1M, GPU vision, OpenCode integration with the new id, upstream `mmproj-*.gguf`/`mtp-*.gguf`, and multi-seed stats not tested. Sibling Muse server on :18097 was stopped and restored; Strata stopped at end (ports free; idle 1,478 used / 22,661 free MiB; RAM 36,315 used / 94,449 free MiB). |

## 3. Upstream Claims vs Local Evidence

| Claim (source: Unsloth guide/model card) | Local status / evidence |
|---|---|
| `UD-Q8_K_XL` is a **lossless conversion** of the original checkpoint; MXFP4 experts kept, rest BF16; 58.02 GB, 64 GB+ memory for text | **Format/size verified locally**: two shards total 58,024,759,744 bytes; GGUF metadata shows `nemochonk`, 28 MoE layers with MXFP4 experts (56 tensors) and BF16/F32 non-expert weights. "Lossless" quality against the original checkpoint was **not re-verified** (no upstream KLD harness run here). |
| Upstream KLD table: `UD-Q8_K_XL` KLD 0 (reference); `UD-Q4_K_XL` 98.28% top-1 / 0.0016 KLD; `UD-Q3_K_XL` 96.28% / 0.0081; `UD-Q2_K_XL` 91.27% / 0.0512 | **Upstream claim, not re-measured.** Only `UD-Q8_K_XL` was downloaded and tested. |
| Hardware requirements: Q8 64 GB+ memory; Unsloth Desktop runs NemoChonk at 172 tok/s on RTX 5090 | **Upstream claim, not locally reproduced.** Local box has 24 GB VRAM + 128 GB RAM (with ~54 GiB unrelated Kiri working set); measured RTX 4090 numbers are in §2 and cannot be compared directly to RTX 5090/Unsloth Desktop. |
| Recommended sampling: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`; reasoning effort low/high(default)/max | **Used locally** in eval/sweep/probes; model template enforces `low|high|max`. |
| Template parity: official llama.cpp 255/301 vs Unsloth 292/301 vs Unsloth fork 301/301 against `mistral_common` | **Not tested locally.** Only smoke probes (identity, arithmetic, JSON, code, six-problem, tools, vision) were run on upstream b13559; see raw JSON for exact observations. |
| 1,048,576 context supported | Model metadata records `nemochonk.context_length=1048576`; **local context validation is limited to the tiers actually run** (see §2 and context sweep artifact). |
| Vision: `mmproj-BF16.gguf` 3.38 GB or `mmproj-F16.gguf` 3.34 GB | Downloaded `mmproj-BF16.gguf` and tested per §2; F16 projector not tested. |
| MTP optional: `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` 3.53 GB / BF16 5.11 GB | **llama.cpp MTP heads not downloaded/tested**; Q8_K_XL shards contain no MTP tensors. Strata's separate DMTP-5 `.strata` shard is a different format and was tested in §2.2 (128K greedy-only drafts; not a llama.cpp result). |

---

## 4. Fair Comparison & Correctness Gate Rules

A new engine, quant, offload config or context tier counts as a valid
comparison entry only after these rules pass.

1. **One server at a time**, verify the target port is free (this repo uses
   `:18096`; siblings use `:18097`–`:18099`), record idle VRAM/RAM and
   unrelated processes (here `kiri-win.exe` held ~54 GiB RAM).
2. **Pin provenance:** model repo revision + file sizes/SHA-256; engine
   version/commit/release zip SHA-256; exact launch command/launch JSON;
   server + engine logs copied into `results/`.
3. **Never blur configured context with actual prompt tokens.** Record
   configured `--ctx-size`, canonical tier, actual `prompt_tokens`, KV cache
   type, max tokens and `finish_reason`.
4. **Same context/sampling across arms.** Label cross-method rows (e.g.
   upstream Unsloth Desktop vs local llama.cpp, separate MTP, different
   quant) as indicative, never single-variable A/B.
5. **Correctness gate:** identity sanity (observed reply recorded verbatim, no
   special-token/template leak), `17 * 23 = 391`, strict JSON 3-object array
   validated client-side, Python `is_prime` 6/6, three-problem/six-problem
   reasoning where claimed, tool calling 2/2 where claimed, synthetic PNG
   vision 4/4 where vision is claimed.
6. **Context gate:** calibrated 90–95% fill sweep (`scripts/run_context_sweep.py`),
   3-depth multi-needle at 10%/50%/90%, filled-context decode and warm-prefix
   append; unrun tiers remain `TBD (Not Run)`.
7. **Throughput:** cache-defeating nonce or `cache_prompt:false`, explicit
   sampling, recorded prompt/completion tokens and early stops; differences
   <5% are noise; single samples are not proof. Report VRAM/RAM peak/min free
   and whether desktop is included.
8. **Failure honesty:** OOM/crash/timeouts are recorded `FAIL` with error text
   and last sampled memory; never fabricate or overwrite measured values.
