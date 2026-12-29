# Strata 0.2.44 (`strata-nemochonk` 0.1.96) + ISTA-DASLab GSQ-RCO-IQ3_S GGUF

**Status:** live follow-up on **2026-12-29** with **Strata 0.2.44**
(Control/build **0.1.96**, `strata-nemochonk` **0.1.96**, Windows CUDA 13) and
the official **ISTA-DASLab GSQ-RCO-IQ3_S** GGUF on the reference RTX 4090
24 GB + 128 GB Windows machine. The earlier llama.cpp `UD-Q8_K_XL` audit and
the Strata 0.2.36 Compact `.strata` follow-up remain separate historical
results; this page does not rewrite them.

## 1. Which GSQ-RCO build fits this PC?

The upstream repository
[`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
offers five non-uniform per-tensor GSQ+RCO GGUFs of the 95.2B-parameter
NemoChonk model. Upstream table (not re-measured here; GB = 10^9 bytes):

| Build | bpw | On GPU (upstream) | File size (upstream) | Base task-average recovery (upstream) | Fit on RTX 4090 24 GB + 128 GB RAM |
|---|---:|---:|---:|---:|---|
| **`GSQ-RCO-IQ3_S`** | **3.25** | **38.34 GB** | **39.97 GB** | **99.9%** | **Selected:** largest/smartest build; fits via Strata hybrid placement (2.56 GiB trunk + 1.50 GiB host embedding + 33.16 GiB MoE experts; 33.16 GiB pinned RAM, expert pool in VRAM) |
| `GSQ-RCO-IQ3_XXS` | 3.00 | 35.38 GB | 37.01 GB | 99.8% | Alternative; smaller expert pool, lower quality |
| `GSQ-RCO-IQ2_S` | 2.75 | 32.42 GB | 34.05 GB | 98.7% | "Balanced" alternative; no full-VRAM fit on 24 GB |
| `GSQ-RCO-IQ2_XS` | 2.50 | 29.46 GB | 31.09 GB | 95.0% | Smaller; quality loss visible on agentic tasks upstream |
| `GSQ-RCO-IQ2_XXS` | 2.25 | 26.51 GB | 28.14 GB | 95.8% | Smallest; fastest on some 24 GB tables, lower recovery upstream |

Why **IQ3_S** on this PC:

- **Quality first:** upstream reports 99.9% of base task-average recovery
  (AIME25 92.71, GPQA-D 89.39, LiveCodeBench v6 89.14, Terminal-Bench 2.1
  87.64, DeepSWE 1.1 69.91; upstream claims, `high` effort).
- **Fits the hardware:** 37.22 GiB of model/experts is larger than 24 GB
  VRAM, but the machine has 128 GB RAM; Strata 0.2.44 is designed to keep a
  hot expert pool in VRAM and the rest in pinned RAM. It ran all 64K / 128K /
  256K sweep tiers after a reserve fix (section 6). It matches the
  quality-first intent of the repo's earlier `UD-Q8_K_XL` audit.
- **Strata 0.2.44 is the first local Strata release with official
  ISTA-DASLab GSQ-RCO GGUF support:** it publishes RTX 4090 24 GB numbers for
  IQ3_S in its release table (section 7); Strata 0.2.36 rejected all
  NemoChonk GGUFs.

The three companion files on the same upstream repo (BF16 and Q8_0 vision
projectors plus an MXFP4 MTP head) were **not** downloaded for this run;
Strata reused its native `Vision.strata` and `DMTP5.strata` companions from
the earlier 0.2.36 follow-up (section 2).

## 2. Provenance, update, and machine state

- **Strata release at test time:** **v0.2.44** (published 2026-12-25),
  **Control/build 0.1.96**, **`strata-nemochonk` 0.1.96** (CUDA 13,
  `sm_89`, `build_id 3cc82e5a4e61+cuda13.0-win-x86_64`, binary SHA-256 in
  `engine-component.json`). Feed sequence **170**, stable channel, signed by
  key `5d1bc23abbeffd0d`, generated 2026-12-25T18:04:46Z.
- **Update path:** from `D:\Strata0236\terminal\current\bin\strata.cmd` with
  `STRATA_DATA_DIR=D:\Strata0236`, using the signed v0.2.44 feed
  (`--feed https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json`).
  The shared AppData components were at Control **0.1.89** (Strata 0.2.37,
  auto-installed after the 0.2.36 session) and NemoChonk engine **0.1.88**;
  the update moved NemoChonk engine **0.1.88 -> 0.1.96** and Control
  **0.1.89 -> 0.1.96**. Because the feed also lists a Qwen4 update, the shared
  Qwen4 engine moved **0.1.89 -> 0.1.94** at the same time (old versions are
  retained for `strata components rollback`). Raw update log:
  `results/nemochonk-2026-12/strata-0.2.44-gsq-rco/update-v0.2.44.txt`;
  check JSON: `update-check-v0.2.44.json`.
- **Isolation:** models and data remain in `D:\Strata0236` via
  `STRATA_DATA_DIR=D:\Strata0236`; launch logs/engine configs went to the
  shared `C:\Users\MSI\AppData\Local\Strata\launch\` as before.
- **Model repository / pinned revision:**
  `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`, revision
  **`e91443894077fb5c48c426c242fe05e277bf9137`** (last modified
  2026-12-24T14:49:01Z; verified against the HF API on 2026-12-29). License:
  **Mistral 5 Ecosystem Open-Weight License**; weights are not redistributed
  in this repo.
- **Selected file:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`,
  **39,965,122,144 bytes = 37.2204 GiB (39.97 GB)**; local path
  `D:\Strata0236\data\models\nemochonk\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`.
  Downloaded by Strata's own downloader (size/SHA-256 pinned in
  `strata_control/nemochonk_family.py`); independent local SHA-256
  verification after the tests:
  **`39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409`**
  (matches the upstream HF LFS SHA-256; `sha256-model-verification.json`).
- **Companions reused from the earlier Strata 0.2.36 download:**
  `NemoChonk-Nano-95B-A7B-DMTP5.strata` (1,075,544,064 bytes, SHA-256
  `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`) and
  `NemoChonk-Nano-95B-A7B-Vision.strata` (1,742,110,720 bytes, SHA-256
  `61441ddcea8bba6e78495407f3e85ce6b2d04b9c15a16012b664d32c4b7259bf`).
- **Hardware / OS state:** RTX 4090 24 GB (24,564 MiB reported, driver
  616.92), i9-13900K, 128 GB DDR5-4000, Windows 11. A sibling audit's
  `llama-server.exe` (Muse Glimmer `muse-chat-q4-32k`, port 18097, 18,746 MiB
  VRAM used) was running at the start; it was stopped to free the single GPU
  and restored afterwards. Idle state just before the Strata test: **1,841 MiB
  VRAM used / 22,298 MiB free**, RAM 85,889 MiB free, ports 18096-18099 free
  (`machine-state-20261229-before-load.txt`).
- **Model provenance JSON:** `model-provenance.json` in the results folder.
- **Unsloth `UD-Q8_K_XL` is still rejected by Strata 0.2.44:** `strata scan`
  on the Q8_K_XL folder (output in
  `scan-q8kxl-strata-0.2.44.json` / `-human.txt`) reads the shards as
  `complete`, `custom: true`, `can_start: false`; `strata launch
  --model-path ... --plan --no-tui --yes` exits **5**:
  *"Unsupported community NemoChonk GGUF file: strata-nemochonk runs
  ISTA-DASLab's official GSQ-RCO GGUFs (GSQ-RCO-IQ3_S 37.2 GiB smartest ..
  GSQ-RCO-IQ2_XXS 26.2 GiB smallest) and Strata's .strata packs (Ultra /
  Compact)."* (`launch-plan-q8kxl-strata-0.2.44.txt`). Strata 0.2.44 thus
  runs **only** the official ISTA-DASLab GSQ-RCO GGUFs and its own `.strata`
  packs, not community/Unsloth NemoChonk GGUFs.

## 3. Launch and load (default reserve, 256K configured)

Command (port 18096, API key `local`; engine log copied as
`engine-gsq-rco-iq3_s-256k.txt`, launch config
`launch-gsq-rco-iq3_s-256k.json`, choices
`choices-gsq-rco-iq3_s-256k.json`):

```powershell
$env:STRATA_DATA_DIR = 'D:\Strata0236'
D:\Strata0236\terminal\current\bin\strata.cmd launch `
  --family nemochonk --model IQ3_S --data-dir D:\Strata0236\data `
  --context 256k --vision cpu --mtp on --tune skip --access local `
  --port 18096 --api-key local --parallel 1 --no-tui --yes
```

- Download + first load completed in **674 s** (`engine_ready_s` in the launch
  config); engine load itself was **19.0 s**. Server reported
  `nemochonk-gsq-rco-iq3_s`, 262,144 context, images on, `/tokenize`
  available (new versus Strata 0.2.36), `mtp=1`, `drafting=mtp`.
- Engine command included `--ctx 262144 --mtp 1 --mtp-depth 2 --dmtp5 ...
  --vision ... --vision-mode cpu --elastic 1 --ram-gib 33.16 --vram-gib 23.64`.
- Engine plan, default reserve (no environment overrides):
  - `ARCH NVIDIA GeForce RTX 4090 ... reserve 0.375 GiB, drafting default on`
  - `PLAN: context 0.78 + trunk 2.45 + state 0.04 (kv_max 2.50 elastic) +
    scratch 2.29 + experts 16.27 (pool 6462) = 22.90 GiB of budget 23.28 GiB`
  - `host link 16.9 GB/s (pinned H2D): CPU experts off (off at >= 18 GB/s)`
  - `POOL 6367 exact-size hot slots + 128 scratch x 2.58 MiB (14.85 GiB
    VRAM, elastic VMM), pinned RAM 33.16 GiB, pageable RAM 0.00 GiB`
  - `READY: trunk 2.68 GiB + experts 14.85 GiB (pool) + state 0.03 GiB;
    GPU used 22.19 GiB of 23.99 GiB (plan 22.90 GiB, delta -728 MiB);
    load 19.0s`
  - `DMTP-5 loaded: 512/512 experts (939.0 MiB, top_k=10, rmode=0), ... total
    delta 1081.9 MiB (1.057 GiB)`
  - `serve: speculative decode on (experts in VRAM 44%, expected hit mass
    83%)`; host-RAM conversation cache ON (8192 MiB, 12 slots, min 1024
    tokens).
- `nvidia-smi` immediately after ready: **23,428 MiB used / 711 MiB free**
  (desktop included); after the first requests **23,460 / 679 MiB**
  (`machine-state-20261229-after-ready.txt`). Pinned RAM was **33.16 GiB**
  (engine WS 341 MiB / private commit 61,418 MiB = ~60.0 GiB at that
  snapshot).
- During eval the server logged a default thinking-budget notice for
  `max_tokens=1024`: `thinking limited to 512 of max_tokens 1024 so the answer
  has room` (`"answer_room": false` in config disables it). This is Strata
  server behavior, not a client setting; probes with `max_tokens=2048` all
  finished with `stop`.

## 4. Correctness gate and probes (default-reserve server)

Protocol: `run_cross_engine_eval.py`, engine label
`strata-0.2.44-gsq-rco-iq3_s`, top-level `reasoning_effort=low`, temperature
1.0 (identity 0.0), top-p 1.0, top-k 0, min-p 0.005, seed 42, max 1024,
`cache_prompt:false`. Raw:
`cross-engine-eval-strata-0.2.44-gsq-rco-iq3_s-20261229-091935.json`.

**All 5 correctness checks passed** (`all_checks_passed=true`):

| Cell | Prompt / completion (reasoning) | TTFT / prefill | Decode | Wall | Drafts offered/accepted | Result |
|---|---:|---|---:|---:|---:|---|
| Identity (temp 0) | 30 / 551 (527 reasoning) | 2.562 s; 12.3 tok/s | 126.2 tok/s | 8.312 s | 583 / 255 | Pass; `"I’m an AI assistant, but I can’t confirm my exact model name or developer from the information provided."`, no token leak |
| `17 x 23` | 33 / 21 (18) | 2.532 s; 14.0 tok/s | 68.2 tok/s | 2.844 s | 16 / 7 | Pass - `391` |
| Strict JSON | 82 / 244 (115) | 4.422 s; 19.3 tok/s | 114.9 tok/s | 6.531 s | 148 / 111 | Pass - valid 3-object array with exact keys |
| `is_prime` | 52 / 243 (159) | 3.532 s; 15.6 tok/s | 148.3 tok/s | 5.157 s | 176 / 101 | Pass - local execution 6/6 |
| Decode 1 | 58 / 1,024 (527) | 3.406 s; 18.1 tok/s | **107.0 tok/s** | 14.297 s | 928 / 358 | Pass - `length` |
| Decode 2 | 60 / 1,024 (527) | 3.812 s; 16.8 tok/s | **107.8 tok/s** | 14.656 s | 917 / 354 | Pass - `length` |
| Decode 3 | 58 / 1,024 (527) | 3.610 s; 16.9 tok/s | **114.0 tok/s** | 13.875 s | 962 / 404 | Pass - `length` |

Decode mean **109.6 tok/s** (range 107.0-114.0, sample SD 3.83) on 3 x 1,024
tokens; wall mean 14.276 s. **DMTP-5 drafted at temperature 1.0** (unlike
Strata 0.2.36, where temp-1.0 requests got `draft_n=0`): eval totals
**3,730 drafts offered / 1,590 accepted (42.6%)**, metrics `drafting=mtp`,
`mtp=1`. Short-prompt prefill/TTFT was slow (2.5-4.4 s for 30-82 tokens,
12-19 tok/s) versus the 0.2.36 Compact baseline; this looks like per-request
startup overhead or cold expert traffic, not a long-prompt measurement (see
sweep section 6).

Model probes (`nemochonk_probes.py`, engine label
`Strata-0.2.44-ncx-0.1.96-GSQ-RCO-IQ3_S`; raw
`probes-strata-0.2.44-gsq-rco-iq3_s-20261229.json`):

| Probe | Result | Details |
|---|---|---|
| Identity `low` | Pass | Content as above; 551 completion / 527 reasoning; wall 7.297 s |
| Six-problem `low` | **6/6** | exact `{A:401, B:4, C:269, D:385, E:115, F:89}`; 250 prompt / 992 completion (965 reasoning), TTFT 7.984 s, wall 16.750 s, decode 113.0 tok/s, finish `stop`, drafts 966/500 |
| Six-problem `high` | **5/6** | answers `{A:401, B:4, C:269, D:385, E:155, F:89}` (E wrong: 155 vs 115; valid JSON, `stop`); 248 / 1,578 (1,551 reasoning), TTFT 6.484 s, wall 16.312 s, decode 167.1 tok/s, drafts 1507/873 |
| Six-problem `max` | **6/6** | exact answers; 248 / 1,578 (1,551 reasoning), TTFT 2.703 s, wall 12.688 s, decode 164.7 tok/s, drafts 1528/852 |
| Tool calling | **2/2** | `get_weather({"city":"Tokyo","unit":"celsius"})` and `read_file({"path":"README.md"})`; 201 / 104 (72 reasoning), TTFT 2.515 s, prefill 81.7 tok/s, decode 114.5 tok/s, wall 3.422 s, finish `tool_calls`, drafts 110/54 |
| Vision (CPU) | **4/4** | synthetic PNG code `48217`, red circle, blue square, green triangle; 817 / 57 (34 reasoning), TTFT 15.937 s, prefill 178.7 tok/s, decode 88.7 tok/s, wall 16.578 s, drafts 0/0 |

`all_available_gates_passed=false` only because the single `high` run scored
5/6; `low` and `max` were 6/6. Probes are single deterministic-temperature
runs with fixed seed/temperature 1.0; no multi-seed statistics. Probe
GPU start/end: 23,540 used / 599 free MiB -> 23,654 / 485 MiB; RAM free 45.44
-> 49.4 GiB (`gpu_end` in raw JSON).

## 5. Default-reserve context sweep stalls at 64K (reproduced)

The first sweep on the default-reserve server (started 09:18:38, no
`NCX_RESERVE_GIB`) hung on the **first tier (64K)**:

- Request prompt **60,292 tokens**; after **1,598.9 s** metrics showed
  `live.prompt_read = 17,203` / `prompt_total = 60,292`,
  `prefill_tok_s_mean = 10.94`, `state=reading`; engine/server logs reported
  the same 17,203 tokens at 1,582-1,598 s.
- Engine log at the stall: `[kv] pos 60292: mapped 0.594 GiB of 2.50 GiB
  reserved; device used 23.83 GiB`; `[pp-pool] prefill chunk 4096 (super
  32768, S=8, decode 4096): 2.32 GiB borrowed from 1072 hot slots (1072
  evicted, 17%), 107 stg groups, 229 ms`; `[pp-pool] + 64 staging slots
  (0.16 GiB), scratch region now 192 slots (96/half)`.
- `nvidia-smi`: **23,921-23,922 MiB used / 217-218 MiB free**, GPU 100%,
  106.6 W. Sampler over 651 samples: peak GPU **23,946 MiB**, peak engine
  VRAM **22,639.5 MiB**, peak WS 3,549.7 MiB, peak private 63,073.8 MiB,
  RAM min available 49,749.8 MiB.
- The client was aborted and the stalled request cancelled; **no completed
  tier row exists** for this run (`FAIL / not completed`). Evidence:
  `engine-gsq-rco-iq3_s-256k-default-64k-stall.txt`,
  `server-gsq-rco-iq3_s-256k-default-64k-stall.txt`,
  `metrics-strata-gsq-rco-iq3_s-default-64k-stall.json`,
  `gpu-stall-snapshot-20261229.txt`, and
  `context-sweep/sweep-resources-gsq-rco-iq3_s-256k.{csv,json}`.

This is the same VRAM-headroom failure mode documented for Strata 0.2.36
Compact (default reserve left only ~300-600 MiB free; H2D staging collapsed);
Strata 0.2.44 with the official GSQ-RCO IQ3_S GGUF still exhibits it with the
default 0.375 GiB reserve on this 24 GB card at 64K.

## 6. Relaunch with `NCX_RESERVE_GIB=4.0` and calibrated 64K/128K/256K sweep

Fresh launch on the same data/model, port and 256K configuration, adding
`--set NCX_RESERVE_GIB=4.0` (the repo's Strata rule for fresh 256K-context
servers):

```powershell
D:\Strata0236\terminal\current\bin\strata.cmd launch `
  --family nemochonk --model IQ3_S --data-dir D:\Strata0236\data `
  --context 256k --vision cpu --mtp on --tune skip --access local `
  --port 18096 --api-key local --parallel 1 --set NCX_RESERVE_GIB=4.0 `
  --no-tui --yes
```

- Engine log (`engine-gsq-rco-iq3_s-256k-reserve4.txt`):
  `reserve 4.000 GiB`, `PLAN: context 0.78 + trunk 2.45 + state 0.04 (kv_max
  2.50 elastic) + scratch 2.29 + experts 12.65 (pool 5022) = 19.28 GiB of
  budget 23.28 GiB`; `host link 23.2 GB/s (pinned H2D)`; `POOL 5134
  exact-size hot slots + 128 scratch x 2.58 MiB (12.00 GiB VRAM, elastic
  VMM), pinned RAM 33.16 GiB, pageable RAM 0.00 GiB`; `READY: trunk 2.68 GiB
  + experts 12.00 GiB (pool) + state 0.03 GiB; GPU used 19.34 GiB of 23.99
  GiB (plan 19.28, delta 70 MiB); load 30.2s`; `DMTP-5 loaded ... total delta
  1119.2 MiB (1.093 GiB)`; `serve: speculative decode on (experts in VRAM
  36%, expected hit mass 76%)`.
- After ready: `nvidia-smi` **20,743 MiB used / 3,396 MiB free**, RAM
  79,260 MiB used / 51,504 MiB free; engine WS 366 MiB / private 58,514 MiB
  (57.1 GiB) (`machine-state-20261229-reserve4-ready.txt`).
- `/tokenize` is now available (`{"count":2,...}` smoke test), so
  `run_context_sweep.py` calibrated by **tokenize_endpoint** (not the 0.2.36
  usage-fallback `--fallback-scale 1.059`) and accepted every tier on attempt
  1. Sweep duration 164.45 s. Raw:
  `context-sweep-reserve4/context-sweep-20261229-095212.json` + `.md`;
  sampler `context-sweep/sweep-resources-gsq-rco-iq3_s-256k-reserve4.{csv,json}`.

| Tier | Actual prompt / fill | Cold prefill & TTFT | Filled-context decode (256 tok, temp 1.0) | Warm +~1K append | VRAM peak / min free | 3-depth needle (10/50/90%) |
|---|---:|---|---:|---|---:|---|
| **64K** (65,536) | 60,195 / 91.85% | **3,978.0 tok/s**, TTFT **15.391 s**, wall 16.641 s; 144 completion `stop` | **107.0 tok/s** (server 107.0 / client 107.4); `cache_n=57,344`; drafts 200/101 | TTFT **1.515 s**, decode **120.4 tok/s**, +885 tokens, wall 4.297 s | 21,319 / 2,820 MiB | **all PASS** |
| **128K** (131,072) | 120,146 / 91.66% | **3,783.3 tok/s**, TTFT **32.031 s**, wall 33.047 s; 123 completion `stop` | **113.3 tok/s** (server 113.3 / client 114.1); `cache_n=118,784`; drafts 155/98 | TTFT **1.250 s**, decode **137.7 tok/s**, +888 tokens, wall 4.672 s | 21,961 / 2,178 MiB | **all PASS** |
| **256K/262K** (262,144) | 240,707 / 91.82% | **2,861.7 tok/s**, TTFT **84.531 s**, wall 85.828 s; 142 completion `stop` | **120.9 tok/s** (server 120.9 / client 123.6); `cache_n=237,568`; drafts 159/104 | TTFT **2.922 s**, decode **122.3 tok/s**, +886 tokens, wall 5.688 s | **23,132 / 1,007 MiB** | **all PASS** |

- Cold prefill needle answers were exact JSON for all three tiers (`Cedar-
  HARBOR`, `INC-40917`, `18427`, `eu-north-2`, `a91f4c`, `RT-58231`).
- VRAM/power sampled in the sweep JSON: peak 23,132 MiB at 256K, min free
  1,007 MiB; peak power 262.82 W, peak temp 60 C. Independent 1 s sampler
  summary: 67 samples, peak GPU **23,227 MiB**, peak engine VRAM 21,791 MiB,
  peak WS 3,444.7 MiB, peak private 63,882.3 MiB, RAM min available
  48,371.7 MiB, peak RAM used 82,392.2 MiB. Note some samples include
  transient warm-cache state; report both rather than averaging them.
- Metrics after sweep (reserve-4 server): 10 requests, 1,265,909 prompt
  tokens (827,392 reused), 2,334 output tokens, **1,685 drafts offered /
  1,082 accepted (64.2%)**, `drafting=on` (`metrics-strata-gsq-rco-iq3_s-
  reserve4-after-sweep.json`). Eval/probes on the default-reserve server had
  14 requests and **8,417 / 4,136 (49.1%)** drafts
  (`metrics-strata-gsq-rco-iq3_s-after-probes.json`).
- **Why the reserve differs between sections:** eval/probes were measured on
  the default-reserve 256K server (no env override) before the stall; the
  completed long-context sweep required the fresh reserve-4.0 launch (hot
  pool 6,367 -> 5,134 slots, VRAM share 44% -> 36%). These are therefore
  two server configurations, not a single-variable comparison; state which
  configuration each row used.

## 7. Upstream claims vs local measurements

Upstream Strata 0.2.44 release notes (not local proof) publish RTX 4090
24 GB IQ3_S numbers at 64K context: prompt **3,951 tok/s**, plain decode
**161.7 tok/s**, T=1.0 chat with lossless DMTP-5 **212.0 tok/s**, T=0 drafted
**209.0 tok/s**, 100% exact parity. Upstream also claims 99.9% base quality
recovery for IQ3_S (section 1). Local results:

| Metric | Upstream Strata 0.2.44 (RTX 4090, IQ3_S, 64K) | Local measured (this PC, IQ3_S) | Note |
|---|---:|---:|---|
| Cold prefill 64K | 3,951 tok/s | **3,978.0 tok/s** (reserve 4.0) | effectively matched in this single run |
| Filled-context decode 64K | 161.7 plain / 212.0 T=1.0 | **107.0 tok/s** at temp 1.0 (reserve 4.0); 3x1024 eval mean **109.6** at temp 1.0 | upstream T=1.0 parity claim **not reproduced**; local is ~50% of the 212.0 headline. Local hybrid placement keeps 33.16 GiB experts in pinned RAM with 5,134-6,367 VRAM slots (36-44%) and host link 16.9-23.2 GB/s; host RAM/PCIe-bound decode is plausible but was not isolated. Plain MTP-off row: `TBD (Not Run)` locally. |
| 128K / 256K prefill | not in the 0.2.44 highlights table | **3,783.3 / 2,861.7 tok/s** | local reserve-4.0 sweep; 256K TTFT 84.531 s |
| 128K / 256K filled decode | not in the 0.2.44 highlights table | **113.3 / 120.9 tok/s** (temp 1.0) | local reserve-4.0 sweep, 256-token decode |
| Quality / parity | 99.9% base task recovery; 100% lossless drafting parity | local probes: eval 5/5, six-problem low 6/6, high 5/6, max 6/6, tool 2/2, vision 4/4; drafts accepted 42.6-64.2% | not a full benchmark or KLD parity run; upstream quality tables are quoted, not re-measured |

Indicative local comparisons (different quant/pack/engine/context, **not**
controlled A/B):

- vs **Strata 0.2.36 Compact `.strata`** (2026-12-21, 32K server, eval 3 x
  1,024): old mean decode **90.13 tok/s** vs new **109.6 tok/s** (1.22x).
  At 256K, old reserve-4.0 Compact prefill **2,744.4 tok/s** / filled decode
  **67.5 tok/s** vs new reserve-4.0 IQ3_S **2,861.7 tok/s** / **120.9 tok/s**
  (cross-quant, cross-version).
- vs **llama.cpp b13559 `UD-Q8_K_XL`** (2026-12-21, 32K server): old mean
  decode **25.43 tok/s** vs new **109.6 tok/s** (4.31x, cross-quant and
  cross-engine).

## 8. Caveats and limits

- **Default reserve still failed at long context on this card:** 64K hung at
  17,203/60,292 tokens after ~1,600 s with ~218 MiB free VRAM. Use
  `--set NCX_RESERVE_GIB=4.0` on fresh 256K-context servers (verified
  `reserve 4.000 GiB`, pool 5,134, READY 19.34 GiB, sweep min free 1,007 MiB
  at 256K). Reserve 3.0 was not tried for this GGUF; 512K/1M not tested; 4K
  and 32K sweep tiers were not run in this follow-up.
- **Eval/probes and sweep used different reserve settings** (default vs
  reserve 4.0); do not read small differences across those tables as a
  single-variable effect.
- **DMTP-5 now drafts at T=1.0** (unlike 0.2.36); the release notes call this
  lossless sampled drafting. Local draft acceptance was 42.6% in eval and
  64.2% in the reserve-4.0 sweep; a bit-exact parity comparison against
  plain decoding was **not** run here.
- **Short-prompt latency:** eval/probe TTFTs were 2.5-4.4 s for 30-82-token
  prompts (and 15.9 s for the 817-token CPU-vision prompt, mostly encoder);
  do not confuse these with long-prompt prefill throughput (3,978 tok/s at
  64K cold). Server default `answer_room` capped thinking for `max_tokens=1024`
  (`thinking limited to 512 of max_tokens 1024`); probes used 2,048-token cap
  and all finished `stop`.
- **Not tested:** the other four GSQ-RCO builds (IQ3_XXS/IQ2_S/IQ2_XS/
  IQ2_XXS), upstream `mmproj-*.gguf`/`mtp-*.gguf` companions, GPU vision
  (`--vision gpu`), Ultra `.strata`, 512K/1M context, multi-seed statistics,
  or upstream benchmark parity. The Unsloth Q8 GGUF was re-checked on 0.2.44
  (`scan` + `launch --plan`, exit 5 refusal) but not loaded. Probes are single
  runs. OpenCode integration was smoke-tested only (base + `#low` -> `OK`,
  exit 0), not a coding-agent benchmark.
- **Shared AppData side effect:** `strata update` also updated the shared
  Qwen4 engine 0.1.89 -> 0.1.94 (old versions retained). The sibling Muse
  `llama-server` on :18097 was stopped for the test and restored afterwards;
  Strata itself was stopped at the end (ports 18096-18099 free; idle snapshot
  `machine-state-20261229-after-stop.txt`, 1,478 MiB VRAM used / 22,661 MiB
  free, RAM 36,315 MiB used / 94,449 MiB free).

## 9. OpenCode integration (2026-12-29)

- **Provider / model:** existing OpenCode provider `strata-nemochonk`
  (`baseURL http://127.0.0.1:18095/v1`, API key `local`) now also exposes
  **`strata-nemochonk/nemochonk-gsq-rco-iq3s-256k`** (config modelID same;
  limit 262,144 / 32,768; tools + text/image; `reasoningField:
  reasoning_content`; base body `reasoning_effort: high`; variants `off`,
  `low`, `high`, `max`, `greedy` where `greedy` = effort low + temperature 0).
  Backup before edit:
  `C:\Users\MSI\.config\opencode\opencode.jsonc.bak-before-nemochonk-gsq-rco-20261229`.
- **Auto-switch wiring:** the local model router
  (`D:\Github\qwen4-35b-a3b-rtx4090-audit\scripts\local_model_router.py`,
  `:18095`) maps OpenCode modelID `nemochonk-gsq-rco-iq3s-256k` to router
  **option 23** (`choose-model.bat 23`), backend model
  `nemochonk-gsq-rco-iq3_s` on port 18096, and launches
  `D:\Github\mistral-5-nano-nemochonk-95b-rtx4090-audit\nemochonk.ps1 gsq`
  (new launcher profile `gsq`: Strata 0.2.44 GSQ-RCO-IQ3_S, 256K, MTP on,
  `NCX_RESERVE_GIB=4.0`, vision CPU). `switch_log.py` option 23 label:
  `NemoChonk GSQ-RCO IQ3_S 256K + DMTP-5`.
- **Launcher use:** `.\nemochonk.ps1 gsq` is the recommended NemoChonk
  profile; `status` reports `Profile: gsq`, API model
  `nemochonk-gsq-rco-iq3_s`, `mtp=1`, `drafting=True`; `ask` defaults to
  `gsq` when no server is running; `logs gsq` tails
  `gsq-rco-iq3_s-256k.engine.log`.
- **Live validation (2026-12-29):**
  `opencode debug config` exit 0; `opencode models` lists
  `strata-nemochonk/nemochonk-gsq-rco-iq3s-256k`;
  `$env:STRATA_API_KEY='local'; opencode run --standalone --auto -m
  'strata-nemochonk/nemochonk-gsq-rco-iq3s-256k' "Reply with exactly: OK"`
  auto-switched from compact-128k via router option 23, loaded the reserve-4.0
  GSQ-RCO-IQ3_S 256K server (`reserve 4.000 GiB`, POOL 5,134, READY 19.31
  GiB, load 27.0 s, DMTP-5 loaded delta 1100.9 MiB, speculative decode on),
  and printed **`OK`, exit 0**. OpenCode sent a 29,655-token coding-agent
  prompt; server log: 19 completion tokens in 8 s (62.9 tok/s overall) plus a
  154-token helper at 125.7 tok/s; metrics sampled after that smoke: 3
  requests, 30,124 prompt / 174 output tokens, 110 drafts offered / 73
  accepted (66.4%). The `#low` variant also returned **`OK`, exit 0**.
  Evidence: `opencode-gsq-validation.txt`,
  `opencode-gsq-smoke-20261229.txt`, `opencode-gsq-low-smoke-20261229.txt`.
  A concurrent/other OpenCode request selected the older compact-128k model
  after the smoke, so the validation itself did not leave GSQ running; picking
  the new model in OpenCode switches back via option 23.

## 10. Artifact index (`results/nemochonk-2026-12/strata-0.2.44-gsq-rco/`)

- `model-provenance.json`, `sha256-model-verification.json`,
  `strata-version.txt`, `strata-engines.txt`, `engine-version.txt`,
  `engine-build.json`, `update-v0.2.44.txt`, `update-check-v0.2.44.json`,
  `scan-q8kxl-strata-0.2.44.json`, `scan-q8kxl-strata-0.2.44-human.txt`,
  `launch-plan-q8kxl-strata-0.2.44.txt` (Unsloth Q8 still refused)
- `launch-gsq-rco-iq3_s-256k.json`, `choices-gsq-rco-iq3_s-256k.json`,
  `engine-gsq-rco-iq3_s-256k.txt`, `server-gsq-rco-iq3_s-256k.txt`
- `launch-gsq-rco-iq3_s-256k-reserve4.json`,
  `launch-reserve4-output.txt`,
  `choices-gsq-rco-iq3_s-256k-reserve4.json`,
  `engine-gsq-rco-iq3_s-256k-reserve4.txt`,
  `server-gsq-rco-iq3_s-256k-reserve4.txt`
- `cross-engine-eval-strata-0.2.44-gsq-rco-iq3_s-20261229-091935.json`
  (+ `cross-engine-eval-run.txt`)
- `probes-strata-0.2.44-gsq-rco-iq3_s-20261229.json` (+ `probes-run.txt`)
- `models-strata-gsq-rco-iq3_s.json`, `props-strata-gsq-rco-iq3_s.json`,
  `health-strata-gsq-rco-iq3_s.json`, `metrics-strata-gsq-rco-iq3_s-before.json`,
  `metrics-strata-gsq-rco-iq3_s-after-eval.json`,
  `metrics-strata-gsq-rco-iq3_s-after-probes.json`,
  `models-strata-gsq-rco-iq3_s-final.json`,
  `metrics-strata-gsq-rco-iq3_s-reserve4-after-sweep.json`
- `context-sweep-reserve4/context-sweep-20261229-095212.json` + `.md`
  (+ `context-sweep-reserve4-run.txt`)
- `context-sweep/sweep-resources-gsq-rco-iq3_s-256k-reserve4.csv` + `.json`
- Default-reserve stall evidence:
  `engine-gsq-rco-iq3_s-256k-default-64k-stall.txt`,
  `server-gsq-rco-iq3_s-256k-default-64k-stall.txt`,
  `metrics-strata-gsq-rco-iq3_s-default-64k-stall.json`,
  `health-strata-gsq-rco-iq3_s-stall.json`, `gpu-stall-snapshot-20261229.txt`,
  `context-sweep/sweep-resources-gsq-rco-iq3_s-256k.{csv,json}`
- Machine-state snapshots: `machine-state-20261229-before-load.txt`,
  `machine-state-20261229-after-ready.txt`,
  `machine-state-20261229-reserve4-ready.txt`,
  `machine-state-20261229-after-stop.txt`
- OpenCode integration smoke: `opencode-gsq-validation.txt`,
  `opencode-gsq-smoke-20261229.txt`, `opencode-gsq-low-smoke-20261229.txt`
  (router/launcher config uses `C:\Users\MSI\.config\opencode\opencode.jsonc`
  with backup `.bak-before-nemochonk-gsq-rco-20261229`, and qwen4 audit
  router/choose-model option 23)
