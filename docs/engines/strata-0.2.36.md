# Strata 0.2.36 (`strata-nemochonk` 0.1.88) — Mistral 5 Nano / NemoChonk Nano 95B-A7B

**Status:** latest-Strata compatibility check, live Compact-pack test,
headroom fix, DMTP-5 MTP follow-up and OpenCode integration on 2026-12-21.
The original llama.cpp `UD-Q8_K_XL` audit remains in
[full audit](../full-audit.md); this page covers the separate **Strata-native
`.strata` pack** path and does not replace or mix with the GGUF results.

## Provenance and isolated install

- **Latest release at test time:** **Strata v0.2.36** (published
  2026-12-20T20:52:12Z), plus the engine-only **0.2.36.1 hotfix attached to
  the same release** raising CUDA/HIP `strata-nemochonk` 0.1.87 -> **0.1.88**.
  Signed feed sequence **162**, generated 2026-12-20T23:18:01Z; control
  **0.1.87**, terminal **0.1.87**, Python 3.12.15.
- **Isolation:** installed from the official v0.2.36 installer into
  `D:\Strata0236` with `STRATA_DATA_DIR=D:\Strata0236` and
  `STRATA_NO_PATH=1`. The old `C:\Users\MSI\AppData\Local\Strata` 0.1.83
  terminal, its Qwen4 profiles and user PATH were not replaced.
- **NemoChonk engine:** `strata-nemochonk 0.1.88` (`windows-x86_64`,
  CUDA 13, `sm_89` supported), 682 MB installed, downloaded after a signed-feed
  check and test-started during install.
- **Shared AppData side effects (disclosed):** although the terminal, models
  and data live under `D:\Strata0236`, Strata wrote the new engine component
  and launch logs/profiles under the existing
  `C:\Users\MSI\AppData\Local\Strata\`:
  `components\shapes\nemochonk\engine\0.1.88-windows-x86_64-cuda-cuda13\`,
  `launch\compact-32k.*`, `launch\compact-256k.*` and `procs\*`. Existing
  Qwen4 engines/files were not changed.
- **Model data:** `D:\Strata0236\data\models\nemochonk\` (35.53 GiB Compact +
  1.62 GiB Vision + 1.00 GiB DMTP-5, downloaded and SHA-256 verified in the
  MTP follow-up below).

Raw evidence: `results/nemochonk-2026-12/strata-0.2.36/` (`strata-version.txt`,
`strata-engines.txt`, `strata-doctor.txt`, `update-check-v0.2.36.json`,
`scan-q8kxl-*`, `launch-q8kxl-*`, `launch-compact-*`, `engine-compact-*`).

## Can Strata 0.2.36 run the Unsloth `UD-Q8_K_XL` GGUF? No

`strata scan` on the two Q8_K_XL shards now reads metadata successfully:
architecture **`nemochonk`**, quant **38**, split 2, state `complete`, custom
build. `strata launch --model-path ... --plan` then refuses with exit code 5:

> `NemoChonk GGUF files are not supported by the shipped NemoChonk engine
> (strata-nemochonk reads Strata's .strata packs only). Use Strata's
> NemoChonk-Nano-95B-A7B Compact (35.5 GiB) or Ultra (47.2 GiB) .strata pack
> instead`

So latest Strata does **not** run the Unsloth/community `UD-Q8_K_XL` GGUF;
it runs only its own `.strata` packs from
`strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` (revision referenced in
`nemochonk_family.py` as `d3b31049`):

| Strata pack | Bytes | GiB | Notes |
|---|---:|---:|---|
| `NemoChonk-Nano-95B-A7B-Compact.strata` | 38,153,666,560 | 35.53 | Part of experts re-coded to 3/2 bits; ~40 GiB VRAM+RAM target; downloaded/tested |
| `NemoChonk-Nano-95B-A7B-Ultra.strata` | 50,699,124,736 | 47.22 | Experts keep original 4.25-bit MXFP4; needs ~47 GiB VRAM+RAM for full speed; not downloaded/tested |
| `NemoChonk-Nano-95B-A7B-DMTP5.strata` | 1,075,544,064 | 1.00 | Optional DMTP-5 drafter; downloaded, SHA-256 verified, tested in MTP follow-up below |
| `NemoChonk-Nano-95B-A7B-Vision.strata` | 1,742,110,720 | 1.62 | Picture reader; downloaded and used in CPU mode |

**Compact is a Strata-native requantization, not the Unsloth `UD-Q8_K_XL`
weights.** Any comparison with the llama.cpp table is cross-pack/cross-quant
(indicative only), not a controlled single-variable A/B.

## Live Compact test — 32K configured server

Launch command (isolated terminal; API key `local`; port 18096):

```powershell
$env:STRATA_DATA_DIR = 'D:\Strata0236'
D:\Strata0236\terminal\current\bin\strata.cmd launch `
  --family nemochonk --model Compact --context 32k `
  --data-dir D:\Strata0236\data --port 18096 --parallel 1 `
  --api-key local --tune skip --access local --vision cpu `
  --no-tui --yes
```

- The engine reported **17.2 s load** (launcher displays 15 s); metrics:
  `nemochonk-compact`, context 32,768, `images=1`, `drafting=off`, `mtp=0`.
- `/v1/models`: `nemochonk-compact`, context 32768; `/health`: `status=ok`,
  `images=true`, `loaded=true`; `/props`: vision=true, tools/parallel tool
  calls/preserve reasoning supported.
- Engine log plan: `context 0.78 + trunk 4.33 + state 0.04 (kv_max 0.31
  elastic) + scratch 2.29 + experts 15.46 (pool 4967) = 22.90 GiB of budget
  23.28 GiB`; `POOL 6738 exact-size hot slots + 128 scratch x 3.19 MiB
  (15.11 GiB VRAM)`, `pinned RAM 30.48 GiB, pageable RAM 0.24 GiB`; vision
  encoder on CPU (`1.75 GiB RAM`), not GPU. `nvidia-smi` after ready:
  **23,535 MiB used / 604 MiB free** (desktop included).
- Engine log (`drafting=off`, `mtp=0`, request timings `draft_n=0`) also prints
  `serve: speculative decode on (experts in VRAM 47%)` and `spec: pred 0/0
  accepted, lookup ... accepted`; this 32K run is **not** a DMTP-5 test
  (metrics `mtp=0`, no DMTP-5 loaded). DMTP-5 was downloaded and tested later
  in the MTP follow-up below; that engine line also appears without DMTP-5,
  so `DMTP-5 loaded`, `mtp=1` and non-zero draft counts are the proof.

### Correctness gate (`run_cross_engine_eval.py`, `low`, max 1024)

`--effort-style top-level --reasoning-effort low --temperature 1.0 --top-p
1.0 --top-k 0 --min-p 0.005 --seed 42` — **all 5 checks passed**
(`cross-engine-eval-strata-0.2.36-compact-20261221-080709.json`); all
timings `cache_n=0`, `draft_n=0`.

| Cell | Prompt / completion | TTFT / prefill | Decode | Wall | Result |
|---|---:|---|---:|---:|---|
| Identity (temp 0) | 30 / 349 (reasoning 1,544 chars) | 0.516 s; 62.1 tok/s | 116.8 tok/s | 3.500 s | Pass; content `"I’m an AI assistant, but I don’t have reliable details about my specific model or developer."` |
| `17 x 23` | 33 / 28 | 0.219 s; 202.5 tok/s | 84.3 tok/s | 0.547 s | Pass — `391` |
| Strict JSON | 82 / 279 | 0.297 s; 328.3 tok/s | 88.7 tok/s | 3.453 s | Pass — valid 3-object array with exact keys (populations 37.4 / 10.8 / 10.2 million) |
| `is_prime` | 52 / 318 | 0.281 s; 232.2 tok/s | 90.6 tok/s | 3.781 s | Pass — local execution 6/6 |
| Decode 1 | 56 / 1,024 (reasoning 2,549 chars) | 0.360 s; 157.7 tok/s | **90.6 tok/s** | 11.578 s | Pass — finish `length` |
| Decode 2 | 59 / 1,024 (reasoning 2,277 chars) | 0.313 s; 170.3 tok/s | **89.7 tok/s** | 11.657 s | Pass — finish `length` |
| Decode 3 | 56 / 1,024 (reasoning 2,296 chars) | 0.390 s; 140.3 tok/s | **90.1 tok/s** | 11.656 s | Pass — finish `length` |

Decode mean **90.13 tok/s** (range 89.7–90.6, sample SD 0.45) on 3 x 1,024
tokens with unique nonces and `cache_prompt:false`. This is **3.54x** the
llama.cpp `UD-Q8_K_XL` mean (25.43 tok/s), but with a different Strata pack
and engine; short-prompt prefill was 62–328 tok/s.

### Model probes (`nemochonk_probes.py`; raw file name keeps script default)

Raw: `probes-llamacpp-20261221-080805.json` (engine label records Strata
0.2.36 Compact despite the script's default `llamacpp` filename).

| Probe | Effort | Prompt / completion | TTFT / prefill | Decode | Wall | Result |
|---|---|---:|---|---:|---:|---|
| Identity | low | 30 / 349 (reasoning 1,544) | 0.437 s; 78.5 tok/s | 117.7 tok/s | 3.375 s | Same uncertain-identity sentence (non-empty, no token leak) |
| Six-problem | low | 250 / 1,298 (reasoning 2,697) | 0.500 s; 556.1 tok/s | 92.8 tok/s | 14.484 s | **6/6** exact JSON |
| Six-problem | high | 248 / 1,589 (reasoning 3,423) | 0.438 s; 553.1 tok/s | 94.6 tok/s | 17.157 s | **6/6** exact JSON |
| Six-problem | max | 246 / 1,590 (reasoning 3,597) | 0.421 s; 534.9 tok/s | 96.3 tok/s | 16.890 s | **5/6** — `D=1060` instead of `385`; JSON valid, `stop` |
| Tool calling | low | 201 / 92 (reasoning 255) | 0.500 s; 452.1 tok/s | 83.8 tok/s | 1.578 s | **2/2** — `get_weather(Tokyo,celsius)` + `read_file(README.md)`, finish `tool_calls` |
| Vision (synthetic PNG) | low | 817 / 60 (reasoning 154) | **12.047 s**; 973.3 tok/s | 87.9 tok/s | 12.719 s | **4/4** — `48217`, circle/square/triangle; vision ran on **CPU** (`--vision cpu`) |

`all_available_gates_passed=false` only because the `max` six-problem arm
scored 5/6 on Compact (`D=1060`); `low`/`high` were 6/6 and other gates
passed. This one suite is not a general quality verdict for the Compact pack.

## Calibrated context sweep (262,144-context server, default reserve)

Strata has no `/tokenize` endpoint, so the sweep uses its usage-based
fallback (8000-char sample with `max_tokens=1`, then full cold request; up to
2 corrective attempts). Run at 262,144 configured context on the 0.1.88 engine
with `--vision cpu`, `--parallel 1`, `--reasoning-effort low` (top-level),
temp 1.0, top_p 1.0, top_k 0, min_p 0.005, `decode_tokens=256`,
`warm_append_tokens=1000`, `reserve_tokens=2048`, timeout 1200 s. Raw:
`context-sweep/context-sweep-20261221-081127.json` (+ `.md`), produced by the
fresh successful 262K run (engine log section `08:10:54`; 4K/32K/64K rows
only). **The 128K/256K gaps here were caused by default VRAM headroom, not
context support; see the reserve follow-up below for completed 128K/256K
rows.**

| Tier | Actual prompt / fill (attempts) | Cold prefill & TTFT | Filled-context decode | Warm prefix + ~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---|---:|---|---:|---|
| **4K** | 2,053 / **50.12%** (reserve-clamped target 2,048; attempt 1 1,985 rejected, attempt 2 accepted) | **3,696.4 tok/s**, TTFT **0.609 s** (wall 1.516 s; 103 completion, `stop`) | **91.5 tok/s** (256, `length`, `cache_n=0`; wall 3.453 s, TTFT 0.656 s) | +1,006 tokens, TTFT **0.719 s** (4,823.2 tok/s), decode 120.9 tok/s, `WARM_ACK` true | 23,500 / 639 MiB | **all PASS** |
| **32K** | 30,127 / **91.94%** (target 30,146; attempt 1 28,491 rejected, attempt 2 accepted) | **4,753.7 tok/s**, TTFT **6.516 s** (wall 7.703 s; 129 completion, `stop`) | **90.5 tok/s** (256, `length`, `cache_n=28,672`; wall 3.391 s, TTFT 0.563 s) | +995 tokens, TTFT **0.687 s** (4,227.5 tok/s), decode 121.1 tok/s, `WARM_ACK` true | 23,772 / 367 MiB | **all PASS** |
| **64K** | 60,259 / **91.95%** (target 60,293; attempt 1 56,937 rejected, attempt 2 accepted) | **363.4 tok/s**, TTFT **166.297 s** (wall 168.234 s; 129 completion, `stop`) | **49.9 tok/s** (256, `length`, `cache_n=57,344`; wall 13.000 s, TTFT 7.875 s) | +982 tokens, TTFT **9.969 s** (420.7 tok/s), decode 41.6 tok/s, `WARM_ACK` true | 23,867 / 272 MiB | **all PASS** |
| **128K** | **Not completed** (fresh-server attempt landed in band at 120,443 tokens, band 117,965–124,518; earlier same-server calibration reached 113,745) | Fresh server started at ~238–325 tok/s; stopped while reading (12,288 read at 46.7 s); engine `pp-pool` 1.24 GiB/s at 67.07 s. Same-server attempt: 0.30 GiB/s / 135.30 s | — | — | — | **TBD (Not Completed)** |
| **256K/262K** | **Not completed** | Not run | — | — | — | **TBD (Not Completed)** |

Observations and caveats:

- **4K/32K are fast:** cold prefill 3.7–4.8k tok/s, TTFT 0.6–6.5 s; filled
  and warm decode 90–121 tok/s; 3-depth needle all pass; tier durations
  10.33 s and 22.62 s. Prefix reuse at 32K reused 28,672 tokens
  (`cache_n=28672`); at 4K `cache_n=0` for both decode/warm (no reuse
  observed).
- **64K shows a long-prompt cliff:** attempt 1 (56,937 tokens) was fast —
  wall 20.375 s, TTFT 18.219 s (~3,126 tok/s) — but attempt 2 (60,259 tokens)
  took TTFT 166.297 s (363.4 tok/s), and its filled/warm requests decoded at
  49.9/41.6 tok/s. Engine log for that prefill: `[pp-pool] PCIe ... 1.18 GiB/s
  (1.27 GB/s)` versus `15.75`/`16.01 GiB/s` at 28,491/30,127 tokens and
  `10.29 GiB/s` at attempt 1 (56,937); VRAM headroom at 64K was only 272 MiB
  (`elastic pool shrink`/restore events). The follow-up below identifies VRAM
  headroom as the cause; treat these default-reserve numbers as the historical
  record, not a clean 128K/256K throughput claim.
- **128K attempts (default reserve; incomplete, no sweep row written):** on the same 08:10:54
  server, right after the slow 64K tier, a calibration request reached
  `pos 113745` and the engine logged `[pp-pool] PCIe ... 41.08 GiB ... in
  135.30s = 0.30 GiB/s` (section `08:10:54`, log line 71); the sweep process
  was stopped while it was still slow. After a fresh stop/start at 262,144
  context, a second attempt used the new optional `--fallback-scale 1.059` so
  the first probe landed in the band (120,443 actual); the engine mapped
  1.172 GiB KV and shrank hot slots 6,732 -> 6,455, logged `[pp-pool] PCIe
  ... 83.39 GiB ... in 67.07s = 1.24 GiB/s`, and live metrics showed only
  12,288 prompt tokens read at 46.7 s (238–325 tok/s mean) when it was
  stopped. **256K was never requested in that default run.** The reserve
  follow-up below completes both tiers once enough VRAM headroom is kept.
- **Pinned-RAM restart bug observed:** restarting immediately with
  `--restart` from the 32K launch gave `pinned RAM tier: 30.48 GiB allocation
  failed (resource already mapped); backing off ... experts remain on
  pageable/PACK` (log section `08:09:49`). A full `launch --stop`, wait, and
  fresh launch succeeded with `pinned RAM 30.48 GiB, pageable RAM 0.24 GiB`
  (section `08:10:54`). The failed-restart run was not used for measurements.
- **`--kv q8_0` is ignored for `.strata` packs:** `PACK_ENGINE_FLAGS` omits
  `kv`; a launch attempt logged engine args without `--kv` and the engine
  started with `kv=bf16` (log section `08:20:45`). No q8_0/q4_0 KV result.
- **VRAM headroom was the blocking setting (default reserve):** 24 GB card +
  desktop headroom is tight; this default run left **272 MiB free** VRAM at
  64K (sweep JSON peak 23,867 MiB), and later default-reserve probes collapsed
  to 0.29–1.24 GiB/s. The follow-up below shows the fix: keep 3.0 GiB
  (`NCX_RESERVE_GIB=3.0`) for 128K or 4.0 GiB for 256K; both tiers then
  complete with the 3-depth needle passing. The bullets and table above
  remain the default-reserve record.
- **No DMTP-5 result in this default sweep:** launch kept `drafting=off` on
  this setup; the 1 GiB DMTP-5 shard was downloaded and tested only in the
  follow-up below. Upstream release notes list RTX 4090 Compact 128K writing
  at 114.84 tok/s plain / 210.3 DMTP-5 (Linux, CUDA 12.8, official
  benchmark) — **upstream claim, not reproduced here**.
- **Server stopped at end:** Strata `launch --stop` stopped the Compact server;
  ports 18096–18099 are free and no `strata-nemochonk`, `strata-vision`,
  `serve.server` or `strata_control.runtime` processes remain. Latest end
  snapshot (follow-up, 09:07:52): idle VRAM **1,358 MiB used / 22,781 MiB
  free**, RAM **40,914 MiB used / 89,850 MiB free**
  (`machine-state-strata-20261221-reserve-end.txt`; earlier default-sweep
  snapshot 1,094/23,045 MiB is in `machine-state-strata-20261221-end.txt`).
  Unrelated app on `:8080` was left running; the original Strata 0.1.83
  terminal installation was left in place.
- **No controlled A/B vs llama.cpp Q8:** different pack/quant, engine,
  runtime, launch flags and KV behavior. Strata Compact's 32K decode
  90.13 tok/s vs llama.cpp Q8 25.43 tok/s is 3.54x **cross-pack**, not a
  quant-only comparison.

## Headroom follow-up: 128K and 256K pass with `NCX_RESERVE_GIB`

**Diagnosis (default reserve re-test).** A fresh server launched with
`--context 128k` (default engine reserve `0.375 GiB`; engine 0.1.88) was sent
a ~120K-token prompt (`max_tokens=1`, temp 0, `cache_prompt:false`). READY
used **23.21 GiB of 23.99 GiB**; mapping KV for 120,444 tokens mapped
**1.172 GiB** after `hot slots 6732 -> 6502` (freed 0.484 GiB), so device used
reached **23.89 GiB of 23.99 GiB**. `nvidia-smi` showed **23,790–23,843 MiB
used and only 296–349 MiB free** throughout reading; GPU util 100%, power
108.5–125.7 W (avg 111.7 W), SM 2,760–2,775 MHz, mem 10,251 MHz. The PCIe link
was **Gen4 x16 for all 186 reading samples** (width x16 throughout), so the
link did not downshift. The engine's `[pp-pool] PCIe during the prefill`
collapsed to **0.29 GiB/s** (110.62 GiB in 383.72 s, 50,597 expert copies);
at 382.8 s live metrics showed only **28,672 of 120,444 prompt tokens read**
(mean 83.65 tok/s) and the run was stopped (not a completed sweep row). Raw:
`diag-default-128k-context128k-result.json`, `-samples.csv`, `-engine.txt`.
This is consistent with Windows WDDM VRAM paging / shared-memory pressure
when only ~300 MiB is free (not confirmed with an OS page counter, but the
engine's own code/comments cite ~1 GiB free as the WDDM danger threshold).

- `--context 128k` alone did not help: elastic KV is auto-enabled on
  ≤24.5 GiB cards, so the hot pool was identical (6,732 slots / 15.09 GiB) to
  the 262K-context run; only `kv_max` changed (1.25 vs 2.50 GiB reserved).
- `--kv q8_0` is not a usable fix for `.strata` packs (see earlier); the
  engine env knob `NCX_KV_TYPE=q8_0` exists as an auto-fallback when the plan
  is tight, but was not used or tested here.

**Fix and completed sweep rows.** Fresh 262,144-context servers were started
with extra engine reserve via `strata launch --set NCX_RESERVE_GIB=3.0` (128K
tier) and `=4.0` (256K tier); same sweep protocol and `--fallback-scale 1.059`
as the default run, timeout 300 s. Both prompts were accepted on attempt 1 and
passed all 3-depth needle facts (`service_codename CEDAR-HARBOR`,
`incident_id INC-40917`, `bound_port 18427`, `failover_region eu-north-2`,
`checksum a91f4c`, `recovery_token RT-58231`):

| Tier (config) | Reserve | Actual prompt / fill | Cold prefill & TTFT | Filled decode | Warm +~1K append | VRAM peak / min free | 3-depth needle |
|---|---:|---:|---|---:|---|---:|---|
| **128K** (262,144) | `NCX_RESERVE_GIB=3.0` | 120,444 / **91.89%** (target 120,586; attempt 1 accepted) | **3,625.8 tok/s**, TTFT **33.547 s** (wall 35.141 s; 129 completion, `stop`, 72 reasoning) | **72.5 tok/s** (256, `length`, `cache_n=118,784`; TTFT 0.906 s, wall 4.437 s) | prompt 121,461, +~1K tokens, TTFT **1.125 s** (2,900.9 tok/s), decode 91.0 tok/s, completion 445 `stop`, `WARM_ACK` true, wall 5.985 s | 22,858 / **1,281 MiB** | **all PASS** |
| **256K/262K** (262,144) | `NCX_RESERVE_GIB=4.0` | 240,844 / **91.87%** (target 241,172; attempt 1 accepted) | **2,744.4 tok/s**, TTFT **88.250 s** (wall 90.281 s; 140 completion, `stop`, 83 reasoning) | **67.5 tok/s** (256, `length`, `cache_n=237,568`; TTFT 2.297 s, wall 6.093 s) | prompt 241,861, +4,293 tokens, TTFT **3.281 s** (1,436.3 tok/s), decode 81.5 tok/s, completion 556 `stop`, `WARM_ACK` true, wall 9.937 s | 23,098 / **1,041 MiB** | **all PASS** |

- **128K row details** (`context-sweep-reserve3/context-sweep-20261221-090209.json`,
  duration 46.94 s): READY **21.40 GiB of 23.99 GiB** used; engine plan
  `context 0.78 + trunk 4.33 + state 0.04 (kv_max 2.50 elastic) + scratch
  2.30 + experts 12.83 (pool 4120) = 20.28 GiB of budget 23.28 GiB` with
  `reserve 3.000 GiB`; POOL **5,862 hot slots** + 128 scratch (13.24 GiB
  VRAM), pinned RAM 30.48 GiB, pageable 0.24 GiB; KV mapped 1.172 GiB →
  device used **22.59 GiB**; `[pp-pool] PCIe ... 451.26 GiB in 33.23 s =
  13.58 GiB/s (14.58 GB/s), 207,500 expert copies`. Calibration attempt 1
  hit the band; `tokenize_probe` returned "not found" (usage-fallback path).
- **256K row details** (`context-sweep-256k-reserve4/context-sweep-20261221-090531.json`,
  duration 107.69 s): READY **20.40 GiB of 23.99 GiB** used; plan experts
  11.83 GiB (`reserve 4.000 GiB`), POOL **5,387 hot slots** + 128 scratch
  (12.24 GiB VRAM), pinned RAM 30.48 GiB, pageable 0.24 GiB; KV mapped
  2.312 GiB → device used **22.71 GiB**; `[pp-pool] PCIe ... 931.36 GiB in
  87.75 s = 10.61 GiB/s (11.40 GB/s), 429,783 expert copies`; the warm
  request's short prefill logged 23.21 GiB in 2.99 s = 7.75 GiB/s.
- **Same 128K-context cross-check with reserve 3.0**
  (`diag-reserve3-128k-context128k-result.json` / `-samples.csv`): fresh
  `--context 128k` server, 120,445-token prompt (`max_tokens=1`) completed in
  **31.766 s = 3,814.6 tok/s**; READY 21.48 GiB used, POOL 5,862 slots,
  device used 22.65 GiB after 1.172 GiB KV map, `nvidia-smi` min free
  **1,265 MiB**, PCIe Gen4 x16, power up to 252.4 W (avg 217.2 W including
  start-up samples). Same context/prompt class as the stalled default run
  (28,672/120,444 tokens in 383.7 s, mean 83.65 tok/s, 0.29 GiB/s): roughly
  **45× faster prefill mean and ~47× higher H2D rate** with the reserve fix.
- **Costs/caveats:** extra reserve shrinks the hot pool (6,732 → 5,862 /
  5,387 slots; 47% → 41% / 38% of experts); filled-context decode was
  72.5 / 67.5 tok/s at 128K/256K (vs 90.5 at 32K on the earlier default run —
  different tier and settings, not a single-variable decode comparison).
  The 128K row uses reserve 3.0 and the 256K row 4.0; no single reserve was
  tested across both tiers and 128K was not re-run with 4.0. Each row is one
  sweep run; no repeated timing samples. 512K/1M and Ultra untested; DMTP-5
  was tested later in the MTP follow-up below (this headroom run is MTP off).
- **Launcher plan vs engine log:** the launcher's JSON `nemochonk_plan` still
  shows the generic ~15 GiB hot-expert plan (`vram_use_gib 21.89`); the
  engine log (`reserve 3.000/4.000 GiB`) is authoritative for the reduced
  pool and READY values (21.40 / 20.40 GiB).
- **Pinned-RAM race still applies:** a launch started ~3 s after
  `launch --stop` (while the previous engine had not fully exited) logged
  `pinned RAM tier: 30.48 GiB allocation failed (resource already mapped);
  backing off ... pinned RAM 0.00 GiB` and fell back to pageable/PACK
  (`engine-compact-256k-reserve4-pinned-fail-attempt.txt`, 09:04:00); that
  attempt was not measured. Waiting until no `strata-nemochonk.exe` remained
  and relaunching succeeded with `pinned RAM 30.48 GiB, pageable RAM 0.24
  GiB` (09:04:59). Always verify the engine process is gone before relaunch.
- **End state:** latest snapshot 2026-12-21T09:07:52+07:00: ports 18096–18099
  free, no `strata-nemochonk`, `strata-vision`, `serve.server` or
  `strata_control.runtime` processes; idle VRAM **1,358 MiB used / 22,781 MiB
  free**; RAM **40,914 MiB used / 89,850 MiB free**
  (`machine-state-strata-20261221-reserve-end.txt`).

## DMTP-5 MTP follow-up (128K MTP on; 256K MTP on/off tests)

**Shard.** Downloaded the optional `NemoChonk-Nano-95B-A7B-DMTP5.strata`
(1,075,544,064 bytes / 1.00 GiB) into
`D:\Strata0236\data\models\nemochonk\` with a `.done` marker and verified
SHA-256
`af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`.
Ultra was not downloaded.

### 128K server with `--mtp on` and reserve 3.0

Launch (fresh server, port 18096, API key `local`, model id
`nemochonk-compact`):

```powershell
$env:STRATA_DATA_DIR = 'D:\Strata0236'
D:\Strata0236\terminal\current\bin\strata.cmd launch `
  --family nemochonk --model Compact --context 128k `
  --data-dir D:\Strata0236\data --port 18096 --parallel 1 `
  --api-key local --tune skip --access local --vision cpu `
  --no-tui --yes --mtp on --set NCX_RESERVE_GIB=3.0
```

- Engine args included
  `--dmtp5 D:\Strata0236\data\models\nemochonk\NemoChonk-Nano-95B-A7B-DMTP5.strata`.
- Clean launch at 09:49:55: PLAN 20.28 GiB of budget 23.28 GiB; `POOL 5184
  exact-size hot slots` (36% of 14,336 experts; plan experts 11.76 GiB),
  pinned RAM 30.48 GiB; `READY` `GPU used 19.99 GiB of 23.99 GiB` (load
  57.3 s); `DMTP-5 loaded: 512/512 experts (939.0 MiB, top_k=10, rmode=0),
  2b proxy 32768+512 (30.5 MiB), INT8 KV ring W=8192 (4.1 MiB), zero-history
  gdp_commit (32 GDP layers, 9.0 MiB), total delta 1095.6 MiB (1.070 GiB)`.
  `nvidia-smi` after load: **21,186 MiB used / 2,953 MiB free**; after the
  OpenCode requests: **21,383 / 2,756 MiB**. Metrics after load:
  `mtp=1`, `drafting.on=true`, `vram_experts 5312/14336`.
- **MTP is greedy-only in these runs:** requests with `temperature=0`
  (eval identity, sweep cold/warm, OpenCode `#greedy`) got drafts; requests
  with `temperature=1.0` (eval probes/decode, sweep filled-context decode,
  OpenCode default and `#off`) reported `draft_n=0` / `drafts_offered=0`.
- **Engine log caveat:** `serve: speculative decode on (experts in VRAM ...)`
  also printed on launches without DMTP-5 (`--mtp off`, metrics `mtp=0`).
  Treat `DMTP-5 loaded`, metrics `mtp=1` and non-zero draft counts as proof
  of actual MTP use, not that log line alone.

### Correctness gate (`run_cross_engine_eval.py`, 128K MTP on)

Raw:
`mtp-eval/cross-engine-eval-strata-0.2.36-compact-mtp-20261221-092129.json`.
Same protocol as the baseline gate: top-level effort `low`, temp 0 identity,
temp 1.0 other probes/decode, top_p 1.0, top_k 0, min_p 0.005, seed 42,
max 1,024, `cache_prompt:false`. **All 5/5 checks passed**
(`all_checks_passed=true`); all rows `cache_n=0`.

| Cell | Prompt / completion (reasoning tokens) | TTFT / prefill | Decode | Drafts offered / accepted | Wall | Finish / result |
|---|---:|---|---:|---:|---:|---|
| Identity (temp 0) | 30 / 349 (327) | 0.422 s; 85.9 tok/s | **152.9 tok/s** | **314 / 183** (58.3%) | 2.687 s | `stop`; pass |
| `17 x 23` | 33 / 28 (25) | 0.282 s; 147.9 tok/s | 74.3 tok/s | 0 / 0 | 0.657 s | `stop`; pass (`391`) |
| Strict JSON | 82 / 279 (150) | 0.390 s; 241.1 tok/s | 80.3 tok/s | 0 / 0 | 3.859 s | `stop`; pass |
| `is_prime` | 52 / 318 (239) | 0.344 s; 170.1 tok/s | 80.7 tok/s | 0 / 0 | 4.281 s | `stop`; pass (6/6) |
| Decode 1 | 56 / 1,024 (527) | 0.422 s; 111.7 tok/s | 80.0 tok/s | 0 / 0 | 13.172 s | `length`; pass |
| Decode 2 | 59 / 1,024 (527) | 0.407 s; 142.6 tok/s | 83.1 tok/s | 0 / 0 | 12.594 s | `length`; pass |
| Decode 3 | 58 / 1,024 (527) | 0.391 s; 132.5 tok/s | 83.2 tok/s | 0 / 0 | 12.609 s | `length`; pass |

Engine log for the greedy identity request:
`MTP_STATS used=138 accepted=183 drafted=314 cycles=151 emitted=348`.
Sampled decode mean 82.1 tok/s (80.0-83.2). No identical-protocol non-MTP
128K eval was recorded, so 152.9 tok/s is observed MTP-on greedy throughput,
not a controlled A/B speedup. Upstream's RTX 4090 128K DMTP-5 claim (210.3
tok/s, Linux, CUDA 12.8) was **not** reproduced.

### 128K calibrated sweep with MTP on

Raw: `mtp-sweep-128k/context-sweep-20261221-092253.json` (+ `.md`);
`summary`: 1 tier run, 1 OK, all 3 needle depths pass; VRAM peak 22,548 MiB
/ min free 1,591 MiB; duration 45.78 s; engine `mtp=1`. Same sweep protocol
as the headroom follow-up (usage-fallback calibration, `fallback_scale
1.059`, max_tokens 1024, decode_tokens 256, warm_append 1000, top-level
effort `low`).

| Tier | Actual prompt / fill | Cold prefill & TTFT | Filled-context decode | Warm prefix + append | VRAM peak / min free | 3-depth needle | Drafts offered / accepted |
|---|---:|---|---:|---|---:|---|---:|
| **128K** (131,072) | 120,445 / **91.89%** (target 120,586, band 117,965-124,518; attempt 1) | **3,572.9 tok/s**, TTFT **34.063 s** (wall 35.125 s; server prompt 33,710.8 ms; 129 completion, 72 reasoning, `stop`) | **77.1 tok/s** (256 completion, `length`, `cache_n=118,784`, prompt 120,475, TTFT 0.922 s, wall 4.234 s, `draft_n=0`) | prompt 121,462 (+1,017 tokens), TTFT **1.125 s** (2,955.6 tok/s), decode **112.1 tok/s**, completion 439 (415 reasoning, `stop`), `WARM_ACK` true, wall 5.000 s | 22,548 / 1,591 MiB | **all PASS** (10% / 50% / 90%) | cold 116 / 77; filled 0 / 0; warm 282 / 175; sweep total **398 / 252** (63.3%) |

- MTP acceptance from metrics after eval+sweep:
  `drafts_offered_total=712`, `drafts_accepted_total=435`,
  `acceptance_total=0.611` (435/712 across both runs).
- Cold/warm requests were greedy (drafts offered); the filled-context decode
  used temp 1.0 (`draft_n=0`). One run, no repeats. This sweep differs from
  the earlier plain reserve-3.0 sweep (120,444 prompt, 3,625.8 tok/s prefill,
  TTFT 33.547 s, filled decode 72.5, warm decode 91.0) in prompt/append
  tokens and request details; compare as separate runs, not a single-variable
  A/B. Peak power 220.63 W, peak temp 51.0 °C.

### 256K MTP tests: reserve 4.0 spec off; reserve 3.0 full sweep passes (tight VRAM)

- `--context 256k --mtp on --set NCX_RESERVE_GIB=4.0`
  (`engine-compact-256k-mtp-reserve4-spec-off.txt`,
  `launch-compact-256k-mtp-reserve4.json`,
  `choices-compact-256k-mtp-reserve4.json`): DMTP-5 loaded (total delta
  1.072 GiB) but only `POOL 4706` hot slots (33% of 14,336 experts), and the
  engine logged `serve: speculative decode off (experts in VRAM 33%)`. No
  request measurements in this state.
- Two earlier `--context 256k --mtp on --set NCX_RESERVE_GIB=3.0` attempts
  (09:38:31 and 09:39:45) logged `pinned RAM tier: 30.48 GiB allocation
  failed (resource already mapped)` and `pinned RAM 0.00 GiB, pageable RAM
  0.00 GiB` (pageable/PACK fallback); they are **unmeasured**
  (`engine-compact-256k-mtp-reserve3-pinned-fail-attempt.txt`). A later fresh
  launch at 10:43:26 succeeded with pinned RAM 30.48 GiB (below).
- The default/recommended 256K config remains `--mtp off --set
  NCX_RESERVE_GIB=4.0`: POOL 5,387 hot slots (38%), READY 20.40-20.52 GiB,
  metrics `mtp=0`; its sweep peaked at 23,098 MiB used / 1,041 MiB free.

**Later 256K MTP-on reserve-3.0 full sweep (10:43:26, single run) — PASS.**
Launch:

```powershell
$env:STRATA_DATA_DIR = 'D:\Strata0236'
D:\Strata0236\terminal\current\bin\strata.cmd launch `
  --family nemochonk --model Compact --context 256k `
  --data-dir D:\Strata0236\data --port 18096 --parallel 1 `
  --api-key local --tune skip --access local --vision cpu `
  --no-tui --yes --mtp on --set NCX_RESERVE_GIB=3.0
```

Clean fresh launch: pinned RAM 30.48 GiB, `POOL 5184` hot slots (36%),
`READY: ... GPU used 19.96 GiB of 23.99 GiB` (plan 20.28 GiB, load 33.5 s),
`DMTP-5 loaded: 512/512 experts ... total delta 1097.9 MiB (1.072 GiB)`,
`serve: speculative decode on (experts in VRAM 36%)`. `nvidia-smi` at ready:
**21,336 MiB used / 2,803 MiB free**. Engine logged `[pp-pool] PCIe during
the prefill: 952.60 GiB of expert slabs uploaded in 81.36s = 11.71 GiB/s
(12.57 GB/s) average, 440233 expert copies`; only one `engine started`
section (no restart). Raw:
`mtp-sweep-256k-reserve3/context-sweep-20261221-104426.json` (+ `.md`),
`engine-compact-256k-mtp-reserve3-full.txt`,
`server-compact-256k-mtp-reserve3-full.txt`,
`launch-compact-256k-mtp-reserve3-full.json`,
`choices-compact-256k-mtp-reserve3-full.json`,
`models-strata-256k-mtp-reserve3-full.json`,
`metrics-strata-256k-mtp-reserve3-before-sweep.json`,
`metrics-strata-256k-mtp-reserve3-after-sweep.json`.

| Tier | Actual prompt / fill | Cold prefill & TTFT | Filled-context decode | Warm prefix + append | VRAM peak / min free | 3-depth needle | Drafts offered / accepted |
|---|---:|---|---:|---|---:|---|---:|
| **256K** (262,144) | 240,845 / **91.88%** (target 241,172, band 235,930-249,036; attempt 1) | **2,962.0 tok/s**, TTFT **81.766 s** (wall 83.0 s; server prompt 81,312.7 ms; 129 completion, 72 reasoning, `stop`) | **71.1 tok/s** (256 completion, `length`, `cache_n=237,568`, prompt 240,875, prompt_n 3,307, TTFT 2.172 s, wall 5.766 s, temp 1.0, `draft_n=0`) | prompt 241,862 (+1,017 tokens), TTFT **3.094 s** (1,559.1 tok/s), decode **113.0 tok/s**, completion 323 (295 reasoning, `stop`), `WARM_ACK` true, wall 5.844 s | **23,657 / 482 MiB** | **all PASS** (10% / 50% / 90%) | cold 128 / 76; filled 0 / 0; warm 313 / 173; sweep total **441 / 249** (56.5%) |

- `summary`: tiers_run 1, tiers_ok 1, all_3_pass_tiers 1, VRAM peak 23,657
  MiB / min free 482 MiB; duration 96.08 s. Calibration was usage-fallback
  (`fallback_scale 1.059`) with attempt 1 accepted; actual prompt tokens
  240,845 (91.88% fill) and all expected facts matched
  (`CEDAR-HARBOR`/`INC-40917`/`18427`/`eu-north-2`/`a91f4c`/`RT-58231`).
- Cold engine line: `MTP_STATS used=43 accepted=76 drafted=128 cycles=52
  emitted=128`; cold decode 92.8 tok/s on 129 completion tokens. Warm engine
  lines: `MTP_STATS used=112 accepted=173 drafted=313 cycles=126 emitted=322`
  and `[pp-pool] ... 23.66 GiB ... in 2.81s = 8.43 GiB/s ... 10848` expert
  copies. Metrics after sweep: 5 requests, `prompt_tokens=725,594`,
  `reused=475,136`, `output_tokens=710`, `drafts_offered=441`,
  `drafts_accepted=249`, `acceptance_total=0.565`, `mtp=1`,
  `vram_experts 5312/14336`.
- **Tight-headroom caveat:** at 256K full fill the run reached **23,657 MiB
  used / 482 MiB free** (power peak 236.58 W, temp 52 °C), versus 23,098 /
  1,041 MiB for the earlier MTP-off reserve-4.0 sweep. The wave of
  `[pp-pool]` expert staging completed (cold 81.36 s; warm 2.81 s), but
  482 MiB free is close to the low-headroom region that previously collapsed
  at 0.29 GiB/s under other machine states. This is **one run, no repeats**;
  default OpenCode 256K remains MTP off + reserve 4.0 for stability.
- **Not a controlled A/B:** compared with the earlier MTP-off reserve-4.0
  256K sweep (240,844 prompt, 2,744.4 tok/s prefill, TTFT 88.250 s, filled
  decode 67.5, warm 3.281 s/81.5 tok/s decode, warm completion 556, min free
  1,041 MiB), this run was later, had different machine commit pressure, a
  smaller hot pool (5,184 vs 5,387), and different warm completion length
  (323 vs 556). Prefill was 2,962.0 tok/s (+7.9%), filled decode 71.1
  (+5.3%), and warm greedy decode 113.0 (+38.7%) — single-run, cross-time
  observations, not proof that MTP or reserve 3.0 caused the prefill gain.
  The direct MTP evidence is the non-zero draft counts at both 240K prompt
  ends; filled decode at temp 1.0 still had `draft_n=0`.
- **Maximum MTP-on context tested:** **262,144 configured** (actual prompt
  240,845 cold / 241,862 warm), all 3-depth checks passed. 512K/1M and
  repeated 256K MTP-on full sweeps remain untested. The OpenCode 256K model
  `strata-nemochonk/nemochonk-compact-256k` now has a `greedy` variant, and
  launcher profile `256k-mtp` launches the MTP-on reserve-3.0 server; live
  `ask -Mode 256k-mtp` smoke passed on 2026-12-21 (below). Default
  recommended profile stays `256k` (MTP off + reserve 4.0).

### Runtime crash / machine-pressure caveat

- Early 128K MTP-on OpenCode smoke (server 09:28:49) crashed on its first
  17,956-token prompt: server log reports engine exit `3221226505`
  (`0xC0000409`); Windows Application Event 1000/1001 records BEX64 in
  `ucrtbase.dll` offset `0xa527e` for `strata-nemochonk.exe`. Engine log ended
  at `[pp-pool] + 64 staging slots (0.20 GiB), scratch region now 192 slots
  (96/half)` for `super 17956, S=5, decode 4096` (1.38 GiB borrowed from 762
  hot slots). Strata auto-restarted the engine; the retry completed the same
  prompt (17,956 / 39 completion; request `10c6443568ba`). Raw:
  `server-compact-128k-mtp-opencode-crash-restart.txt`,
  `engine-compact-128k-mtp-opencode-crash-restart.txt`.
- A subsequent 128K launch with `--mtp off --set NCX_RESERVE_GIB=3.0`
  (09:31:58; POOL 5,862, pinned RAM 30.48 GiB) crashed the same way three
  times (09:31:58, 09:33:20, 09:34:09) on the 17,956-token prefill and
  exhausted the auto-restart limit; OpenCode exited 1. Both logs are in the
  files above.
- Root cause was not isolated. The machine was under heavy memory-commit
  pressure from unrelated processes at the time: `kiri-win.exe` held
  ~134.7 GiB private commit, and system committed/limit read ~179.6/222.9
  GiB before load and ~235.5/237.9 GiB while the engine held 30.48 GiB
  pinned RAM. This is an observed environmental factor, not a proven cause.
- A clean launch of the same 128K MTP-on reserve-3.0 config at 09:49:55
  (POOL 5,184, pinned RAM 30.48 GiB) passed default, `#off` and `#greedy`
  OpenCode smoke with no engine restart (see below; logs
  `engine-compact-128k-mtp-opencode-clean.txt`,
  `server-compact-128k-mtp-opencode-clean.txt`,
  `server-compact-128k-mtp-opencode-greedy.txt`). Verify `pinned RAM 30.48
  GiB` and `DMTP-5 loaded` in the engine log and re-check after any crash.

## OpenCode integration and smoke validation (2026-12-21)

OpenCode config `C:\Users\MSI\.config\opencode\opencode.jsonc` (JSONC) was
backed up before each edit:
`opencode.jsonc.bak-before-nemochonk-20261221-092619` (before adding the
providers), `opencode.jsonc.bak-before-nemochonk-greedy-20261221` (before
the 128K `greedy` variant),
`opencode.jsonc.bak-before-nemochonk-labels-20261221` (before updating the
provider labels) and
`opencode.jsonc.bak-before-nemochonk-256k-mtp-20261221` (before adding the
256K `greedy` variant/label update), plus
`opencode.jsonc.bak-before-nemochonk-256k-mtp-model-20261221` (before adding
the dedicated `nemochonk-compact-256k-mtp` model and remapping launcher
profile `256k-mtp`). The global default model was **not changed**
(`opencode-go/deepseek-v4.1-flash`); existing providers (`strata-qwen4`,
`strata-muse`, `basalt-qwen4`, `openrouter`) were untouched. Only the new
`strata-nemochonk` and `llamacpp-nemochonk` providers were added.

Both providers use **`http://127.0.0.1:18096/v1`** with `apiKey: local`.
Only one server can run on :18096, and the running server/API model ID must
match the selected OpenCode model.

| OpenCode model | API model ID | Required launch | OpenCode limit (ctx / output) | Variants (request body) | Smoke status |
|---|---|---|---|---:|---|
| `strata-nemochonk/nemochonk-compact-128k` | `nemochonk-compact` | Strata `--context 128k --mtp on --set NCX_RESERVE_GIB=3.0` (command above) | 131,072 / 32,768 | `off`, `low`, `high`, `max` (`reasoning_effort`); `greedy` (`reasoning_effort: low` + `temperature: 0`) | default (`high`), `#off`, `#greedy` passed on clean server; `#max` returned OK earlier; `#low` not separately smoke-run (its effort is covered by `#greedy`) |
| `strata-nemochonk/nemochonk-compact-256k` | `nemochonk-compact` | Strata `--context 256k --mtp off --set NCX_RESERVE_GIB=4.0` (recommended default; see next row for MTP on) | 262,144 / 32,768 | `off`, `low`, `high`, `max`, `greedy` (`greedy` = effort low + temp 0; no MTP drafts on this MTP-off server) | default (`high`) and `#off` passed; **recommended default**; `greedy` also works but does not draft without DMTP-5 loaded |
| `strata-nemochonk/nemochonk-compact-256k-mtp` | `nemochonk-compact` | Strata `--context 256k --mtp on --set NCX_RESERVE_GIB=3.0` via launcher profile `256k-mtp` (tight VRAM: 482 MiB free min at 240K) | 262,144 / 32,768 | `off`, `low`, `high`, `max`, `greedy`; **base body is greedy** (`reasoning_effort: low` + `temperature: 0`), and all variants carry `temperature: 0` | new dedicated model; direct base (no variant) on already-running 256k-mtp server returned `OK` exit 0, 12.1 s, drafts 32/20 main request; launcher `ask -Mode 256k-mtp` used `#greedy`, `OK` exit 0, drafts 28/19 (2026-12-21 11:59) |
| `llamacpp-nemochonk/nemochonk-q8kxl-32k` | `nemochonk-nano-95b-a7b-ud-q8_k_xl` | `.\scripts\start_nemochonk.ps1 -Label <label> -Run` (32K default; stop with `.\scripts\stop_nemochonk.ps1 -Label <label>`) | 32,768 / 16,384 | `low`, `high`, `max` via `chat_template_kwargs.reasoning_effort` | default (`high`) and `#max` passed; reference/eval option, not daily speed |

- **Strata 256K launch** (recommended OpenCode server):
  ```powershell
  $env:STRATA_DATA_DIR = 'D:\Strata0236'
  D:\Strata0236\terminal\current\bin\strata.cmd launch `
    --family nemochonk --model Compact --context 256k `
    --data-dir D:\Strata0236\data --port 18096 --parallel 1 `
    --api-key local --tune skip --access local --vision cpu `
    --no-tui --yes --mtp off --set NCX_RESERVE_GIB=4.0
  ```
  Launch 09:27:06: POOL 5,387 hot slots (38%), pinned RAM 30.48 GiB, READY
  20.52 GiB of 23.99 GiB (load 36.1 s), no DMTP-5 loaded, metrics `mtp=0`,
  `drafting.off=true`. OpenCode default and `#off` returned `OK` (exit 0);
  metrics totals: 5 requests, 36,822 prompt tokens, 236 output tokens,
  0 drafts, 0 reuse, no engine restart. Raw:
  `launch-compact-256k-reserve4-mtpoff.json`,
  `choices-compact-256k-reserve4-mtpoff.json`,
  `engine-compact-256k-reserve4-mtpoff.txt`,
  `metrics-strata-256k-reserve4-mtpoff-after-opencode.json`.
- **Strata 128K clean smoke (09:49:55 server):**
  - Default `opencode run --standalone --auto -m
    strata-nemochonk/nemochonk-compact-128k "Reply with exactly: OK"`:
    printed `OK`, exit 0, client wall 30.3 s (includes OpenCode start and a
    19,266-token prompt; engine request 7.0 s, 33 completion, 63.4 tok/s).
    `#off`: `OK`, exit 0, wall 10.3 s (19,256-token prompt, 2 completion,
    engine 6.4 s). After these two, metrics: 5 requests, 39,434 prompt
    tokens, 230 output tokens, `drafts_offered=0` — server default temp 1.0
    does not draft. No engine restart. Raw:
    `metrics-strata-128k-mtp-after-opencode-clean.json`,
    `launch-compact-128k-mtp-clean.json`,
    `choices-compact-128k-mtp-clean.json`,
    `models-strata-128k-mtp-clean.json`.
  - `#greedy`: printed `OK`, exit 0, wall 11.9 s. Latest request: prompt
    19,266 / completion 18, wall 6.8 s, `decode_tok_s=68.5`,
    `drafts_offered=10`, `drafts_accepted=6`. Engine line:
    `MTP_STATS used=5 accepted=6 drafted=10 cycles=11 emitted=17`.
    Cumulative metrics after `#greedy`: 7 requests, 59,153 prompt tokens,
    337 output tokens, 10/6 drafts (60.0% acceptance). Raw:
    `metrics-strata-128k-mtp-after-opencode-greedy.json` and the clean/greedy
    engine/server logs.
  - Because OpenCode's default sampling (temp 1.0) got no drafts, the
    128K MTP-on entry is a **greedy/MTP option**; the 256K `--mtp off`
    server is the more headroom-stable choice for ordinary OpenCode use and
    supports 128K-256K context.
  - **256K MTP-on (`256k-mtp` profile + `#greedy`)**, wired 2026-12-21:
    the 10:43:26 full sweep passed 3-depth needle at 240,845 prompt (above)
    with `DMTP-5 loaded` and MTP drafts active on greedy requests.
    `nemochonk.ps1 256k-mtp` launches this server; at 11:01 `ask` defaulted to
    `strata-nemochonk/nemochonk-compact-256k#greedy` and the OpenCode 256K
    model had a `greedy` variant (body `reasoning_effort: low` +
    `temperature: 0`). **Initial live check (engine start 11:01:49):**
    `.\nemochonk.ps1 ask "Reply with exactly: OK" -Mode 256k-mtp`
    auto-started the server; status showed `Profile: 256k-mtp`, `mtp=1`,
    `drafting=True`; OpenCode printed `OK` exit 0 in 74.3 s (engine load
    41.4 s). Engine log `MTP_STATS used=11 accepted=18 drafted=28 cycles=17
    emitted=35`; metrics 3 requests, 23,668 prompt, 126 output, `drafts
    offered=28`, `accepted=18` (64.3%); greedy request 23,199 prompt / 36
    output, decode 104.7 tok/s, drafts 28/18. VRAM at ready 21,369 / 2,770
    MiB, after ask 21,575 / 2,564 MiB; then stopped. Evidence:
    `opencode-smoke/opencode-256k-mtp-validation.txt`,
    `opencode-smoke/machine-state-20261221-256k-mtp-opencode-end.txt`,
    `metrics-strata-256k-mtp-after-opencode-greedy.json`,
    `models-strata-256k-mtp-opencode-greedy.json`,
    `engine-compact-256k-mtp-opencode-greedy.txt`,
    `server-compact-256k-mtp-opencode-greedy.txt`. The 482 MiB free-VRAM
    risk was accepted by the user; default `256k` stays MTP off + reserve
    4.0 for ordinary default-temp OpenCode use.
  - **Dedicated OpenCode model for 256k-mtp (update at 2026-12-21 ~12:00):**
    added `strata-nemochonk/nemochonk-compact-256k-mtp` (same API model ID
    `nemochonk-compact`, 262,144 ctx) with base body
    `reasoning_effort: low` + `temperature: 0`; variants `off/low/high/max`
    each include `temperature: 0`, plus `greedy` alias. Launcher profile
    `256k-mtp` now maps to this model (ask default `#greedy`); existing
    `nemochonk-compact-256k` remains the MTP-off default. Backup:
    `opencode.jsonc.bak-before-nemochonk-256k-mtp-model-20261221`.
    `opencode debug config` exit 0, `opencode models` lists the new model,
    `opencode reload` -> `Configuration reloaded`. Live validation reused the
    already-running 256k-mtp server (started 11:57:16, pid 28788/engine
    50680, `Profile 256k-mtp`, `mtp=1`, `drafting=True`; **left running**):
    - Direct base model, no variant:
      `opencode run --standalone --auto -m strata-nemochonk/nemochonk-compact-256k-mtp "Reply with exactly: OK"`
      -> `OK`, exit 0, 12.1 s; your main request 24,370 prompt / 36 output,
      decode 109.8 tok/s, duration 7.4 s, **32 drafted / 20 accepted**;
      metrics after direct: 3 requests, 24,839 prompt, 113 output, 105/61
      drafts.
    - Launcher `.\nemochonk.ps1 ask "Reply with exactly: OK" -Mode 256k-mtp`
      -> asked `strata-nemochonk/nemochonk-compact-256k-mtp#greedy`, `OK`,
      exit 0, 19.7 s; main request 24,370 / 36, decode 89.1 tok/s, 7.4 s,
      **28 / 19 drafts**; helper request 11,069 / 267, decode 111.1 tok/s,
      246/127 drafts. Metrics immediately after ask: 6 requests, 63,308
      prompt, 528 output, 490/263 drafts (53.7%).
    - A subsequent request on the already-running server at 12:00:07
      (12,399 prompt / 61 output, decode 111.0 tok/s, 48/33 drafts) is
      included in the saved snapshot (7 requests, 75,707 prompt, 589 output,
      538/296 drafts = 55.0%); attribution is not scripted-test traffic.
    - Evidence: `opencode-smoke/opencode-256k-mtp-model-validation.txt`,
      `metrics-strata-256k-mtp-after-opencode-256k-mtp-model.json`,
      `engine-compact-256k-mtp-opencode-256k-mtp-model.txt`,
      `server-compact-256k-mtp-opencode-256k-mtp-model.txt`. VRAM after ask:
      21,241 used / 2,898 free MiB; server left running as found.
- **llama.cpp Q8 32K smoke:** helper started `llama-server.exe` (b13559,
  `UD-Q8_K_XL` + `mmproj-BF16.gguf`, 32,768 context, q8_0 K/V,
  `--n-cpu-moe 999`) in 42.7 s; VRAM **15,045 used / 9,094 free MiB**; alias
  `nemochonk-nano-95b-a7b-ud-q8_k_xl`. OpenCode default (`high`) returned
  `OK`, exit 0, wall 151.5 s; `#max` returned `OK`, exit 0, wall 139.8 s.
  The two main 19,254-token prompts logged: default prompt eval
  124,440.15 ms / 19,254 tokens = **154.72 tok/s**, eval 657.51 ms / 17
  tokens = **24.33 tok/s**; `#max` prompt eval 121,008.90 ms / 19,254 =
  **159.11 tok/s**, eval 757.17 ms / 19 = **23.77 tok/s**. Stop helper
  confirmed the port clear and VRAM back to 1,209 MiB idle. Raw:
  `results/nemochonk-2026-12/opencode-smoke/llamacpp-q8kxl-32k-launch.json`
  and `llamacpp-q8kxl-32k-stderr.txt`.
- **Validation:** `opencode debug config` exit 0; `opencode models` lists
  `llamacpp-nemochonk/nemochonk-q8kxl-32k`,
  `strata-nemochonk/nemochonk-compact-128k` and
  `strata-nemochonk/nemochonk-compact-256k` (later also
  `strata-nemochonk/nemochonk-compact-256k-mtp`); `opencode reload` printed
  `Configuration reloaded` (exit 0). Re-runs after adding the 256K `greedy`
  variant and after adding the dedicated `nemochonk-compact-256k-mtp` model:
  `opencode debug config` exit 0, `opencode reload` -> `Configuration
  reloaded`; effective new model body `reasoning_effort: low` +
  `temperature: 0`, variants `off/low/high/max` each with temp 0 plus
  `greedy`. Evidence:
  `results/nemochonk-2026-12/opencode-smoke/opencode-validation.txt`,
  `opencode-256k-mtp-validation.txt`,
  `opencode-256k-mtp-model-validation.txt`.
- **One-file launcher (`nemochonk.ps1`, repo root):** wraps all of the above:
  `.\nemochonk.ps1` (interactive menu), `256k` (recommended), **`256k-mtp`**
  (MTP on, reserve 3.0, tight VRAM warning; maps to OpenCode model
  `strata-nemochonk/nemochonk-compact-256k-mtp` and `ask` defaults to
  `greedy`), `128k`, `q8`, `stop`, `status`,
  `logs [256k|256k-mtp|128k|q8] [-Lines 30]`,
  and `ask "prompt" [-Mode auto|256k|256k-mtp|128k|q8] [-Variant off|low|high|max|greedy]`;
  `-DryRun` prints commands without starting anything. It checks readiness,
  refuses a busy/mismatched profile, rejects pinned-RAM pageable/PACK
  fallback, prints the matching OpenCode model and stop command, and waits
  for processes to exit on stop. Smoke-tested 2026-12-21: 256k start/status/
  ask/stop, 256k-mtp auto-start via `ask -Mode 256k-mtp` -> OpenCode
  `256k#greedy` `OK`/exit 0 + status detection + stop (before model split),
  128k start/ask `#greedy`/stop, q8 start/status/logs/stop, idle status/stop;
  all servers stopped at the end. Later dedicated-model check (11:59) reused
  an already-running 256k-mtp server (`ask` -> `nemochonk-compact-256k-mtp#greedy`
  `OK`/exit 0) and left it running as found.
- **End state (2026-12-21 09:56:30 +07:00):** all servers stopped; ports
  18096/18097/18098/18099 free; no `strata-nemochonk`, `strata-vision`,
  `serve.server`, `llama-server.exe` or `strata_control.runtime` processes;
  idle VRAM **1,235 MiB used / 22,904 MiB free**; RAM **35.3 GiB used /
  92.4 GiB free**; commit 73.03 / 185.44 GiB
  (`results/nemochonk-2026-12/opencode-smoke/machine-state-20261221-opencode-end.txt`).
  The `:8080` WSL app and the original Strata 0.1.83 terminal were left in
  place; closing `opencode run` processes exited on their own (the hung early
  background job was terminated separately).
- **Latest end state after `256k-mtp` + `#greedy` smoke (2026-12-21
  11:03:43 +07:00):** stopped with `nemochonk.ps1 stop`; ports 18096-18099
  free; no engine/llama processes; idle VRAM **1,388 MiB used / 22,751 MiB
  free**; RAM **33.5 GiB used / 94.2 GiB free**; commit 46.61 / 185.44 GiB
  (`results/nemochonk-2026-12/opencode-smoke/machine-state-20261221-256k-mtp-opencode-end.txt`).
  Later 11:59–12:00 dedicated-model re-validation mapped the launcher to
  model `nemochonk-compact-256k-mtp`, reused an already-running 256k-mtp
  server started 11:57:16 (pid 28788 / engine 50680), and left it running
  as found.

## Artifact index (`results/nemochonk-2026-12/strata-0.2.36/`)

Engine logs are copied as `.txt` because `*.log` is gitignored. Copied
JSON/text evidence is UTF-8 without BOM with trailing whitespace/blank EOF
lines normalized; measured values are unchanged.

- `cross-engine-eval-strata-0.2.36-compact-20261221-080709.json`
- `probes-llamacpp-20261221-080805.json` (engine label inside says Strata
  Compact)
- `context-sweep/context-sweep-20261221-081127.json` + `.md` (4K/32K/64K rows)
- `launch-compact-32k.json`, `launch-compact-256k.json`,
  `choices-compact-32k.json`, `choices-compact-256k.json`
- `engine-compact-32k.txt` / `engine-compact-32k-final.txt` (32K run
  through eval/probes); `engine-compact-256k.txt` (08:09:49 failed-restart
  section), `engine-compact-256k-all-runs.txt` (all 262K launches),
  `engine-compact-256k-4k-64k-run.txt` (fresh 08:10:54 run used for the three
  rows plus the abandoned same-server 128K calibration),
  `engine-compact-256k-128k-attempt.txt` (fresh 08:18:41 server attempt),
  `engine-compact-256k-kvflag-ignored-attempt.txt` (08:20:45 `--kv q8_0`
  launch check)
- `scan-q8kxl-strata-0.2.36.json`, `scan-q8kxl-human.txt`,
  `launch-q8kxl-refusal.json` / `.txt`, `launch-plan-compact-32k.json`
- `models-strata-32k.json`, `props-strata-32k.json`,
  `metrics-strata-32k.json`, `metrics-strata-32k-final.json`,
  `models-strata-256k.json`, `machine-state-strata-20261221-end.txt`
- `strata-version.txt`, `strata-engines.txt`, `strata-doctor.txt`,
  `update-check-v0.2.36.json`
- Reserve follow-up sweeps: `context-sweep-reserve3/context-sweep-20261221-090209.json`
  + `.md` (128K, reserve 3.0) and
  `context-sweep-256k-reserve4/context-sweep-20261221-090531.json` + `.md`
  (256K, reserve 4.0)
- Default-reserve diagnostics: `diag-default-128k-context128k-result.json`,
  `diag-default-128k-context128k-samples.csv`,
  `diag-default-128k-context128k-engine.txt`; reserve-3.0 cross-check:
  `diag-reserve3-128k-context128k-result.json`,
  `diag-reserve3-128k-context128k-samples.csv`,
  `diag-reserve3-128k-context128k-engine.txt`
- Reserve-run engine logs: `engine-compact-256k-reserve3-128k.txt`,
  `engine-compact-256k-reserve4-256k.txt`,
  `engine-compact-256k-reserve4-pinned-fail-attempt.txt` (unmeasured pinned-RAM
  fallback launch)
- Reserve launch/choice snapshots: `launch-compact-256k-reserve3.json`,
  `launch-compact-256k-reserve4.json`,
  `choices-compact-256k-reserve3.json`, `choices-compact-256k-reserve4.json`;
  API snapshots: `models-strata-256k-reserve3.json`,
  `models-strata-256k-reserve4.json`,
  `metrics-strata-256k-reserve3-after128k.json`,
  `metrics-strata-256k-reserve4-after256k.json`,
  `machine-state-strata-20261221-reserve-end.txt`
- MTP follow-up: `mtp-eval/cross-engine-eval-strata-0.2.36-compact-mtp-20261221-092129.json`,
  `mtp-sweep-128k/context-sweep-20261221-092253.json` + `.md`,
  `launch-compact-128k-mtp.json`, `choices-compact-128k-mtp.json`,
  `models-strata-128k-mtp.json`, `metrics-strata-128k-mtp-after-eval.json`,
  `metrics-strata-128k-mtp-after-sweep.json`,
  `launch-compact-256k-mtp-reserve4.json`,
  `choices-compact-256k-mtp-reserve4.json`,
  `engine-compact-128k-mtp-eval-and-128k-sweep.txt`,
  `engine-compact-256k-mtp-reserve4-spec-off.txt`,
  `engine-compact-256k-mtp-reserve3-pinned-fail-attempt.txt`
- 256K MTP-on reserve-3.0 full sweep (10:43:26):
  `mtp-sweep-256k-reserve3/context-sweep-20261221-104426.json` + `.md`,
  `launch-compact-256k-mtp-reserve3-full.json`,
  `choices-compact-256k-mtp-reserve3-full.json`,
  `models-strata-256k-mtp-reserve3-full.json`,
  `metrics-strata-256k-mtp-reserve3-before-sweep.json`,
  `metrics-strata-256k-mtp-reserve3-after-sweep.json`,
  `engine-compact-256k-mtp-reserve3-full.txt`,
  `server-compact-256k-mtp-reserve3-full.txt`,
  `machine-state-20261221-256k-mtp-end.txt`
- `256k-mtp` launcher + OpenCode `#greedy` live smoke (11:01:49):
  `engine-compact-256k-mtp-opencode-greedy.txt`,
  `server-compact-256k-mtp-opencode-greedy.txt`,
  `metrics-strata-256k-mtp-after-opencode-greedy.json`,
  `models-strata-256k-mtp-opencode-greedy.json`;
  under `opencode-smoke/`: `opencode-256k-mtp-validation.txt`,
  `machine-state-20261221-256k-mtp-opencode-end.txt`
- Dedicated `nemochonk-compact-256k-mtp` model validation (11:59–12:00):
  `engine-compact-256k-mtp-opencode-256k-mtp-model.txt`,
  `server-compact-256k-mtp-opencode-256k-mtp-model.txt`,
  `metrics-strata-256k-mtp-after-opencode-256k-mtp-model.json`;
  under `opencode-smoke/`: `opencode-256k-mtp-model-validation.txt`
- OpenCode smoke/follow-up: `launch-compact-128k-mtp-clean.json`,
  `choices-compact-128k-mtp-clean.json`,
  `models-strata-128k-mtp-clean.json`,
  `launch-compact-256k-reserve4-mtpoff.json`,
  `choices-compact-256k-reserve4-mtpoff.json`,
  `engine-compact-256k-reserve4-mtpoff.txt`,
  `metrics-strata-256k-reserve4-mtpoff-after-opencode.json`,
  `metrics-strata-128k-mtp-after-opencode-clean.json`,
  `metrics-strata-128k-mtp-after-opencode-greedy.json`,
  `metrics-strata-128k-mtp-after-opencode.json`,
  `engine-compact-128k-mtp-opencode-clean.txt`,
  `engine-compact-128k-mtp-opencode-greedy.txt`,
  `engine-compact-128k-mtp-opencode-crash-restart.txt`,
  `server-compact-128k-mtp-opencode-clean.txt`,
  `server-compact-128k-mtp-opencode-greedy.txt`,
  `server-compact-128k-mtp-opencode-crash-restart.txt`;
  under `results/nemochonk-2026-12/opencode-smoke/`:
  `llamacpp-q8kxl-32k-launch.json`, `llamacpp-q8kxl-32k-stderr.txt`,
  `opencode-validation.txt`, `machine-state-20261221-opencode-end.txt`.
