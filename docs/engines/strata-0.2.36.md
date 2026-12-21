# Strata 0.2.36 (`strata-nemochonk` 0.1.88) — Mistral 5 Nano / NemoChonk Nano 95B-A7B

**Status:** latest-Strata compatibility check and live Compact-pack test on
2026-12-21. The original llama.cpp `UD-Q8_K_XL` audit remains in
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
  1.62 GiB Vision; DMTP5 not downloaded).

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
| `NemoChonk-Nano-95B-A7B-DMTP5.strata` | 1,075,544,064 | 1.00 | Optional DMTP-5 drafter; not downloaded/tested |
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
  accepted, lookup ... accepted`; this is internal engine behaviour and is
  **not** a DMTP-5 test. DMTP5 shard was not downloaded; `--mtp on` not tested.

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
- **No DMTP-5 result:** launch kept `drafting=off` on this setup; the 1 GiB
  DMTP5 shard was not downloaded. Upstream release notes list RTX 4090
  Compact 128K writing at 114.84 tok/s plain / 210.3 DMTP-5 (Linux, CUDA
  12.8, official benchmark) — **upstream claim, not reproduced here**.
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
  sweep run; no repeated timing samples. 512K/1M untested; DMTP-5 and Ultra
  untested.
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
