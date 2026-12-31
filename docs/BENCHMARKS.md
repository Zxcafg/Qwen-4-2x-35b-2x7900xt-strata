# Benchmarks & Experiments (2x RX 7900 XT 20 GB, ROCm 10.2)

All runs preserve `--ssd-experts`, `--ple-io mmap`, 100% resident experts in VRAM (10,240/10,240), `vision` enabled on GPU1, and zero `KV streaming`. Unless noted otherwise, decode/prefill tests use 30–31k token needle-in-a-haystack prompts (10 six-digit locker codes in order + word counting) with **`/no_think`** (`temperature=0`, thinking disabled per prompt, server profile `"effort": "low"`).

---

## 1. Q4_0 KV Cache vs `int8` (Fast WMMA Prompt Attention)

![Q4 KV vs INT8 and VRAM](assets/q4_kv_and_vram.png)

Layout: 2x256K + 2x192K (4 concurrent slots):

| Metric | `int8` KV | `q4_0` before patch | `q4_0` after fast WMMA kernel |
|---|---:|---:|---:|
| Prefill 187k (tok/s) | 7870–8030 | ~5370 | **7630–7830** |
| Prefill 250k (tok/s) | 7520–7570 | ~5140 | **7420–7570** |
| 4-way decode (tok/s) | ~305 | ~300 | ~300 |
| Peak VRAM (MiB, GPU0 / GPU1) | 19,239 / 20,227 | 16,537 / 17,526 | **16,540 / 17,528** |
| Long-doc accuracy (out of 40) | 36–37 | 37–38 | 36 |
| 10 codes x 4 sessions | 40/40 | 40/40 | **40/40** |

Enabling `q4_0` KV with the fast WMMA kernel freed ~2.6 GiB/GPU and unlocked **6 x 256k** (387 tok/s decode, 60/60 codes, ~7160–7500 tok/s prefill) and later **6 x 272k**.

---

## 2. Dual DFlash2 Group Geometry & 16-Row Verifier Cliff

![DFlash2 Verifier Cliff and Split Confidence](assets/dflash2_cliff_and_conf.png)

Average of 2 runs per point, 6 active sessions (~30k context):

| Groups x slots | Drafts/slot | Rows/group | Solo decode | 6-way decode | Per slot | Prefill (6) | Codes | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `q4fast` (stock) | stock | — | 193.8 | 457.9 | 76.3 | 7750 | 14/14 | 18993 / 19965 |
| 2x3 | 1 | 6 | 130.2 | 473.5 | 78.9 | 7796 | 14/14 | 19598 / 19432 |
| 2x3 | 2 | 9 | 157.4 | 534.8 | 89.1 | 7986 | 14/14 | 19631 / 19463 |
| 2x3 | 3 | 12 | 168.1 | 594.3 | 99.0 | 7990 | 14/14 | 19656 / 19489 |
| 3x2 | 2 | 6 | 157.3 | 466.3 | 77.7 | 7964 | 14/14 | 19607 / 19443 |
| 3x2 | 3 | 8 | 177.8 | 483.0 | 80.5 | 7955 | 14/14 | 19638 / 19471 |
| 2x3 (`601`) | 4 | 15 | 187.6 | 601.2 | 100.2 | 7991 | 12/12 | 19681 / 19516 |
| **2x3 (`wide32`, lim=16)** | **4** | **15** | **199.2** | **617.8** | **103.0** | **7977** | **12/12** | 19687 / 19526 |
| 2x3 (`wide32`, lim=24) | 5 | 18 | — | 488.6 | 81.4 | 8014 | 12/12 | 19718 / 19557 |
| 2x3 (`wide32`, lim=24) | 6 | 21 | — | 459.6 | 76.6 | 8001 | 12/12 | 19751 / 19589 |
| 2x3 (`wide32`, lim=24) | 7 | 24 | — | 467.7 | 78.0 | 7950 | 12/12 | 19781 / 19618 |

**Takeaway:** Exceeding 16 rows per group drops off the fast 16-row kernel path (-130 to -160 tok/s). For 2x3 groups, **4 drafts (15 rows)** is the optimum.

---

## 3. Scaling: 1 to 6 Active Sessions (`q4fast` vs `601` vs `wide32` Fixed-4 vs Adaptive `744544`)

![Decode Scaling 1-6 Sessions](assets/decode_scaling.png)

| Sessions | `q4fast` | `601` (fixed 4) | `wide32` fixed 4 | `wide32` `744544` | Codes (fixed 4 / `744544`) |
|---:|---:|---:|---:|---:|---|
| 1 | 193.8 | 187.6 | **199.2** | 188.9 | 1/2 · 2/2 |
| 2 | 180.3 | **353.8** | 335.9 | 344.1 | 4/4 · 4/4 |
| 3 | 270.7 | **432.4** | 426.3 | 429.8 | 6/6 · 6/6 |
| 4 | 242.6 | 492.5 | 511.5 | **514.9** | 8/8 · 8/8 |
| 5 | 318.6 | 531.2 | **539.4** | 529.4 | **10/10** · 9/10 |
| 6 | 457.9 | 601.2 | **617.8** | **628.1** | **12/12** · **12/12** |

Adaptive drafting (`744544`) stays within run-to-run noise (±10–25 tok/s) of fixed 4 drafts; fixed 4 was kept for simplicity and cleaner code recall.

---

## 4. Quality Verification (`temperature=0`, `/no_think`, `max_tokens=600`)

Six diverse prompts tested across 5 configs: `R` (solo, no DF2), `N6` (6-way, no DF2), `D1` (solo, DF2), `D6-601`, and `D6-best` (`wide32`):

| Task | `R` | `N6` | `D1` | `D6-601` | `D6-best` |
|---|---|---|---|---|---|
| Python `TTLCache` class | 1964 chars | 1897 chars | 1967 chars | 1236 chars | 1275 chars |
| ~3k-word technical summary | 1489 chars | 1547 chars | 1490 chars | 1503 chars | 1490 chars |
| Multi-step math (`61, 13, 20740`) | **OK** | **OK** | **OK** | **OK** | **OK** |
| Russian creative prose (3 paragraphs) | 1289 chars | 1289 chars | 1248 chars | 1254 chars | 1273 chars |
| 10 codes in long text | **10/10 EXACT** | **10/10 EXACT** | **10/10 EXACT** | **10/10 EXACT** | **10/10 EXACT** |
| Strict JSON tool-call schema | **OK** | **OK** | **OK** | **OK** | **OK** |

Minor wording differences in open-ended code/summaries appear **even without DFlash2** (`R` vs `N6`) due to BF16/FP16 rounding across batch sizes. All factual/math/JSON/code checks passed 100%.

---

## 5. Full Context Stress Test: 6 x ~242k (1.45M Tokens Total)

- `prompt_tokens`: `[241346, 240852, 242877, 242288, 243541, 242464]` (`cached=0` on all 6)
- **Total prefill:** **7500 tok/s** (193.8 s)
- **Total decode at full 242k context:** **499.0 tok/s** (81.4–84.3 tok/s per slot)
- **Accuracy:** **60/60 codes**, all **6/6** in exact order
- **VRAM / RAM:** Peak `19,683 / 19,521 MiB`, `diff=0 KiB`, GTT `2100..2104 KiB`, `KV streaming: False`, min free RAM **47 GiB** of 61 GiB

---

## 6. Prefill Chunk & Flag Sweep + 6 x 272k (`--vram-reserve-mib 64`)

1 solo + 2 x 6-way runs (~30k context):

| Variant | Status | Residency | Vision | Solo PF | 6-way PF | 6-way TG | Peak VRAM (MiB) | Codes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pf2560_r64` (2560/3072) | OK | 100% | yes | 7179 | **8125.5** | **613.0** | 19687 / 19526 | **13/13** |
| `pf2048_r64` (2048/2560) | OK | 100% | yes | 7189 | 7885.0 | 594.7 | 19586 / 19425 | 13/13 |
| `pf3072_r64` (3072/3072) | OK | 100% | yes | 7192 | 8081.0 | 605.8 | 19780 / 19620 | 13/13 |
| `pf3584_r64` (3584/3584) | NO_FIT | 98% | yes | — | — | — | — | — |
| `STRATA_COALESCE_PREFILL=1` | OK | 100% | yes | 7242 | 8100.0 | 597.2 | 19688 / 19527 | 12/13 |
| `STRATA_GDN_TC=1` | OK | 100% | yes | 7252 | 8088.0 | 594.4 | 19687 / 19526 | 13/13 |
| `STRATA_PF_BATCH=1` | OK | 100% | yes | 5017 | 5469.5 | 605.0 | 19686 / 19525 | 12/13 |
| `STRATA_PIPE_BYIELD_NODRAIN=1` | OK | 100% | yes | 7253 | 8097.5 | 596.1 | 19688 / 19527 | 13/13 |
| **`ctx272k_r64` (278528, 2560/3072)** | **OK** | **100%** | **yes** | 7259 | **8073.0** | **606.3** | 20081 / 19906 | 12/13 |
| `ctx272k_pf2048_r64` (278528, 2048/2560) | OK | 100% | yes | 7144 | 7900.5 | 583.6 | 19985 / 19810 | 13/13 |

---

## 7. `--draft-conf` Sweep (on Live 6 x 272k, Verified via `user_args`)

| `--draft-conf` | Solo (30k) | 6-way runs (30k) | 6-way avg | vs `0.7` | Codes |
|---|---:|---|---:|---:|---:|
| **`0.5`** | 189.4 | 599.6 / **642.2** | **620.9 tok/s** | **+9.8%** | **13/13** |
| **`0.35`** | **203.2** | 601.4 / 628.7 | 615.1 tok/s | +8.8% | 12/13 |
| `0.7` (auto default) | 182.4 | 560.3 / 570.4 | 565.4 tok/s | — | 13/13 |

Final config uses **split confidence**: `--draft-conf 0.35` (solo) + `STRATA_BATCH_DF2_CONF=0.5` (batch 2–6).

---

## 8. Concurrent Prefill + Decode (`conc0` vs `conc1` vs `STRATA_PIPED_READ_PIECE=2560`)

![Concurrent Prefill and Decode](assets/concurrent_prefill_decode.png)

Cold 30k prefill arriving while 5 sessions (or 1 session) are actively decoding (writer codes 10/10 in all runs):

| Mode | 5 writers + 1 prefill (30k) | 1 writer + 1 prefill (30k) | Max stall |
|---|---|---|---|
| `conc0` (stock) | pf 8146–8356 (3.7 s) · dec 9.1–17.3 | — | 3.58–3.76 s |
| **`conc1` (`FORCE=1`, `SHARE=0`)** | pf **7584–7985** (3.8 s) · dec **52–83** | pf **8062–8226** (3.7 s) · dec **15.5–21.6** | **0.45–0.60 s** |
| `piece2560_s03` (`SHARE=0.3`) | pf 3226 (9.5 s) · dec 130.0 | pf 3268 (9.4 s) · dec 37.8 | 0.67–0.72 s |
| `piece2560_s05` (`SHARE=0.5`) | pf 2692 (11.4 s) · dec 181.1 | pf 2847 (10.7 s) · dec 53.9 | 0.67–0.74 s |
| `piece2560_s10` (`SHARE=1.0`) | pf 2170 (14.1 s) · dec 273.1 | pf 2153 (14.2 s) · dec 67.4 | 0.67–0.71 s |

Over a 14-second wall window, `piece2560_s10` produces ~3850 tokens across 5 writers; **`conc1`** finishes the prefill in **3.8 s** and runs at full batch speed for the remaining 10.3 s (~5800 tokens total — **~1.5x more output** with shorter stalls).

---

## 9. Real-World Workloads (1–6 Sessions) & Native Qwen4 Reasoning Effort

Measured on the live `6x272k` server (`temperature=0`, streaming client wall-clock throughput) across **3 distinct prompts per category** — **Code** (Python async `httpx` rate-limited client + pytest, Rust bounded worker pool + tests, C++20 thread-safe TTL LRU cache), **Prose** (3 ~450-word essays: lighthouse story, LLM bandwidth vs compute, transatlantic cable), and **JSON** (3 strict schemas: 8 GPU cluster nodes, 10 e-commerce orders, 10 CI/CD runs). Qwen4 exposes 4 native reasoning levels: **`off` / `low` / `high` / `xhigh`** (no `medium`).

![Real-World Workload Scaling 1 to 6 Sessions](assets/workload_scaling_1_to_6.png)

![Solo Decode Speed and Thinking Time by Effort](assets/workload_and_reasoning.png)

### 9a. 1–6 Session Scaling (Wall-Clock `sum(tokens) / (last_end - first_tok)`)

Because real tasks have variable output lengths (e.g., Rust finishes before Python), raw wall-clock 2–5 session runs include single-slot tail time and are therefore conservative compared to steady-state fixed-length needle runs.

| Sessions | Effort | Code (Py/Rust/C++) | Prose (3 essays) | JSON (3 schemas) | Avg Think (s, C/P/J) |
|---:|---|---:|---:|---:|---|
| 1 | `off` | **220.0 tok/s** | **132.0 tok/s** | **220.1 tok/s** | 0.0 / 0.0 / 0.0 |
| 2 | `off` | 193.8 (96.9/slot) | 148.8 (74.4/slot) | 307.5 (153.8/slot) | 0.0 / 0.0 / 0.0 |
| 3 | `off` | 246.2 (82.1/slot) | 205.0 (68.3/slot) | 330.5 (110.2/slot) | 0.0 / 0.0 / 0.0 |
| 4 | `off` | 295.4 (73.8/slot) | 222.9 (55.7/slot) | 385.4 (96.3/slot) | 0.0 / 0.0 / 0.0 |
| 5 | `off` | 496.8 (99.4/slot) | 177.5 (35.5/slot) | 495.1 (99.0/slot) | 0.0 / 0.0 / 0.0 |
| **6** | **`off`** | **592.0 (98.7/slot)** | **327.4 (54.6/slot)** | **622.8 (103.8/slot)** | 0.0 / 0.0 / 0.0 |
| 1 | `low` | 217.8 tok/s | 138.5 tok/s | 217.5 tok/s | 0.5 / 1.4 / 2.1 |
| 2 | `low` | 270.1 (135.0/slot) | 96.3 (48.2/slot) | 265.1 (132.6/slot) | 1.2 / 1.8 / 4.8 |
| 3 | `low` | 371.8 (123.9/slot) | 198.3 (66.1/slot) | 340.1 (113.4/slot) | 1.2 / 2.2 / 3.4 |
| 4 | `low` | 270.3 (67.6/slot) | 197.6 (49.4/slot) | 351.4 (87.9/slot) | 1.3 / 2.0 / 4.3 |
| 5 | `low` | 433.0 (86.6/slot) | 293.5 (58.7/slot) | 390.3 (78.1/slot) | 1.3 / 2.7 / 6.6 |
| **6** | **`low`** | **564.6 (94.1/slot)** | **244.6 (40.8/slot)** | **438.0 (73.0/slot)** | 1.8 / 3.4 / 4.7 |
| **6** | **`high`** | **430.7 (71.8/slot)** | **257.6 (42.9/slot)** | **570.3 (95.1/slot)** | **23.5 / 12.9 / 5.9** |

### 9b. Solo 3-Task Averages Across Native Reasoning Levels (36/36 `finish_reason=stop`)

| Effort | Category | Mean Decode | Range (min–max) | Avg Think Time | Avg Think Tokens | Avg Total Tokens |
|---|---|---:|---|---:|---:|---:|
| `off` | Code | **220.0 tok/s** | 206.4–228.0 | 0.00 s | 0 | 1,375 |
| `off` | Prose | **132.0 tok/s** | 123.0–146.6 | 0.00 s | 0 | 592 |
| `off` | JSON | **220.1 tok/s** | 203.9–243.2 | 0.00 s | 0 | 1,569 |
| `low` | Code | 217.8 tok/s | 183.7–243.2 | 0.52 s | 72 | 1,159 |
| `low` | Prose | 138.5 tok/s | 134.9–145.1 | 1.39 s | 200 | 776 |
| `low` | JSON | 217.5 tok/s | 180.8–241.4 | 2.05 s | 450 | 2,040 |
| `high` | Code | 210.2 tok/s | 189.4–222.2 | 13.69 s | 2,575 | 4,117 |
| `high` | Prose | 165.5 tok/s | 157.3–173.7 | 11.53 s | 1,873 | 2,446 |
| `high` | JSON | 217.3 tok/s | 184.5–241.6 | 3.29 s | 700 | 2,601 |
| `xhigh` | Code | 211.7 tok/s | 204.4–216.6 | 17.90 s | 3,517 | 5,017 |
| `xhigh` | Prose | 175.8 tok/s | 152.9–195.0 | 11.19 s | 1,925 | 2,472 |
| `xhigh` | JSON | 212.9 tok/s | 181.4–231.3 | 4.07 s | 872 | 2,483 |

### 9c. Per-Task Solo Breakdown (Decode `tok/s` · Think Time `s`)

| Task | `off` | `low` | `high` | `xhigh` |
|---|---|---|---|---|
| `code_python` (async `httpx`) | 225.7 · 0.0s | 226.5 · 0.04s | 218.9 · 14.7s | 214.1 · 13.6s |
| `code_rust` (worker pool) | 206.4 · 0.0s | 183.7 · 1.49s | 189.4 · 26.2s | 204.4 · 31.8s |
| `code_cpp` (C++20 TTL LRU) | 228.0 · 0.0s | 243.2 · 0.04s | 222.2 · 0.20s | 216.6 · 8.3s |
| `prose_story` (lighthouse) | 123.0 · 0.0s | 134.9 · 0.38s | 165.6 · 7.7s | 195.0 · 13.8s |
| `prose_tech` (LLM bw/compute) | 146.6 · 0.0s | 145.1 · 1.11s | 157.3 · 6.0s | 179.5 · 9.5s |
| `prose_history` (telegraph) | 126.3 · 0.0s | 135.4 · 2.69s | 173.7 · 20.9s | 152.9 · 10.3s |
| `json_cluster` (8 GPU nodes) | 243.2 · 0.0s | 241.4 · 0.09s | 241.6 · 1.8s | 225.9 · 1.1s |
| `json_orders` (10 orders) | 213.3 · 0.0s | 230.4 · 5.99s | 225.8 · 7.6s | 231.3 · 9.5s |
| `json_cicd` (10 CI/CD runs) | 203.9 · 0.0s | 180.8 · 0.06s | 184.5 · 0.5s | 181.4 · 1.6s |

---

## What Did NOT Work

- **Direct GPU-to-GPU P2P for DFlash2 over PCIe 2.0 x4:** slower (456–470 vs 473–486 tok/s), VRAM residency anomalies, and 4/14 failed code checks. Keep `STRATA_PEER_NO_P2P=1` and `STRATA_P2P_HANDOFF=0`.
- **>16 rows per DFlash2 group (5–7 drafts on 3x2):** drops from ~618 to 460–489 tok/s due to leaving the fast 16-row kernel path.
- **`STRATA_PF_BATCH=1`:** drops prefill by **-33%** (8125 -> 5469 tok/s).
- **`STRATA_COALESCE_PREFILL=1`, `STRATA_GDN_TC=1`, `STRATA_PIPE_BYIELD_NODRAIN=1`:** no measurable gain over `2560/3072`.
- **`--prefill 3584`:** drops expert residency to 98%.
- **`STRATA_PIPED_READ_PIECE=2560` + `STRATA_BATCH_DECODE_SHARE`:** heavy pipeline drain overhead hurts total throughput compared to `conc1`.
- **`STRATA_GREEN_PREFILL_SMS` / `STRATA_SPLIT_COMMIT_ASYNC=1`:** unsupported on 2x AMD ROCm with `--batch > 0`.
