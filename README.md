# Qwen4-35B-A3B Swift on 2x AMD RX 7900 XT (Strata / Carnelian, ROCm)

![Engine](https://img.shields.io/badge/Engine-Strata%20%2F%20Carnelian%20(HIP)-0A7E8C)
![GPUs](https://img.shields.io/badge/GPUs-2x%20RX%207900%20XT%2020GB-ED1C24)
![Tuning](https://img.shields.io/badge/Power%20Cap-231W%20PPT%20(--80%20mV%20%7C%20VRAM%20%2B100%20MHz)-2EA043)
![Context](https://img.shields.io/badge/Context-6x272K%20(1.63M)-0969DA)
![Solo Decode](https://img.shields.io/badge/Solo%20Decode-203%20tok%2Fs%20(1%20slot)-6E40C9)
![6-Way Decode](https://img.shields.io/badge/6--Way%20Decode-621--642%20tok%2Fs%20(6%20slots)-8957E5)
![Prefill](https://img.shields.io/badge/Prefill-8%2C125%20tok%2Fs%20(7.6--8.0k%20concurrent)-BF8700)
![RAM](https://img.shields.io/badge/LLM%20RAM-~2.9%20GiB%20Private%20(%2Bmmap%20PLE)-1F883D)
![ROCm](https://img.shields.io/badge/ROCm-10.2-CC0000)
![License](https://img.shields.io/badge/License-MIT-blue)

Reproducible patch set, build script, configuration preset, and full benchmarks for running **Qwen4-35B-A3B Swift (`UD-IQ4_XS`)** across **2x Radeon RX 7900 XT (20 GB each, `gfx1100`)** on Linux/ROCm — even with the second GPU on a **PCIe 2.0 x4** slot and an **AVX2-only** CPU.

> Owners of **2x RX 7900 XTX (24 GB each)** get the same patches and even more VRAM headroom for context or expert caching.

## Why This Build? (Key Advantages)

- **6x272K Parallel Context (1.63M Tokens) 100% in VRAM + Always-On Vision:** All 6 slots (`278,528` tokens each), **100% (10,240/10,240) experts**, Dual DFlash2, and `mmproj-BF16` vision fit simultaneously in 2x 20 GB VRAM — zero KV streaming, zero expert offload.
- **621–642 tok/s Aggregate Decode (499 tok/s Even at Full 1.45M Context):** Dual-GPU DFlash2 + 2x3 pipelined groups + 16-row wide verifier + split confidence (`0.35` solo / `0.5` batch) — **203.2 tok/s** solo, **620.9 tok/s** avg (**642.2** peak) on 6x30k, **499.0 tok/s** at full 6x242k (`60/60` exact recall).
- **8,125 tok/s Prefill with Q4_0 KV Cache:** Fast WMMA prompt attention patched for `q4_0` KV saves **~2.6 GiB/GPU** vs `int8` with virtually zero prefill loss and identical recall.
- **Real Concurrent Prefill + Decode (No 4-Second Freezes):** `STRATA_PIPED_CONCURRENT_FORCE=1` keeps 5 active writers streaming at **80–83 tok/s** (**0.45–0.60 s** max stall, 6x shorter) while a 6th session prefills 30k at **7.6–8.0k tok/s**.
- **Near-Zero System RAM Required (~2.9 GiB Private):** `--ssd-experts` + `--ple-io mmap` eliminates the 16.25 GiB duplicate expert copy in RAM and keeps the **`IQ4_NL` PLE/n-gram table** (`160,003,584 × 128`, ~11 GiB) memory-mapped on SSD as evictable OS page cache. The entire running LLM stack uses only **~2.9 GiB** of real non-evictable private/anonymous RAM (`~2.5 GiB` `strata` + `~0.22 GiB` `strata-vision-hip` + `~0.18 GiB` launcher, `Swap: 0`) — runs comfortably on 16–32 GB RAM machines (our 61 GiB host sits at ~46–47 GiB free).
- **Quiet, Undervolted, Budget-Platform Friendly:** Runs on **231 W PPT power cap** (`power1_cap`, -10% from 257 W default PPT; ~270–280 W total board power), underclocked **2500 MHz** max core, **-80 mV** undervolt, and **2600 MHz** VRAM (+100 MHz OC), an **AVX2-only** 2014 Xeon (`-DSTRATA_PORTABLE=ON`), a **PCIe 2.0 x4** second slot, and a **SATA SSD** — no expensive DDR5, PCIe 5.0, or AVX-512 platform required.
- **Built-In Smart Long-Video Pipeline (Direct from Server, Auto-Parallel Across Free Slots):** 1 GB uploads, 2-stage visual change detector (keeps real slide/board edits, drops static/fade frames), optional CPU speech-to-text, and final whole-video summary with SHA-256 caching. Queries `GET /slots` and dynamically dispatches frame descriptions across all idle slots (`free_slots - 1`, up to **5 parallel slots** on a 6-slot server while always reserving 1 slot for interactive chat). Also includes a built-in 1-slot chunked notebook fallback (**12-min 1080p clip: 72/72 codes in 119 s on 1 slot**, 0.3 s cached follow-up).
- **Rock-Solid RDNA3 Stability & Turnkey Patches:** Fixes the ROCm pinned-transfer `illegal memory access` crash (`0/18` crashes), ships a 3-step build script + drop-in JSON preset, and documents every benchmark and failed experiment in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Rig, GPU Tuning & Memory Footprint

| Component | Details |
|---|---|
| **Engine** | Strata `0.2.29` / Carnelian `efc077c` (native HIP/ROCm, patched) |
| **GPUs** | 2x AMD Radeon RX 7900 XT 20 GB (`gfx1100`): GPU0 PCIe 3.0 x16, GPU1 PCIe 2.0 x4 (display on a separate card, unused by LLM) |
| **GPU Tuning (LACT, both cards)** | Max PPT capped at **231 W** (`power1_cap` in LACT, lowest -10% slider from 257 W default PPT; ~270–280 W total board power), underclocked max core **2500 MHz**, voltage offset **-80 mV**, VRAM clock **2600 MHz** (+100 MHz OC) |
| **VRAM — GPU0** (`6x272k` + vision) | `20,035 / 20,464 MiB` (**429 MiB free** idle, **383 MiB** free peak) — 22 layers, 5,632 experts (`8.94 GiB`) + DFlash2 replica |
| **VRAM — GPU1** (`6x272k` + vision) | `19,862 / 20,464 MiB` (**601 MiB free** idle, **558 MiB** free peak) — 18 layers, 4,608 experts (`7.31 GiB`) + DFlash2 replica + `mmproj-BF16` (`958 MiB`) |
| **System RAM Footprint** | **~2.9 GiB real private/anonymous RAM** across the entire LLM stack (`~2.5 GiB` engine + `~0.22 GiB` vision sidecar + `~0.18 GiB` launcher, `0 KiB` swap); the remaining `~12.5 GiB` in RSS is clean, instantly evictable OS page cache for the memory-mapped `IQ4_NL` PLE table on SSD (host: **64 GB DDR4-2400 server RAM**, 61 GiB usable, **~46–47 GiB free**; runs comfortably on 16–32 GB RAM hosts) |
| **CPU / Storage** | Intel Xeon E5-2699 v3 (**AVX2 only**, no AVX-512), SATA SSD (PLE/n-gram table memory-mapped) |
| **OS / Stack** | Ubuntu `26.04.1 LTS`, Linux `7.0.0-48-generic` (`amdgpu.ppfeaturemask=0xfff7ffff`), ROCm `10.2.0a20260930`, Carnelian `efc077c` |

![Q4 KV Attention and VRAM Breakdown](docs/assets/q4_kv_and_vram.png)

> **Call for Community Benchmarks (Full-Width PCIe 3.0 / 4.0 / 5.0):**
> All numbers below were measured with **GPU1 bottlenecked on PCIe 2.0 x4**. On our board, direct GPU-to-GPU (P2P) bandwidth measured only **1.4–1.7 GB/s** — virtually identical to staging through host RAM (**1.5 GB/s**), even though P2P cut latency in half (**23–31 µs** vs **59 µs**). Because of that PCIe 2.0 x4 ceiling, direct GPU-to-GPU transfer gave no speedup on this machine.
> If you have **2x RX 7900 XT / 7900 XTX on full-width PCIe 3.0 / 4.0 / 5.0 (x8/x8 or x16/x16)**, please test this build (and P2P transfers) and share your numbers in Issues — full-bandwidth PCIe lanes could unlock a noticeable extra boost on top of 620–642 tok/s!

## Headline Numbers (Measured on 2x RX 7900 XT 20 GB)

![Decode Scaling 1-6 Sessions](docs/assets/decode_scaling.png)

![Concurrent Prefill and Decode](docs/assets/concurrent_prefill_decode.png)

| Metric | Baseline (`q4fast`, Q4 KV) | Final (`wide32` + Dual DF2) | Delta |
|---|---:|---:|---|
| **Max parallel context** (all experts in VRAM + vision) | 6 x 256k (1.57M) | **6 x 272k (1.63M)** | +16k/slot |
| **1-session decode** (30k ctx, `--draft-conf 0.35`) | 193.8 tok/s | **203.2 tok/s** | +4.8% |
| **6-session decode** (30k ctx, `STRATA_BATCH_DF2_CONF=0.5`) | 457.9 tok/s | **620.9 tok/s** (peak **642.2**) | **+35.6%** |
| **6-session decode at full ~242k ctx** (1.45M tokens) | — | **499.0 tok/s** (81–84/slot) | 60/60 codes |
| **6-session prefill** (30k ctx) | 7750 tok/s | **8073–8125 tok/s** | +4.8% |
| **5 writers during 6th prefill (30k)** | 9–17 tok/s (3.7 s stall) | **80–83 tok/s** (**0.55–0.64 s stall**) | **5–9x faster, 6x shorter stall** |
| **1 writer during 2nd prefill (30k)** | stalled | **21.6 tok/s** (0.51 s stall, 8062 pf) | smooth streaming |
| **Long video input (12 min, 1080p, 1-slot chunked)** | not supported | **119 s** (72/72 codes, 0.3 s follow-up) | 1-slot mode; smart hook scales up to 5 free slots |

All benchmarks preserve `--ssd-experts` and `--ple-io mmap` (zero duplicate 16 GiB expert copy in system RAM, zero `KV streaming`). All speed and quality runs above use **`/no_think`** (`temperature=0`, thinking disabled per prompt, server profile `"effort": "low"`). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for every full table, quality check, and failed experiment.

### Real-World Workloads (1–6 Sessions) & Native Reasoning Effort

Averaged across **3 distinct prompts per category** (Code: Python async client, Rust worker pool, C++20 TTL LRU cache · Prose: 3 essays · JSON: 3 schemas) at `temperature=0` across Qwen4's native reasoning levels (**`off` / `low` / `high` / `xhigh`**; Qwen4 has no `medium` level):

![Real-World Workload Scaling 1 to 6 Sessions](docs/assets/workload_scaling_1_to_6.png)

![Solo Decode Speed and Thinking Time by Effort](docs/assets/workload_and_reasoning.png)

| Sessions (`effort=off`) | Code (Py/Rust/C++) | Prose (3 essays) | JSON (3 schemas) |
|---:|---:|---:|---:|
| **1 (solo avg)** | **220.0 tok/s** | **132.0 tok/s** | **220.1 tok/s** |
| **2** | 193.8 tok/s | 148.8 tok/s | 307.5 tok/s |
| **3** | 246.2 tok/s | 205.0 tok/s | 330.5 tok/s |
| **4** | 295.4 tok/s | 222.9 tok/s | 385.4 tok/s |
| **5** | 496.8 tok/s | 177.5 tok/s | 495.1 tok/s |
| **6 (`off`)** | **592.0 tok/s** (98.7/slot) | **327.4 tok/s** (54.6/slot) | **622.8 tok/s** (103.8/slot) |
| **6 (`high`, thinking on)** | 430.7 tok/s (23.5s think) | 257.6 tok/s (12.9s think) | 570.3 tok/s (5.9s think) |

**Solo thinking times (3-task avg):** `off` **0.0 s** · `low` **0.5 / 1.4 / 2.1 s** (Code / Prose / JSON) · `high` **13.7 / 11.5 / 3.3 s** · `xhigh` **17.9 / 11.2 / 4.1 s**. Full per-task breakdown (Python vs Rust vs C++) and `low` 1–6 scaling are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#9-real-world-workloads-16-sessions--native-qwen4-reasoning-effort).

## Exact Software & Toolchain Versions

| Component | Exact Version |
|---|---|
| OS | `Ubuntu 26.04.1 LTS` |
| Kernel | `Linux 7.0.0-48-generic` (`amdgpu.ppfeaturemask=0xfff7ffff`) |
| ROCm SDK (Python venv) | `10.2.0a20260930` (`rocm`, `rocm-sdk-core`, `rocm-sdk-devel`, `rocm-sdk-device-gfx1100`, `rocm-sdk-libraries`) |
| CMake / Ninja | `4.2.3` / `1.13.2` |
| Python | `3.14.4` (host) / `3.12` (Strata launcher venv) |
| FFmpeg | `8.0.1` |
| Engine base | `android-imdad/Carnelian` commit `efc077c` (`v2026.12.15`, `rx7900xtx` branch) |
| Server / launcher | `Niko1221/Strata` `0.2.29` (build `0.1.78`) |
| hipBLASLt tuning table | `gfx1100-hipblaslt-100500.txt` (from Carnelian `terminal/tools/hip/`) |

## Model, Quantization & Weights

No model weights are modified or distributed in this repository. Use the standard upstream files:

- **Base model:** `unsloth/Qwen4-35B-A3B-GGUF` — Swift heretic **`UD-IQ4_XS`** trunk40 pack (`swift-heretic-IQ4_XS-trunk40.gguf` + `pack/`).
- **PLE / n-gram table:** `IQ4_NL` (`per_layer_token_embd.weight`, `160,003,584 × 128`, ~11 GiB on disk), from `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` (`UD-Q4_K_M` shard 2 of 2), kept on SSD via `--ple-io mmap`.
- **Speculative drafter:** `DFlash2` `Q8_0` pack (`qwen3.8-flash-next-dflash2.q8.pack`).
- **Vision projector:** `mmproj-BF16.gguf` (~0.9 GiB, placed on GPU1 via `strata-vision-hip` with `after_engine: true`).
- **KV cache quantization:** **`q4_0`** for both K and V (Walsh-Hadamard rotated), using the fast WMMA prompt attention kernel. Compared against `int8`, `q4_0` saves **~2.6 GiB per GPU** with practically **zero prefill regression** (7420–7830 vs 7520–8030 tok/s) and identical recall (40/40 codes).

## Quick Start (3 Steps)

1. **Build patched `strata` (portable AVX2 + AVX-512):**
   ```bash
   ROCM_PACKAGES=/path/to/rocm-venv/lib/python3.14/site-packages ./scripts/build.sh
   ```
   This clones `android-imdad/Carnelian` at `efc077c`, applies `patches/df2-wide32-efc077c.patch`, and builds `strata` with `-DSTRATA_PORTABLE=ON -DSTRATA_WINDOW_MAX_T=32`.

2. **Prepare your profile JSON:**
   Copy `config/qwen4-6x272k-2x7900xt.example.json` to `qwen4.json`, replace `/path/to/...` with your actual paths and set a real `api_key`.
   Or apply the preset onto an existing Strata profile:
   ```bash
   python3 scripts/apply-preset.py /path/to/base.json config/df2-wide32.preset.json /path/to/build/strata qwen4.json
   ```

3. **Start the server:**
   ```bash
   python3 /path/to/strata/strata.py serve --profile qwen4.json --parallel 6
   ```

## Summary of Engineering Changes

### 1. Q4_0 KV Cache + Fast WMMA Prompt Attention
Previously, fast WMMA prompt attention only supported `int8` KV caches, causing `q4_0` KV to fall back to a slow kernel (~5.1–5.4k tok/s prefill). Updating the kernel to unpack `q4_0` blocks into `int8` with per-32-element scales (taking `|scale|` since `q4_0` scales can be negative) restored full prefill speed (**7.4–7.8k tok/s** at 187k–250k) while saving **~2.6 GiB/GPU** over `int8`. That freed enough VRAM to run **6 x 272k** (1.63M total context) with 100% resident experts and vision.

### 2. Dual-GPU DFlash2 + 2x3 Pipelined Groups + Wide Verifier
- The main Qwen4 trunk is split across two GPUs (`--layer-split 22`): layers 0–21 on GPU0 (5632 expert slots, 8.94 GiB), layers 22–39 on GPU1 (4608 expert slots, 7.31 GiB) — **100% (10,240/10,240) of experts resident in VRAM**.
- **Two DFlash2 weight replicas** (one per GPU) share weights within each GPU while keeping private K/V rings and draft states per slot (even slots draft on GPU0, odd slots draft on GPU1).
- **2x3 pipelined groups** (`--batch-groups 2`): each group runs 3 slots together while the other group runs on the opposite GPU (~270 -> ~490 tok/s even before multi-token drafting).
- Verifier window limit expanded from 8 to **16 rows** (compiled with `STRATA_WINDOW_MAX_T=32`, runtime `STRATA_DF2_GROUP_LIMIT=16`). At 4 drafts per slot, each group uses `3 x (1 + 4) = 15` rows — hitting **618–642 tok/s**. Exceeding 16 rows (5–7 drafts) falls off the fast 16-row kernel path and drops to 460–489 tok/s.

### 3. Split Draft Confidence Threshold (`0.35` solo / `0.5` batch)
Because the launcher only inspects `--expert-cache 5632` (GPU0) instead of the combined 10,240 resident experts across both GPUs, it auto-selected a conservative `--draft-conf 0.7`. Setting:
- `--draft-conf 0.35` (via `user_args`, for 1 active session) -> **203.2 tok/s** solo
- `STRATA_BATCH_DF2_CONF=0.5` (for 2–6 active sessions) -> **620.9 tok/s** avg (**642.2** peak, **+9.8%** vs `0.7`, 13/13 codes)

### 4. Concurrent Prefill + Decode (`STRATA_PIPED_CONCURRENT_FORCE=1`)
With `--ssd-experts`, the engine normally disables `STRATA_PIPED_CONCURRENT=1` because `src.stages_blobs()` flags the expert source as staged. When `all_experts_resident == true` and the prompt path allocates its own buffers (no cache slot borrowing), disk staging is not touched during prompt reads. Adding opt-in `STRATA_PIPED_CONCURRENT_FORCE=1` unlocks true concurrent prefill + decode:
- 5 active writers during a 30k prefill jump from **9–17 tok/s** (3.7 s total freeze) to **80–83 tok/s** (**0.55–0.64 s max gap**).
- 1 active writer during a 30k prefill runs at **21.6 tok/s** (**0.51 s max gap**, 8062 tok/s prefill).
- Zero crashes, zero memory faults, `0.0 MB from storage` during requests.

### 5. Image & Smart Long-Video Pipeline (Direct from Strata Server)
Patches in `patches/video/` wire multimodal image and long-video handling **directly into the Strata server** (no external agent framework needed). Full architecture and thresholds: [docs/VIDEO_PIPELINE.md](docs/VIDEO_PIPELINE.md).

![Smart Video Pipeline Example](docs/assets/video_pipeline_demo.png)
- **`after_engine: true` (`vision-after-engine-on-video-port.patch`):** mandatory so the LLM allocates its prompt buffers before `strata-vision-hip` claims ~958 MiB on GPU1 (otherwise prefill collapses to ~1.1–1.3k tok/s).
- **1 GB video upload endpoint (`video-upload-1gb.patch`):** `POST /v1/videos/upload` stores video files once and passes only the file path in chat requests (`STRATA_UPLOAD_MAX_MB`, `STRATA_VIDEO_MAX_MB`).
- **Built-in chunked notebook (`video-full-watch.patch`):** clips **<= 1 min** go directly at **2 fps** (~6–18 s); longer videos split into **5-min windows** at **1 fps** / max **960x540** into a cached markdown notebook + summary (**12-min 1080p clip: 72/72 codes in 119 s on 1 slot**, follow-up **0.3 s**).
- **Smart change-detection hook (`longvideo-page-hook.py` + `scripts/video_watch_standalone.py`):**
  - Ready-to-run standalone script wired directly into Strata via `STRATA_VIDEO_PAGE` (no external framework required).
  - 2-stage detector on `640x360` grayscale `32x32` blocks catches real outline changes (e.g., chalk on a board), ignores blinking cursors/jitter, adds the settled final frame (`SETTLED`), and drops black/fade/mid-slide transition frames (*"when in doubt, keep the frame"*).
  - **Parallel free-slot inference:** queries `GET /slots` and describes frames concurrently across `free_slots - 1` slots (always reserving 1 slot for interactive users).
  - **Optional CPU speech-to-text** (e.g., GigaAM ONNX on 8 CPU threads — leaves 100% of GPU VRAM for the 6x272k LLM).
  - **Final whole-video summary** + **SHA-256 caching** (measured: 35 s -> 74 frames in 1m46s; ~13 min -> 511 frames in ~11 min).

### 6. RDNA3 / Linux Stability & Memory Discipline
- `GPU_PINNED_MIN_XFER_SIZE=1048576` — workaround for ROCm `illegal memory access` during small pinned transfers (~1/6 crash rate -> 0/18).
- `STRATA_GDN_CHUNKED=1` — **+4.6–6% prefill**.
- `STRATA_SPLIT_OVERLAP=1` — **+17% solo decode** on layer split.
- `--ssd-experts` + `--ple-io mmap` — keeps the 11.5 GiB PLE table in OS page cache on SSD without duplicating 16.25 GiB of experts in RAM.
- `-DSTRATA_PORTABLE=ON` — compiles CPU fallback kernels compatible with **AVX2-only** CPUs (no AVX-512 required).
- Kernel boot arg `amdgpu.ppfeaturemask=0xfff7ffff` — required for LACT fan curves on RX 7900 XT (kernel 7.0+).

## Note on 6x272k VRAM Headroom

With `--max-context 278528 --kv-resident 278528 --vram-reserve-mib 64` and `vision` active:
- **GPU0:** 20,035 / 20,464 MiB used (**429 MiB free** at idle; **383 MiB** free at peak)
- **GPU1:** 19,862 / 20,464 MiB used (**601 MiB free** at idle; **558 MiB** free at peak)

Do not run other GPU-heavy processes on those two cards. If you want extra safety margin, set `--max-context 262144 --kv-resident 262144 --vram-reserve-mib 400` (~780 / ~940 MiB free).

## Licenses & Attribution

Built on top of:
- [Strata](https://github.com/Niko1221/Strata) (MIT — see [LICENSE](LICENSE))
- [Carnelian](https://github.com/android-imdad/Carnelian) (MIT — see [LICENSE.Carnelian](LICENSE.Carnelian))
- Third-party model/drafter notices preserved in [notices/](notices/)
