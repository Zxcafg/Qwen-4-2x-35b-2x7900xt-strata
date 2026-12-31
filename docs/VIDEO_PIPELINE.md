# Image & Long-Video Pipeline (Direct from Strata Server)

Video handling is wired **directly into the Strata server** (`serve/longvideo.py` + `strata-vision-hip`) — no external agent framework is required. Any local video sent through the WebUI or API automatically runs through the pipeline.

---

## Architecture Overview

1. **Vision sidecar (`strata-vision-hip`):** runs `mmproj-BF16.gguf` (~0.9 GiB) on GPU1 alongside the LLM trunk.
2. **1 GB video upload endpoint (`patches/video/video-upload-1gb.patch`):** `POST /v1/videos/upload` stores the video once on disk and passes only the file path in subsequent chat requests (`STRATA_UPLOAD_MAX_MB`, `STRATA_VIDEO_MAX_MB`).
3. **Direct short clips & chunked fallback (`patches/video/video-full-watch.patch`):** built directly into Strata.
4. **Smart change-detection pipeline (`patches/video/longvideo-page-hook.py`):** optional `STRATA_VIDEO_PAGE` hook invoked by `serve/longvideo.py` for full scene/change detection, parallel free-slot inference, CPU speech-to-text, and final summarization.

---

## 1. Mandatory Startup Order: `after_engine: true`

Apply `patches/video/vision-after-engine-on-video-port.patch` and keep `"after_engine": true` in the `vision` section of your config.

- **Why:** if `strata-vision-hip` grabs ~958 MiB on GPU1 *before* the main engine starts, the engine runs short of prompt buffer headroom, borrows expert cache slots, and prefill collapses from ~8k to **~1.1–1.3k tok/s**.
- With `after_engine: true`, the LLM allocates 100% of its experts and prompt buffers first, then `strata-vision-hip` starts in the remaining VRAM.

## 2. Base Built-In Mode (`video-full-watch.patch`)

Works out of the box inside `serve/longvideo.py` with no external hook:

- **Videos <= 1 min:** frames extracted at **2 fps** and sent directly (~6–18 s on GPU1; images take ~1 s).
- **Videos > 1 min:** split into **5-minute windows** at **1 fps**, scaled down to max **960x540** pixels by area (preserving aspect ratio). Each window is described with timestamps into a cached markdown notebook (`notebooks/<video>.md`), followed by a concise summary. (No audio.)
- **Measured (12-minute 1080p clip with on-screen codes):** **72/72 codes** captured in **119 s**; follow-up questions answered in **0.3 s**.

## 3. Smart Change-Detection Pipeline (`STRATA_VIDEO_PAGE` Hook)

When `STRATA_VIDEO_PAGE` points to your processing script (enabled by `patches/video/longvideo-page-hook.py`), Strata isolates the script from its own Python/ROCm `LD_LIBRARY_PATH` and streams `PROGRESS ...` lines back to the client while running:

### Stage 1: Outline-Based Change Detection (`select_frames`)
- Scans the video in **60-second windows** at **2 fps**, scaled down by area to 720p (`1280x720`).
- Compares each frame on a `640x360` grayscale copy divided into **`32x32` pixel blocks**.
- Measures new or vanished **outlines** (`EDGE=30`, dilation radius `NEAR=7 px`, block threshold `CHANGE=60`, flat-area fallback `FILL=500`).
  - A pulsing glow, compression shimmer, or blinking cursor is **ignored**.
  - A single new line of chalk/marker on a board inside any `32x32` block **is caught**.
- Compares against the **last 3 sent frames within 5 seconds** so alternating/blinking UI elements are not duplicated.
- When motion stops (`still == 3` consecutive quiet frames), sends the **settled final frame** (`SETTLED=20`) to capture the finished stroke or completed slide.

### Stage 2: Clean-Frame & Transition Filtering
After collecting candidate frames:
1. **`shown` (3 s lookahead):** drops a frame if all its foreground pixels already appear on a kept frame up to 3 seconds later (allowing up to 2 px shift).
2. **`blank`:** drops empty black frames between slides.
3. **`mixed`:** drops cross-dissolve / fade transition frames that are linear combinations of the frame before and after them.
4. **`slides_over`:** drops mid-animation slide-over frames while **always preserving the last crisp frame before each slide change**.
5. Conservative rule: *"When in doubt, the frame stays."*

### Stage 3: Parallel Frame Description Across Free Slots
- Queries `GET /slots` on the local Strata server (`http://127.0.0.1:8090/slots`).
- Dispatches frame-description requests in parallel via `ThreadPoolExecutor` across **`free_slots - 1`** slots — utilizing idle capacity on the 6-slot server while **always reserving at least 1 slot** for interactive chat.
- Sends frame descriptions in batches (up to 16 frames per request when using direct batching, or 1 frame per free slot for crisp slide reads).

### Stage 4: Optional CPU Speech-to-Text
- Speech transcription runs entirely on the **CPU** (e.g., **GigaAM Multilingual v2 / v4** ONNX with `STT_THREADS=8`, ~250–900 MB model), cutting audio into overlapping pieces at pauses.
- Keeping STT on CPU preserves 100% of RX 7900 XT VRAM for the 6x272k LLM and vision sidecar while running faster than real time.

### Stage 5: Final Summary & SHA-256 Caching
- Once all frame descriptions (and optional speech transcript) are complete, a final request generates a **concise summary** (5–10 sentences) covering the entire video.
- Outputs are keyed by the video file's **SHA-256 hash**, so sending the same video again returns the cached result immediately.

### Measured End-to-End Timings (with Smart Pipeline + CPU STT)

| Clip length | Total time (question to answer) | Selected frames |
|---|---:|---:|
| 35 s (English speech) | 1 min 46 s | 74 |
| 1 min 51 s | ~3 min | 163 |
| ~13 min | ~11 min | 511 |
| Repeat request (35 s, cached) | 31 s | cached |
