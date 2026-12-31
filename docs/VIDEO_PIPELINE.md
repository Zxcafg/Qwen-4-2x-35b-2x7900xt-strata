# Image & Long-Video Pipeline (Direct from Strata Server)

Video handling is wired **directly into the Strata server** (`serve/longvideo.py` + `strata-vision-hip`) — no external agent framework is required. Any local video sent through the WebUI or API automatically runs through the pipeline.

---

## Architecture Overview

![Smart Video Pipeline Visual Example](assets/video_pipeline_demo.png)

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
- **Measured (12-minute 1080p clip with on-screen codes):** **72/72 codes** captured in **119 s** (1 slot, sequential 5-min windows); follow-up questions answered in **0.3 s**.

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

### Example Output (Notebook + Summary)

````markdown
## Visual Timeline (4 kept frames out of 72 scanned)

- **[00:00]** Blackboard titled "Quadratic Eq." showing the general form `y = ax² + bx + c`.
- **[00:25]** New line added underneath: discriminant formula `Δ = b² - 4ac` (caught by 32×32 outline delta; blinking cursor at 00:12 skipped).
- **[00:31]** Settled final board after writing stops: adds root formula `x = (-b ± √Δ) / 2a` (cross-fade frame at 00:27 and blank frame at 00:35 dropped).

## Summary

The short lecture derives the quadratic formula in three steps on a chalkboard:
starting from the standard equation `y = ax² + bx + c`, introducing the discriminant
`Δ = b² - 4ac`, and finishing with the closed-form solution `x = (-b ± √Δ) / 2a`.
Only the 3 meaningful board states were sent to the vision model (plus speech
transcript if CPU STT is enabled), avoiding redundant frames during static commentary.
````

### Real Captured Examples (Full-Resolution Sheets)

Source video used for the real-world test: **[youtu.be/ISvT4Yp5dSg](https://youtu.be/ISvT4Yp5dSg)** (`13:07` technical breakdown). All thumbnails are included strictly as a technical demonstration of the frame-change detector — all rights to the original video belong to its creator.

#### 1. Kept vs. Removed Frames (`Before` | `REMOVED` | `After`, `00:08–09:28`)
Each row shows a real filtering decision made by Stage 2 on [youtu.be/ISvT4Yp5dSg](https://youtu.be/ISvT4Yp5dSg):
- **Left column:** kept clean frame *before* the transition.
- **Middle column (red label `REMOVED`):** dropped cross-fade, mid-popup, slide-over, or dimmed transition frame.
- **Right column:** kept clean settled frame *after* the transition.

**Sheet 1 (`00:08–03:12`):**

![Before, Removed, and After — Sheet 1 (00:08-03:12)](assets/video_examples/removed_sheet1_00m-03m.jpg)

**Sheet 2 (`04:33–09:28`):**

![Before, Removed, and After — Sheet 2 (04:33-09:28)](assets/video_examples/removed_sheet2_04m-09m.jpg)

#### 2. 10-Minute Synthetic Chalkboard Test (`10:00` → `28` Kept Frames)
- **Skipped (static, zero change):** `00:00–03:00`, `03:59–08:01`, `08:10–10:00` — over **8.5 minutes** skipped without sending redundant frames to the vision model.
- **Kept (`28` frames):** every new chalk stroke (`F = m * a = 12 N`, `m = 4 kg, a = 3 m/s²`, and `Homework: page 57` at `08:01`).

![10-Minute Synthetic Chalkboard — 28 Kept Frames](assets/video_examples/board_10min_kept.jpg)

#### 3. Full `13:07` YouTube Video — All `272` Stage 1 Frames (`REMOVED` Marked in Red → `256` Clean Kept)
Every single minute of [youtu.be/ISvT4Yp5dSg](https://youtu.be/ISvT4Yp5dSg) (`1,575` frames scanned at 2 fps). All **272** Stage 1 candidates are shown below, with the **16 transition/cross-fade frames dropped by Stage 2** highlighted with a **red border and `REMOVED` badge** — leaving **`256` clean frames** sent to Qwen across free `/slots`:

**Sheet 1 of 6:**

![YouTube Video Contact Sheet 1 of 6](assets/video_examples/youtube_sheet1.jpg)

<details>
<summary><b>Click to expand Sheets 2–6 (remaining minutes of the 13:07 video)</b></summary>

**Sheet 2 of 6:**
![YouTube Video Contact Sheet 2 of 6](assets/video_examples/youtube_sheet2.jpg)

**Sheet 3 of 6:**
![YouTube Video Contact Sheet 3 of 6](assets/video_examples/youtube_sheet3.jpg)

**Sheet 4 of 6:**
![YouTube Video Contact Sheet 4 of 6](assets/video_examples/youtube_sheet4.jpg)

**Sheet 5 of 6:**
![YouTube Video Contact Sheet 5 of 6](assets/video_examples/youtube_sheet5.jpg)

**Sheet 6 of 6:**
![YouTube Video Contact Sheet 6 of 6](assets/video_examples/youtube_sheet6.jpg)

</details>

#### 4. Dynamic Motion Video — Drone Tracking an Airplane (`3 min`, Continuous Camera Motion)
Unlike static slides or a chalkboard, a moving drone camera changes *every pixel* continuously. Below is the detector output on a real **3-minute drone-tracking-airplane flight** — showing that it keeps sharp, well-spaced frames across fast horizon/terrain motion while preserving the tracked aircraft in view:

**Selected frames (Sheet 1, `0.0 s – 35.8 s`):**

![Drone Tracking Airplane — Selected Frames Sheet 1](assets/video_examples/drone_flight_selected_sheet1.jpg)

<details>
<summary><b>Click to expand full 3-minute flight coverage comparison</b></summary>

![Drone Tracking Airplane — Full 3-Minute Coverage](assets/video_examples/drone_flight_coverage.jpg)

</details>

### How Long Does a Full Video Take? (End-to-End Timings)

Total wall-clock time from uploading the video to receiving the final answer — **including** `ffmpeg` frame extraction, 2-stage filtering, parallel Qwen vision descriptions across free `/slots`, CPU speech-to-text (GigaAM ONNX on 8 CPU threads, 0 VRAM), and the final whole-video summary:

| Clip length | Total processing time (start → final answer) | Frames described | Notes |
|---|---:|---:|---|
| `35 s` (English speech) | **1 min 46 s** | 74 | Cold run (no cache) |
| `1 min 51 s` | **~3 min** | 163 | Cold run |
| **`13 min` YouTube video** | **~11 min** | 511 | **Faster than real time** (measured on earlier detector before Stage 2 cut it to 256 frames) |
| Repeat question (`35 s`) | **31 s** | cached | Served from SHA-256 cache |

---

## 4. Step-by-Step Setup

A ready-to-use, self-contained implementation of the smart change-detection pipeline (no external vault or agent framework required) is included at **`scripts/video_watch_standalone.py`**.

1. **Install Python and media dependencies:**
   ```bash
   sudo apt install -y ffmpeg
   pip install numpy Pillow
   ```

2. **Build `strata-vision-hip` for `gfx1100`:**
   Use the vision target from your Strata/Carnelian tree with ROCm `10.2.0a20260930`:
   ```bash
   cmake -G Ninja -S /path/to/strata/tools/vision -B /path/to/build-vision-hip \
     -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_VISION_HIP=ON \
     -DSTRATA_VISION_HIP_ARCHS="gfx1100"
   cmake --build /path/to/build-vision-hip --target strata-vision-hip -j 6
   ```
   Place `mmproj-BF16.gguf` and point `vision.exe` / `vision.mmproj` in `qwen4.json` to it with `"cuda_device": 1` and `"after_engine": true`.

3. **Apply the video patches to Strata (`0.1.78`) in order:**
   ```bash
   cd /path/to/strata
   git apply /path/to/repo/patches/video/vision-after-engine-on-video-port.patch
   git apply /path/to/repo/patches/video/video-webui-on-0.1.78.patch
   git apply /path/to/repo/patches/video/video-upload-1gb.patch
   git apply /path/to/repo/patches/video/video-full-watch.patch
   python3 /path/to/repo/patches/video/longvideo-page-hook.py serve/longvideo.py
   ```

4. **Enable the smart change-detection script directly on the Strata server:**
   ```bash
   export STRATA_VIDEO_PAGE=/path/to/repo/scripts/video_watch_standalone.py
   export STRATA_API_KEY="YOUR_KEY"
   export STRATA_VIDEO_CACHE_DIR="/path/to/video_cache"
   python3 /path/to/strata/strata.py serve --profile qwen4.json --parallel 6
   ```
   Every local video uploaded via `POST /v1/videos/upload` or the WebUI will now run the 2-stage frame detector, parallel free-slot description, final summary, and SHA-256 caching automatically inside Strata. To disable the hook without restarting, unset/rename the script pointed to by `STRATA_VIDEO_PAGE`.

5. **Run standalone (optional CLI test):**
   ```bash
   STRATA_API_KEY="YOUR_KEY" python3 scripts/video_watch_standalone.py /path/to/video.mp4
   ```
