#!/usr/bin/env python3
"""Generate dark-theme GitHub-matching benchmark charts and video pipeline diagram."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# GitHub Dark palette
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
PURPLE = "#a371f7"
ORANGE = "#d29922"
RED = "#f85149"
GRAY = "#6e7681"
CYAN = "#39c5cf"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
})


def style_ax(ax, grid_axis="y"):
    ax.set_facecolor(PANEL)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.55)
    ax.set_axisbelow(True)


def make_decode_scaling():
    sessions = np.array([1, 2, 3, 4, 5, 6])
    q4fast = np.array([193.8, 180.3, 270.7, 242.6, 318.6, 457.9])
    final = np.array([203.2, 335.9, 426.3, 511.5, 539.4, 620.9])

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    style_ax(ax)

    w = 0.36
    b1 = ax.bar(sessions - w / 2, q4fast, width=w, color=GRAY, edgecolor="none",
                label="q4fast (stock baseline)")
    b2 = ax.bar(sessions + w / 2, final, width=w, color=GREEN, edgecolor="none",
                label="wide32 + Dual DFlash2 (final)")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.0f}",
                ha="center", va="bottom", fontsize=8.5, color=MUTED, fontweight="bold")
    for i, bar in enumerate(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.1f}",
                ha="center", va="bottom", fontsize=9, color=TEXT, fontweight="bold")

    # Reference line: full 6x242k context
    ax.axhline(499.0, color=CYAN, linestyle="--", linewidth=1.5, alpha=0.9)
    ax.text(1.05, 512, "Full 6x242k ctx (1.45M tokens): 499.0 tok/s  [60/60 codes]",
            color=CYAN, fontsize=9, fontweight="bold", va="bottom")

    # Annotations for solo and 6-way peak
    ax.annotate("conf 0.35", xy=(1 + w / 2, 203.2), xytext=(1 + w / 2, 265),
                ha="center", fontsize=8, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9))
    ax.annotate("conf 0.5 · peak 642.2\n(+35.6% vs stock)",
                xy=(6 + w / 2, 620.9), xytext=(5.15, 675),
                ha="center", fontsize=8.5, color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))

    ax.set_xticks(sessions)
    ax.set_xticklabels([f"{s} session{'s' if s > 1 else ''}" for s in sessions])
    ax.set_ylabel("Aggregate Decode Speed (tok/s)", fontsize=10.5)
    ax.set_ylim(0, 745)
    ax.set_title("Aggregate Decode Scaling: 1 to 6 Active Sessions (30k ctx, 2x RX 7900 XT, /no_think)",
                 fontsize=12.5, fontweight="bold", pad=14)
    ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID, fontsize=9.5)

    fig.text(0.99, 0.015, "ROCm 10.2 · 231W cap / -80 mV · 100% resident experts · --ssd-experts --ple-io mmap",
             ha="right", va="bottom", fontsize=7.8, color=MUTED)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_DIR / "decode_scaling.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_dflash2_cliff_and_conf():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Left: 2x3 verifier cliff
    style_ax(ax1)
    labels = ["1d\n(6r)", "2d\n(9r)", "3d\n(12r)", "4d\n(15r)", "5d\n(18r)", "6d\n(21r)", "7d\n(24r)"]
    vals = [473.5, 534.8, 594.3, 617.8, 488.6, 459.6, 467.7]
    colors = [BLUE, BLUE, BLUE, GREEN, RED, RED, RED]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.62, color=colors, edgecolor="none")
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")

    ax1.axvline(3.5, color=RED, linestyle="--", linewidth=1.6)
    ax1.text(3.62, 665, "16-row fast\nkernel limit", color=RED, fontsize=8.5,
             fontweight="bold", va="top")
    ax1.text(3.0, 660, "Optimum", color=GREEN, fontsize=8.5, fontweight="bold", ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("6-Way Decode (tok/s)", fontsize=10)
    ax1.set_ylim(0, 710)
    ax1.set_title("2x3 DFlash2 Verifier Cliff (Rows / Group)", fontsize=11.5, fontweight="bold", pad=12)

    # Right: draft-conf tuning on live 6x272k
    style_ax(ax2)
    confs = ["0.7\n(auto default)", "0.35\n(solo best)", "0.5\n(batch best)"]
    solo = [182.4, 203.2, 189.4]
    batch = [565.4, 615.1, 620.9]
    xc = np.arange(len(confs))
    w = 0.34
    bs = ax2.bar(xc - w / 2, solo, width=w, color=BLUE, label="1-session solo (30k)")
    bb = ax2.bar(xc + w / 2, batch, width=w, color=PURPLE, label="6-way avg (30k)")

    for bar in bs:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")
    for bar in bb:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")

    ax2.annotate("peak 642.2\n(+9.8% vs 0.7)", xy=(2 + w / 2, 652), xytext=(2.0, 692),
                 ha="center", fontsize=8.2, color=GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))

    ax2.set_xticks(xc)
    ax2.set_xticklabels(confs, fontsize=9)
    ax2.set_ylabel("Decode Speed (tok/s)", fontsize=10)
    ax2.set_ylim(0, 775)
    ax2.set_title("Split --draft-conf Tuning (Live 6x272k)", fontsize=11.5, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", facecolor=BG, edgecolor=GRID, fontsize=8.8)

    plt.tight_layout(pad=2.0)
    fig.savefig(OUT_DIR / "dflash2_cliff_and_conf.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_q4_kv_and_vram():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9),
                                   gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Q4_0 KV WMMA prefill comparison (midpoints of measured ranges)
    style_ax(ax1)
    ctxs = ["187k context", "250k context"]
    int8_vals = [7950, 7545]
    q4_before = [5370, 5140]
    q4_after = [7730, 7495]
    x = np.arange(len(ctxs))
    w = 0.25

    b1 = ax1.bar(x - w, int8_vals, width=w, color=BLUE, label="int8 KV (baseline)")
    b2 = ax1.bar(x, q4_before, width=w, color=RED, label="q4_0 before patch (fallback)")
    b3 = ax1.bar(x + w, q4_after, width=w, color=GREEN, label="q4_0 after WMMA patch")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 130, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=8.2, color=TEXT, fontweight="bold")

    ax1.text(0.5, 9200, "~2.6 GiB/GPU saved vs int8 · 40/40 exact recall",
             ha="center", va="center", fontsize=8.6, color=CYAN, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctxs, fontsize=9.8)
    ax1.set_ylabel("Prefill Speed (tok/s)", fontsize=10)
    ax1.set_ylim(0, 9800)
    ax1.set_title("Q4_0 KV Fast WMMA Prompt Attention", fontsize=11.5, fontweight="bold", pad=12)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
               facecolor=BG, edgecolor=GRID, fontsize=8.2)

    # Right: Stacked horizontal VRAM breakdown at 6x272k
    style_ax(ax2, grid_axis="x")
    y = np.array([1, 0])  # GPU0 on top, GPU1 below
    bh = 0.50

    # GPU0: 20,464 MiB total; 9,155 MiB (8.94 GiB) experts, 10,880 MiB KV+DF2+buf, 429 MiB free
    # GPU1: 20,464 MiB total; 7,485 MiB (7.31 GiB) experts, 958 MiB vision, 11,419 MiB KV+DF2+buf, 601 MiB free
    exp = np.array([9155, 7485])
    vis = np.array([0, 958])
    kv_df2 = np.array([10880, 11419])
    free = np.array([429, 601])

    ax2.barh(y, exp, height=bh, color=BLUE, label="Resident Experts (10,240/10,240)")
    ax2.barh(y, vis, left=exp, height=bh, color=ORANGE, label="mmproj-BF16 Vision (958 MiB)")
    ax2.barh(y, kv_df2, left=exp + vis, height=bh, color=PURPLE, label="Q4 KV (6x272k) + DF2 + Buffers")
    ax2.barh(y, free, left=exp + vis + kv_df2, height=bh, color=GREEN, label="Free VRAM (idle)")

    # Internal labels
    ax2.text(exp[0] / 2, y[0], "22L\n8.94 GiB", ha="center", va="center",
             color=BG, fontsize=8.6, fontweight="bold")
    ax2.text(exp[1] / 2, y[1], "18L\n7.31 GiB", ha="center", va="center",
             color=BG, fontsize=8.6, fontweight="bold")
    ax2.text(exp[1] + vis[1] / 2, y[1], "Vis", ha="center", va="center",
             color=BG, fontsize=7.2, fontweight="bold")
    ax2.text(exp[0] + kv_df2[0] / 2, y[0], "10.6 GiB\nKV + DF2", ha="center", va="center",
             color=TEXT, fontsize=8.4, fontweight="bold")
    ax2.text(exp[1] + vis[1] + kv_df2[1] / 2, y[1], "11.2 GiB\nKV + DF2", ha="center", va="center",
             color=TEXT, fontsize=8.4, fontweight="bold")

    ax2.text(20464 + 280, y[0], "429 MiB\nfree", ha="left", va="center",
             color=GREEN, fontsize=8.3, fontweight="bold")
    ax2.text(20464 + 280, y[1], "601 MiB\nfree", ha="left", va="center",
             color=GREEN, fontsize=8.3, fontweight="bold")

    ax2.axvline(20464, color=TEXT, linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["GPU0\n(PCIe 3.0 x16)", "GPU1\n(PCIe 2.0 x4)"], fontsize=9.2)
    ax2.set_xlabel("VRAM Usage (MiB out of 20,464 MiB per RX 7900 XT)", fontsize=9.8)
    ax2.set_xlim(0, 23600)
    ax2.set_title("VRAM Footprint at 6x272k (1.63M ctx) + Vision", fontsize=11.5, fontweight="bold", pad=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2,
               facecolor=BG, edgecolor=GRID, fontsize=8.2)

    plt.tight_layout(rect=[0, 0.08, 1, 1], pad=1.8)
    fig.savefig(OUT_DIR / "q4_kv_and_vram.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_concurrent_prefill_decode():
    modes = ["conc0\n(stock)", "conc1\n(FORCE=1)", "piece2560\n(SHARE=0.5)", "piece2560\n(SHARE=1.0)"]
    writer_spd = [13.2, 67.5, 181.1, 273.1]      # conc0: mid of 9.1-17.3; conc1: mid of 52-83
    max_stall = [3.67, 0.53, 0.70, 0.69]         # seconds
    prefill_spd = [8251, 7785, 2692, 2170]       # conc0: mid 8146-8356; conc1: mid 7584-7985

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    x = np.arange(len(modes))

    # Left: Writer speed (bars) + max stall (secondary line/markers)
    style_ax(ax1)
    bar_colors = [GRAY, GREEN, ORANGE, ORANGE]
    bars = ax1.bar(x, writer_spd, width=0.55, color=bar_colors, label="5 writers decode (tok/s)")
    for i, bar in enumerate(bars):
        h = bar.get_height()
        lbl = "9–17" if i == 0 else ("52–83" if i == 1 else f"{h:.0f}")
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 7, lbl,
                 ha="center", va="bottom", fontsize=8.8, color=TEXT, fontweight="bold")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["left"].set_visible(False)
    ax1r.spines["right"].set_color(RED)
    ax1r.spines["bottom"].set_color(GRID)
    ax1r.plot(x, max_stall, color=RED, marker="o", markersize=8, linewidth=2.0,
              label="Max stall (s)")
    for xi, st in zip(x, max_stall):
        dy = -0.34 if xi == 1 else (0.18 if xi != 0 else 0.16)
        va = "top" if xi == 1 else "bottom"
        ax1r.text(xi, st + dy, f"{st:.2f}s", ha="center", va=va,
                  fontsize=8.3, color=RED, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.14", facecolor=BG, edgecolor="none", alpha=0.72))
    ax1r.set_ylabel("Max Freeze / Stall (seconds)", color=RED, fontsize=9.8)
    ax1r.tick_params(axis="y", colors=RED)
    ax1r.set_ylim(0, 4.9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=8.8)
    ax1.set_ylabel("Active Writers Decode (tok/s)", fontsize=9.8)
    ax1.set_ylim(0, 330)
    ax1.set_title("5 Writers During 6th 30k Prefill: Speed vs Stall", fontsize=11.2, fontweight="bold", pad=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left",
               facecolor=BG, edgecolor=GRID, fontsize=8.3)

    # Right: Prefill throughput + 14s total output callouts
    style_ax(ax2)
    p_colors = [BLUE, GREEN, GRAY, GRAY]
    bp = ax2.bar(x, prefill_spd, width=0.55, color=p_colors)
    for bar in bp:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 150, f"{h:.0f}",
                 ha="center", va="bottom", fontsize=9, color=TEXT, fontweight="bold")

    ax2.annotate("~5,800 tok in 14s\n(1.5x more output!)",
                 xy=(1, 8250), xytext=(1.65, 8950),
                 ha="center", fontsize=8.4, color=GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax2.annotate("~3,850 tok\nin 14s",
                 xy=(3, 2650), xytext=(3.0, 4050),
                 ha="center", fontsize=8.1, color=MUTED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))

    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=8.8)
    ax2.set_ylabel("6th Session Prefill Speed (tok/s)", fontsize=9.8)
    ax2.set_ylim(0, 10200)
    ax2.set_title("Prefill Throughput & 14s Total Writer Output", fontsize=11.2, fontweight="bold", pad=12)

    plt.tight_layout(pad=2.0)
    fig.savefig(OUT_DIR / "concurrent_prefill_decode.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_video_pipeline_demo():
    fig = plt.figure(figsize=(13.0, 6.2), facecolor=BG)
    fig.text(0.5, 0.955, "Smart Long-Video Pipeline: 2-Stage Change Detection & Parallel Slot Dispatch",
             ha="center", va="top", fontsize=13.5, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.912, "Illustrative storyboard showing how Stage 1–2 filters frames before sending them across free /slots (synthetic example frames)",
             ha="center", va="top", fontsize=9.2, color=MUTED)

    frames = [
        ("00:00", "KEPT (Initial)", GREEN, "initial"),
        ("00:12", "SKIPPED (Δedge < 60)", GRAY, "cursor"),
        ("00:25", "KEPT (Outline Δ)", GREEN, "newline"),
        ("00:27", "DROPPED (Fade/Mixed)", RED, "fade"),
        ("00:31", "KEPT (SETTLED)", BLUE, "settled"),
        ("00:35", "DROPPED (Blank)", RED, "blank"),
    ]

    fw = 0.145
    fh = 0.34
    gap = 0.014
    total_w = len(frames) * fw + (len(frames) - 1) * gap
    x0 = (1.0 - total_w) / 2
    y_top = 0.49

    for idx, (ts, badge, bcolor, kind) in enumerate(frames):
        fx = x0 + idx * (fw + gap)
        ax = fig.add_axes([fx, y_top, fw, fh])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.set_xticks([])
        ax.set_yticks([])

        if kind == "blank":
            ax.set_facecolor("#05070a")
            ax.text(5, 3.6, "[ black frame ]", ha="center", va="center",
                    fontsize=8.5, color="#484f58", style="italic")
        else:
            ax.set_facecolor("#112219" if kind != "fade" else "#1a1f24")
            # Chalkboard header line
            ax.text(0.6, 5.7, "Quadratic Eq.", fontsize=8.3, color="#d0e8d8" if kind != "fade" else "#7d8590",
                    fontweight="bold")
            ax.text(0.6, 4.3, "y = ax² + bx + c", fontsize=8.2,
                    color="#eefcf2" if kind != "fade" else "#6e7681")
            if kind == "cursor":
                ax.plot([7.7, 7.7], [3.95, 4.75], color="#3fb950", lw=1.8)
                ax.text(5, 2.0, "cursor blink only", ha="center", fontsize=6.9, color=MUTED)
            elif kind == "newline":
                # Highlighted 32x32 change blocks
                rect1 = patches.Rectangle((0.45, 2.2), 2.8, 1.3, linewidth=1.2,
                                          edgecolor=GREEN, facecolor=GREEN, alpha=0.22)
                rect2 = patches.Rectangle((3.3, 2.2), 3.1, 1.3, linewidth=1.2,
                                          edgecolor=GREEN, facecolor=GREEN, alpha=0.22)
                ax.add_patch(rect1)
                ax.add_patch(rect2)
                ax.text(0.6, 2.85, "Δ = b² − 4ac", fontsize=8.2, color="#fff8c5", va="center")
                ax.text(5, 1.35, "32×32 block Δ", ha="center", fontsize=6.8, color=GREEN)
            elif kind == "fade":
                ax.text(0.6, 2.85, "Δ = b² − 4ac", fontsize=8.2, color="#8b949e", alpha=0.55)
                ax.text(2.4, 3.6, "NEXT SLIDE", fontsize=9.8, color="#e6edf3",
                        alpha=0.32, fontweight="bold", rotation=8)
                ax.text(5, 1.35, "cross-dissolve blend", ha="center", fontsize=6.8, color=RED)
            elif kind == "settled":
                ax.text(0.6, 2.85, "Δ = b² − 4ac", fontsize=8.2, color="#eefcf2")
                ax.text(0.6, 1.55, "x = (-b ± √Δ) / 2a", fontsize=7.6, color=CYAN, fontweight="bold")

        # Timestamp chip
        ax.text(0.45, 6.45, ts, fontsize=7.2, color=TEXT, fontweight="bold",
                va="center", bbox=dict(boxstyle="round,pad=0.18", facecolor="#0d1117",
                                       edgecolor=GRID, alpha=0.9))

        for sp in ax.spines.values():
            sp.set_edgecolor(bcolor)
            sp.set_linewidth(2.0 if "KEPT" in badge else 1.2)

        # Status badge underneath frame
        fig.text(fx + fw / 2, y_top - 0.038, badge, ha="center", va="center",
                 fontsize=7.6, fontweight="bold", color=TEXT if bcolor != GRAY else MUTED,
                 bbox=dict(boxstyle="round,pad=0.28", facecolor=bcolor,
                           edgecolor="none", alpha=0.88 if bcolor != GRAY else 0.45))

    # Bottom row: Architecture pipeline diagram
    axp = fig.add_axes([0.03, 0.06, 0.94, 0.31])
    axp.set_xlim(0, 100)
    axp.set_ylim(0, 26)
    axp.axis("off")

    boxes = [
        (1.0, 6.5, 17.0, 13.0, BLUE, "1. Video Upload",
         "POST /v1/videos/upload\nUp to 1 GB stored once\nPath passed to chat"),
        (21.5, 6.5, 20.0, 13.0, GREEN, "2. Change Detector",
         "Stage 1: 640×360, 32×32\nStage 2: drop blank,\nmixed & slide-over"),
        (45.0, 11.2, 26.0, 9.2, PURPLE, "3a. Parallel /slots",
         "GET /slots -> free_slots - 1\nUp to 5 parallel slots (1 reserved)"),
        (45.0, 2.0, 26.0, 7.6, ORANGE, "3b. Optional CPU STT",
         "GigaAM ONNX (8 CPU threads)\n0 MiB GPU VRAM used"),
        (74.5, 6.5, 24.5, 13.0, CYAN, "4. Notebook + Summary",
         "Timestamped markdown\n5–10 sentence summary\nSHA-256 cached (0.3s follow-up)"),
    ]

    for bx, by, bw, bh, bc, title, body in boxes:
        patch = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.4,rounding_size=1.2",
                               facecolor=PANEL, edgecolor=bc, linewidth=1.8)
        axp.add_patch(patch)
        axp.text(bx + bw / 2, by + bh - 2.6, title, ha="center", va="center",
                 fontsize=9.2, fontweight="bold", color=bc)
        axp.text(bx + bw / 2, by + (bh - 3.0) / 2, body, ha="center", va="center",
                 fontsize=7.6, color=TEXT, linespacing=1.42)

    arrows = [
        ((18.5, 13.0), (21.1, 13.0), TEXT),
        ((42.0, 15.0), (44.6, 15.8), PURPLE),
        ((42.0, 10.5), (44.6, 5.8), ORANGE),
        ((71.4, 15.8), (74.1, 14.5), CYAN),
        ((71.4, 5.8), (74.1, 10.5), CYAN),
    ]
    for p1, p2, ac in arrows:
        arr = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                              color=ac, linewidth=1.6)
        axp.add_patch(arr)

    axp.text(50, 23.8, "End-to-End Flow Inside Strata Server (STRATA_VIDEO_PAGE Hook)",
             ha="center", va="center", fontsize=10.2, fontweight="bold", color=TEXT)

    fig.savefig(OUT_DIR / "video_pipeline_demo.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_workload_scaling_1_to_6():
    # Measured 1-6 session aggregate wall-clock decode (tok/s), effort=off, diverse tasks (Py/Rust/C++, 3 Prose, 3 JSON)
    sessions = np.array([1, 2, 3, 4, 5, 6])
    code_off = [220.0, 193.8, 246.2, 295.4, 496.8, 592.0]
    prose_off = [132.0, 148.8, 205.0, 222.9, 177.5, 327.4]
    json_off = [220.1, 307.5, 330.5, 385.4, 495.1, 622.8]

    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    style_ax(ax)

    w = 0.25
    b1 = ax.bar(sessions - w, code_off, width=w, color=BLUE, label="Code (Python / Rust / C++)")
    b2 = ax.bar(sessions, prose_off, width=w, color=ORANGE, label="Prose (3 essays)")
    b3 = ax.bar(sessions + w, json_off, width=w, color=GREEN, label="JSON (3 schemas)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=7.9, color=TEXT, fontweight="bold")

    ax.set_xticks(sessions)
    ax.set_xticklabels([f"{s} session{'s' if s > 1 else ''}" for s in sessions])
    ax.set_ylabel("Aggregate Wall-Clock Decode (tok/s)", fontsize=10.2)
    ax.set_ylim(0, 720)
    ax.set_title("Real-World Workload Scaling: 1 to 6 Sessions (effort=off, temp=0, 2x RX 7900 XT)",
                 fontsize=12.0, fontweight="bold", pad=13)
    ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID, fontsize=9.2)

    fig.text(0.99, 0.015,
             "Wall-clock sum(tokens)/(last_end-first_tok) with variable-length real prompts (6-way high: JSON 570, Code 431, Prose 258 tok/s)",
             ha="right", va="bottom", fontsize=7.6, color=MUTED)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_DIR / "workload_scaling_1_to_6.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_workload_and_reasoning():
    efforts = ["off", "low", "high", "xhigh"]
    x = np.arange(len(efforts))
    w = 0.25

    # Solo 3-task average decode speed (tok/s)
    code_tps = [220.0, 217.8, 210.2, 211.7]
    prose_tps = [132.0, 138.5, 165.5, 175.8]
    json_tps = [220.1, 217.5, 217.3, 212.9]

    # Solo 3-task average thinking duration (seconds)
    code_thk = [0.00, 0.52, 13.69, 17.90]
    prose_thk = [0.00, 1.39, 11.53, 11.19]
    json_thk = [0.00, 2.05, 3.29, 4.07]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.1))

    style_ax(ax1)
    b1 = ax1.bar(x - w, code_tps, width=w, color=BLUE, label="Code (Py / Rust / C++)")
    b2 = ax1.bar(x, prose_tps, width=w, color=ORANGE, label="Prose (3 essays)")
    b3 = ax1.bar(x + w, json_tps, width=w, color=GREEN, label="JSON (3 schemas)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=8.0, color=TEXT, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(efforts, fontsize=9.5)
    ax1.set_xlabel("Qwen4 Native reasoning_effort", fontsize=9.8)
    ax1.set_ylabel("Solo Decode Speed (tok/s, 3-task avg)", fontsize=9.8)
    ax1.set_ylim(0, 285)
    ax1.set_title("Solo Decode Speed by Workload & Effort", fontsize=11.4, fontweight="bold", pad=12)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3,
               facecolor=BG, edgecolor=GRID, fontsize=8.0)

    style_ax(ax2)
    t1 = ax2.bar(x - w, code_thk, width=w, color=BLUE, label="Code (Py / Rust / C++)")
    t2 = ax2.bar(x, prose_thk, width=w, color=ORANGE, label="Prose (3 essays)")
    t3 = ax2.bar(x + w, json_thk, width=w, color=GREEN, label="JSON (3 schemas)")
    for bars in (t1, t2, t3):
        for bar in bars:
            h = bar.get_height()
            lbl = "0s" if h == 0 else f"{h:.1f}s"
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.35, lbl,
                     ha="center", va="bottom", fontsize=7.9, color=TEXT, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(efforts, fontsize=9.5)
    ax2.set_xlabel("Qwen4 Native reasoning_effort", fontsize=9.8)
    ax2.set_ylabel("Avg Thinking Time Before Answer (seconds)", fontsize=9.8)
    ax2.set_ylim(0, 22.0)
    ax2.set_title("Average Thinking Time by Workload & Effort", fontsize=11.4, fontweight="bold", pad=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3,
               facecolor=BG, edgecolor=GRID, fontsize=8.0)

    plt.tight_layout(rect=[0, 0.08, 1, 1], pad=1.8)
    fig.savefig(OUT_DIR / "workload_and_reasoning.png", dpi=180, facecolor=BG)
    plt.close(fig)


def main():
    make_decode_scaling()
    make_dflash2_cliff_and_conf()
    make_q4_kv_and_vram()
    make_concurrent_prefill_decode()
    make_video_pipeline_demo()
    make_workload_scaling_1_to_6()
    make_workload_and_reasoning()
    print(f"Generated 7 charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
