"""Generate publication-grade IEEE/CCC figures from verified metrics and real RoboTwin tri-camera frames.

Outputs both vector PDF (for pdflatex) and 300-DPI PNG (for visual inspection) into:
  ccc2027_robotwin_paper/figures/
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

PAPER_ROOT = Path(__file__).resolve().parents[1]
NYU_JSON = PAPER_ROOT / "data" / "nyu_verified_metrics.json"
NYU_EXPORTS = PAPER_ROOT / "data" / "nyu_exports"
FIG_DIR = PAPER_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

_AUG_IMG_DIR = Path(os.environ.get("ROBOTWIN_AUG_IMG_DIR", str(FIG_DIR / "raw_aug")))
IMG_STAGE1 = _AUG_IMG_DIR / "aug_stage1_whitelist.jpg"
IMG_STAGE2 = _AUG_IMG_DIR / "aug_stage2_strong.jpg"

# Cohesive editorial robotics typography & styling (Nature / IEEE RA-L / RSS inspired)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#334155",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "text.color": "#1E293B",
    "axes.labelcolor": "#1E293B",
})

# Refined high-contrast, colorblind-safe publication palette
INK = "#1E293B"
MUTED = "#64748B"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
SURFACE = "#F8FAFC"
STRIP_BG = "#F1F5F9"

C_BLUE = "#1F64A8"       # C2C / Clean-Only Data
C_ORANGE = "#D9621F"     # C2R / Warm Vermilion
C_TEAL = "#138A72"       # Stage 2 / Final
C_AMBER = "#C67D12"      # Stage 1
C_PURPLE = "#6D4C9E"     # Local Audit / Low-both
C_CRIMSON = "#C0392B"    # Organizer Retest / Large Gap / C2R Drift


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.04, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_path.name} & {png_path.name}")


def crop_tile(im: Image.Image, row: int, col: int, tw: int = 320, th: int = 360) -> np.ndarray:
    box = (col * tw, row * th, (col + 1) * tw, (row + 1) * th)
    return np.asarray(im.crop(box))


# =============================================================================
# Fig. 1: Modern Card-Based Two-Stage Clean-Only Pipeline + Tri-Camera Gallery
# =============================================================================
def make_fig1() -> None:
    if not (IMG_STAGE1.exists() and IMG_STAGE2.exists()):
        print(f"Skipping fig1_pipeline_and_aug (set ROBOTWIN_AUG_IMG_DIR to raw frame folder; missing {IMG_STAGE1})")
        return
    im1 = Image.open(IMG_STAGE1)
    im2 = Image.open(IMG_STAGE2)

    fig = plt.figure(figsize=(7.16, 3.92), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.34, 1.0], hspace=0.36)

    # --- Top panel: Card-style pipeline diagram ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 50.6)
    ax.axis("off")

    # Section title (a) cleanly aligned to x=0
    ax.text(
        0.0, 50.1,
        "(a) Clean-only two-stage post-training and evaluation pipeline  (6B policy; zero randomized training demos)",
        fontsize=7.6, fontweight="bold", color=INK, va="top", ha="left",
    )

    # Subtle enclosing container for the Training Curriculum (Stages 1 & 2 + Teachers)
    train_container = FancyBboxPatch(
        (22.9, 0.4), 49.0, 44.8,
        boxstyle="round,pad=0.25,rounding_size=1.4",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8, linestyle="--", zorder=0,
    )
    ax.add_patch(train_container)
    ax.text(
        71.0, 44.5, "TRAINING ONLY  (NO RANDOMIZED DEMOS)",
        ha="right", va="top", fontsize=5.1, fontweight="bold", color="#64748B", zorder=1,
    )

    def draw_card(
        x: float, y: float, w: float, h: float,
        step: str, title: str, lines: list[str],
        accent: str, body_fc: str = "#FFFFFF", lw: float = 0.95,
        header_h: float = 4.6, body_fs: float = 5.45, title_fs: float = 6.15,
    ) -> None:
        # Soft drop shadow
        shadow = FancyBboxPatch(
            (x + 0.35, y - 0.45), w, h,
            boxstyle="round,pad=0.15,rounding_size=1.1",
            facecolor="#DCE3EC", edgecolor="none", alpha=0.65, zorder=1,
        )
        ax.add_patch(shadow)
        # Main card body
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.15,rounding_size=1.1",
            facecolor=body_fc, edgecolor=accent, linewidth=lw, zorder=2,
        )
        ax.add_patch(card)
        # Colored header strip
        hdr = FancyBboxPatch(
            (x + 0.05, y + h - header_h), w - 0.10, header_h,
            boxstyle="round,pad=0.10,rounding_size=0.95",
            facecolor=accent, edgecolor="none", zorder=3,
        )
        ax.add_patch(hdr)
        # Flatten bottom corners of header strip for crisp card look
        ax.add_patch(Rectangle((x - 0.05, y + h - header_h - 0.12), w + 0.10, 1.3,
                               facecolor=accent, edgecolor="none", zorder=3))
        # White step badge + title
        badge_w = 2.6 if len(step) == 1 else 3.4
        badge = FancyBboxPatch(
            (x + 0.85, y + h - header_h + 0.72), badge_w, header_h - 1.45,
            boxstyle="round,pad=0.12,rounding_size=0.6",
            facecolor="white", edgecolor="none", zorder=4,
        )
        ax.add_patch(badge)
        ax.text(
            x + 0.85 + badge_w / 2, y + h - header_h / 2 - 0.05, step,
            ha="center", va="center", fontsize=5.3, fontweight="bold", color=accent, zorder=5,
        )
        ax.text(
            x + 1.55 + badge_w, y + h - header_h / 2 - 0.05, title,
            ha="left", va="center", fontsize=title_fs, fontweight="bold", color="white", zorder=5,
        )
        # Body bullet lines (left-aligned for clean editorial hierarchy)
        n_lines = len(lines)
        avail_h = h - header_h - 1.3
        step_y = avail_h / max(n_lines, 1)
        start_y = y + h - header_h - 0.85 - step_y / 2
        for i, line in enumerate(lines):
            ly = start_y - i * step_y
            ax.text(
                x + 1.05, ly, "•",
                ha="left", va="center", fontsize=body_fs, fontweight="bold", color=accent, zorder=4,
            )
            ax.text(
                x + 2.15, ly, line,
                ha="left", va="center", fontsize=body_fs, color=INK, zorder=4,
            )

    def draw_arrow(x1, y1, x2, y2, color="#475569", ls="-", lw=1.1, rad=0.0, hl=3.6, hw=2.1):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=f"-|>,head_length={hl},head_width={hw}",
            color=color, linewidth=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}", zorder=6,
        )
        ax.add_patch(arr)

    # Frozen Auxiliary Teachers banner inside the training container
    t_box = FancyBboxPatch(
        (24.0, 30.2), 46.8, 10.0,
        boxstyle="round,pad=0.18,rounding_size=1.0",
        facecolor="#FFFFFF", edgecolor="#64748B", linewidth=0.85, linestyle="--", zorder=2,
    )
    ax.add_patch(t_box)
    ax.text(
        47.4, 38.9,
        "Frozen Auxiliary Teachers  (Pre-Fourier Input · Omitted at Inference)",
        ha="center", va="top", fontsize=5.45, fontweight="bold", color="#334155", zorder=3,
    )
    ax.text(
        47.4, 35.3,
        "Official LingBot-Depth and DINO-Video teachers\nTop view after pixel augmentation, before Fourier modulation",
        ha="center", va="top", fontsize=4.95, color="#475569", linespacing=1.32, zorder=3,
    )

    # 1. Clean-Only Data
    draw_card(
        0.3, 1.5, 20.5, 24.4,
        "1", "Clean-Only Data",
        [
            "RoboTwin 2.0 (Aloha-AgileX)",
            "50 tasks × 50 clean demos",
            "2,500 traj. · LeRobot v3",
            "3× RGB (320×240) + 14-DoF",
            "Clean norm + SHA-256 lock",
        ],
        accent=C_BLUE, body_fc="#F4F8FD",
    )

    # 2. Stage 1
    draw_card(
        24.6, 1.5, 21.4, 24.4,
        "2", "Stage 1 (22k steps)",
        [
            "Init: 6B LingBot-VLA 2.0",
            "Muon 1e-4→5e-5, batch 128",
            "Whitelist aug (p_id = 0.30)",
            "Seen-pool prompt swap",
            "State σ=0.01 · ViT lr×0.1",
        ],
        accent=C_AMBER, body_fc="#FFFBF2",
    )

    # 3. Stage 2
    draw_card(
        48.8, 1.5, 21.4, 24.4,
        "3", "Stage 2 (+8k Final)",
        [
            "Init: Stage-1 step 22,000",
            "Muon 2e-5→5e-6, 3% warm",
            "Strong aug + Fourier mod.",
            "Wrist dropout (p = 0.40)",
            "Static sampling wt. 0.3",
        ],
        accent=C_TEAL, body_fc="#F1FAF7", lw=1.35,
    )

    # 4a. Local Self-Eval & Audit
    draw_card(
        74.6, 14.5, 25.0, 11.4,
        "4a", "Local Audit (8,000 ep)",
        [
            "FP32 single ckpt · chunk=50 · cap-5",
            "N=10: 84.2/65.4  |  N=80: 83.0/58.7",
        ],
        accent=C_PURPLE, body_fc="#F7F5FC", header_h=4.2, body_fs=5.25, title_fs=5.95,
    )

    # 4b. Organizer Retest
    draw_card(
        74.6, 1.5, 25.0, 11.4,
        "4b", "Organizer Retest",
        [
            "C2C 82.22%  ·  C2R 57.26%",
            "Mean 69.74%  (Rank 6 / 15)",
        ],
        accent=C_CRIMSON, body_fc="#FDF4F3", lw=1.25, header_h=4.2, body_fs=5.35, title_fs=5.95,
    )

    # Main flow arrows (generous spacing)
    draw_arrow(21.1, 13.7, 24.3, 13.7, color=INK, lw=1.25)
    draw_arrow(46.3, 13.7, 48.5, 13.7, color=INK, lw=1.25)
    draw_arrow(70.5, 17.8, 74.3, 20.0, color=C_PURPLE, lw=1.15, rad=-0.08)
    draw_arrow(70.5, 9.6, 74.3, 7.2, color=C_CRIMSON, lw=1.15, rad=0.08)

    # Dashed teacher links with micro-labels
    draw_arrow(35.3, 26.2, 35.3, 29.8, color="#64748B", ls="--", lw=0.95, hl=2.6, hw=1.6)
    draw_arrow(59.5, 26.2, 59.5, 29.8, color="#64748B", ls="--", lw=0.95, hl=2.6, hw=1.6)
    ax.text(
        36.2, 28.0, "pre-Fourier", fontsize=4.8, color="#475569", va="center", ha="left", style="italic",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="none", alpha=0.9), zorder=7,
    )
    ax.text(
        60.4, 28.0, "pre-Fourier", fontsize=4.8, color="#475569", va="center", ha="left", style="italic",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F8FAFC", ec="none", alpha=0.9), zorder=7,
    )

    # --- Bottom panel: Stage-color-coded simulated Aloha-AgileX tri-camera frames ---
    # Align (b) title cleanly at same left margin as (a)
    ax_b_hdr = fig.add_subplot(gs[1])
    ax_b_hdr.axis("off")

    gs_bot = gs[1].subgridspec(1, 5, wspace=0.11)
    tiles = [
        (crop_tile(im1, 1, 0), "Clean Original", "click_bell", C_BLUE),
        (crop_tile(im1, 1, 4), "Stage 1", "Whitelist pixel aug.", C_AMBER),
        (crop_tile(im2, 1, 1), "Stage 2", "Strong + Fourier", C_TEAL),
        (crop_tile(im2, 1, 5), "Stage 2", "1-Wrist dropout", C_TEAL),
        (crop_tile(im2, 3, 2), "Stage 2", "2-Wrist drop (blocks)", C_TEAL),
    ]
    for idx, (arr, tag, subcap, col) in enumerate(tiles):
        ax_i = fig.add_subplot(gs_bot[0, idx])
        ax_i.imshow(arr)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        # Subtle hairline separator between Head (top 240px) and Left/Right Wrist (bottom 120px)
        ax_i.axhline(240, color="white", linewidth=0.65, alpha=0.75)
        ax_i.plot([160, 160], [240, 360], color="white", linewidth=0.65, alpha=0.75)
        for sp_name, sp in ax_i.spines.items():
            sp.set_edgecolor(col if sp_name == "top" else BORDER)
            sp.set_linewidth(2.2 if sp_name == "top" else 0.75)
        ax_i.set_title(
            f"{tag}\n{subcap}",
            fontsize=6.1, pad=3.5, linespacing=1.18,
            fontweight="bold" if idx == 0 else "normal",
            color=col if idx > 0 else INK,
        )
        if idx == 0:
            pill = dict(boxstyle="round,pad=0.18", fc="#0F172A", alpha=0.72, lw=0)
            ax_i.text(8, 26, "Head", fontsize=5.3, fontweight="bold", color="white", bbox=pill)
            ax_i.text(8, 266, "L-Wrist", fontsize=5.0, fontweight="bold", color="white", bbox=pill)
            ax_i.text(168, 266, "R-Wrist", fontsize=5.0, fontweight="bold", color="white", bbox=pill)

    # Exact left-alignment with top panel axis
    pos_top = ax.get_position()
    pos_bot = gs_bot[0, 0].get_position(fig)
    fig.text(
        pos_top.x0, pos_bot.y1 + 0.072,
        "(b) Simulated Aloha-AgileX tri-camera inputs (head + left/right wrist, 320×240): clean vs. training-time augmentations",
        fontsize=7.4, fontweight="bold", color=INK, ha="left", va="bottom",
    )

    save_fig(fig, "fig1_pipeline_and_aug")


# =============================================================================
# Fig. 2: 80-Episode Budget Sensitivity (with Recurring N=10 Lineage Markers)
# =============================================================================
def make_fig2(nyu: dict) -> None:
    sub = nyu["s22k8k_80ep"]["finite_pool_80ep"]
    c2c_rows = sub["demo_clean"]["by_N"]
    c2r_rows = sub["demo_randomized"]["by_N"]
    ns = np.array([row["N"] for row in c2c_rows])

    c2c_obs = np.array([row["obs_pct"] for row in c2c_rows])
    c2c_q025 = np.array([row["p2_5_pct"] for row in c2c_rows])
    c2c_q975 = np.array([row["p97_5_pct"] for row in c2c_rows])
    c2c_q25 = np.array([row["p25_pct"] for row in c2c_rows])
    c2c_q75 = np.array([row["p75_pct"] for row in c2c_rows])

    c2r_obs = np.array([row["obs_pct"] for row in c2r_rows])
    c2r_q025 = np.array([row["p2_5_pct"] for row in c2r_rows])
    c2r_q975 = np.array([row["p97_5_pct"] for row in c2r_rows])
    c2r_q25 = np.array([row["p25_pct"] for row in c2r_rows])
    c2r_q75 = np.array([row["p75_pct"] for row in c2r_rows])

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.48), sharey=False, facecolor="white")
    plt.subplots_adjust(wspace=0.20, bottom=0.28, top=0.88)

    specs = [
        (
            axes[0], "(a) Clean-to-Clean (C2C, 50 tasks × 80 ep)", C_BLUE,
            c2c_obs, c2c_q025, c2c_q975, c2c_q25, c2c_q75,
            83.00, 82.22, (73.0, 92.8), False,
        ),
        (
            axes[1], "(b) Clean-to-Randomized (C2R, 50 tasks × 80 ep)", C_ORANGE,
            c2r_obs, c2r_q025, c2r_q975, c2r_q25, c2r_q75,
            58.675, 57.26, (45.0, 74.8), True,
        ),
    ]

    for ax, title, col, obs, q025, q975, q25, q75, full80, org_val, ylim, is_c2r in specs:
        ax.set_facecolor("white")
        # Crisp finite-pool bands with hairline outer envelope
        ax.fill_between(ns, q025, q975, color=col, alpha=0.13, linewidth=0, zorder=1)
        ax.plot(ns, q025, color=col, linewidth=0.45, alpha=0.35, zorder=2)
        ax.plot(ns, q975, color=col, linewidth=0.45, alpha=0.35, zorder=2)
        ax.fill_between(ns, q25, q75, color=col, alpha=0.25, linewidth=0, zorder=2)

        # 80-ep pool mean reference line
        ax.axhline(full80, xmin=0.0, xmax=0.875, color=MUTED, linestyle="--", linewidth=0.85, zorder=3)

        # Observed fixed-prefix curve
        ax.plot(ns, obs, color=col, linewidth=1.65, solid_capstyle="round", zorder=4)

        # Milestone dots with crisp white halos
        for mk_n, mk_size in [(10, 38), (20, 24), (50, 24)]:
            ax.scatter([mk_n], [obs[mk_n - 1]], color=col, edgecolor="white", s=mk_size, zorder=5, linewidth=0.95)
        ax.scatter([80], [full80], color="white", edgecolor=col, s=38, zorder=5, linewidth=1.4)

        # Dedicated right-hand Independent Retest strip
        ax.axvspan(83.8, 93.0, color=STRIP_BG, zorder=0)
        ax.axvline(83.8, color=BORDER, linestyle=":", linewidth=1.0, zorder=2)
        ax.text(88.4, ylim[1] - (ylim[1] - ylim[0]) * 0.03, "Independent\nRetest",
                ha="center", va="top", fontsize=5.3, fontweight="bold", color=MUTED, linespacing=1.1)
        ax.scatter([88.4], [org_val], marker="D", s=42, facecolor=C_CRIMSON, edgecolor="white", linewidth=0.95, zorder=6)

        # Direct crisp value tags for N=80 vs Organizer
        y_span = ylim[1] - ylim[0]
        ax.text(78.2, full80 - y_span * 0.105, f"{full80:.3f}%" if full80 < 60 else f"{full80:.2f}%", fontsize=6.0, ha="center",
                color=col, fontweight="bold")
        ax.text(88.4, org_val - y_span * 0.115, f"{org_val:.2f}%", fontsize=6.0, ha="center",
                color=C_CRIMSON, fontweight="bold")

        if not is_c2r:
            ax.annotate(
                "N=10: 84.2%\n(inside 95% band)",
                xy=(10.6, 84.45), xytext=(36.5, 89.0),
                fontsize=6.2, fontweight="bold", color=INK, ha="center",
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22",
                                color=col, lw=0.95, connectionstyle="arc3,rad=0.14", shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col, lw=0.8, alpha=0.98),
                zorder=7,
            )
        else:
            # Plot recurring N=10 C2R elevation on +5k (67.0%) and +6k (63.4%)
            ax.scatter([10.0], [67.00], marker="^", s=30, facecolor="white", edgecolor=C_PURPLE, linewidth=1.15, zorder=6)
            ax.scatter([10.0], [63.40], marker="s", s=24, facecolor="white", edgecolor=C_TEAL, linewidth=1.15, zorder=6)
            ax.annotate(
                "N=10: 65.4% (+6.73 pp vs. 80-ep)\n0/5,000 draws ≥ · +5k: 67.0%, +6k: 63.4%",
                xy=(11.2, 65.8), xytext=(45.5, 70.0),
                fontsize=5.95, fontweight="bold", color=INK, ha="center", linespacing=1.22,
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22",
                                color=col, lw=0.95, connectionstyle="arc3,rad=0.12", shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col, lw=0.8, alpha=0.98),
                zorder=7,
            )

        ax.set_title(title, fontweight="bold", pad=5.5, fontsize=8.1, color=INK)
        ax.set_xlabel("Evaluation Budget N (episodes / task)  |  Retest", labelpad=3.5)
        ax.set_xlim(0.5, 93.0)
        ax.set_ylim(*ylim)
        ax.set_xticks([1, 10, 20, 40, 60, 80, 88.4])
        ax.set_xticklabels(["1", "10", "20", "40", "60", "80", "Org."])
        ax.grid(axis="y", linestyle="-", linewidth=0.45, color=GRID, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Task-Equal Success Rate (%)", labelpad=4)

    leg_handles = [
        mpatches.Patch(facecolor=MUTED, alpha=0.16, edgecolor=MUTED, linewidth=0.45, label="80-ep finite-pool 95% band (5k draws)"),
        mpatches.Patch(facecolor=MUTED, alpha=0.32, label="80-ep finite-pool IQR (25%–75%)"),
        mpl.lines.Line2D([], [], color=MUTED, linestyle="--", linewidth=0.95, label="80-ep pool mean"),
        mpl.lines.Line2D([], [], color=INK, marker="o", markersize=4.2, markeredgecolor="white", markeredgewidth=0.7, linewidth=1.6, label="22k+8k fixed prefix (N=1..80)"),
        mpl.lines.Line2D([], [], color="none", marker="^", markersize=4.6, markerfacecolor="white", markeredgecolor=C_PURPLE, markeredgewidth=1.1, label="Stage-3 +5k (67.0%) / +6k (63.4%) at N=10"),
        mpl.lines.Line2D([], [], color="none", marker="D", markersize=5.0, markerfacecolor=C_CRIMSON, markeredgecolor="white", markeredgewidth=0.7, label="Organizer independent retest"),
    ]
    fig.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
        ncol=3, frameon=True, facecolor=SURFACE, edgecolor=GRID,
        fontsize=6.1, columnspacing=1.1, handletextpad=0.5, borderpad=0.45,
    )

    save_fig(fig, "fig2_budget_sensitivity")


# =============================================================================
# Fig. 3: All 50 RoboTwin Tasks — Editorial Dumbbell Profile (80 ep/task)
# =============================================================================
def make_fig3(nyu: dict) -> None:
    tasks = nyu["s22k8k_80ep"]["all_50_tasks_sorted_by_c2r_80ep"]
    assert len(tasks) == 50

    bottom25 = tasks[:25]
    top25 = tasks[25:]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.18), facecolor="white")
    plt.subplots_adjust(wspace=0.52, bottom=0.195, top=0.915)

    gap_highlight = {x["task"] for x in nyu["s22k8k_80ep"]["tasks_domain_gap_80ep"]}
    low_both = {"move_stapler_pad", "put_object_cabinet", "stamp_seal", "place_mouse_pad"}

    for panel_idx, (ax, subset, subtitle) in enumerate([
        (axes[0], bottom25, "(a) Lower-C2R Half (Ranks 1–25, 80 ep/task)"),
        (axes[1], top25, "(b) Higher-C2R Half (Ranks 26–50, 80 ep/task)"),
    ]):
        ax.set_facecolor("white")
        y = np.arange(len(subset))
        c2c = np.array([t["clean_pct_80"] for t in subset])
        c2r = np.array([t["rand_pct_80"] for t in subset])
        names = [t["task"] for t in subset]

        # Subtle alternating zebra bands + regime highlight bands
        for i, name in enumerate(names):
            if name in gap_highlight:
                ax.axhspan(i - 0.44, i + 0.44, color="#FDECEC", zorder=0)
            elif name in low_both:
                ax.axhspan(i - 0.44, i + 0.44, color="#F3EFFA", zorder=0)
            elif i % 2 == 1:
                ax.axhspan(i - 0.44, i + 0.44, color="#F8FAFC", zorder=0)

        # Dumbbell connecting bars
        for i in range(len(subset)):
            is_gap = names[i] in gap_highlight
            seg_col = C_CRIMSON if is_gap else "#94A3B8"
            seg_lw = 1.85 if is_gap else 1.1
            ax.plot([c2r[i], c2c[i]], [i, i], color=seg_col, linewidth=seg_lw,
                    solid_capstyle="round", zorder=2)
            # Inline gap badge for the 4 large-drop tasks
            if is_gap:
                gap_val = c2r[i] - c2c[i]
                gap_str = (
                    f"−{abs(gap_val):.2f}"
                    if abs(abs(gap_val) * 10 - round(abs(gap_val) * 10)) > 1e-6
                    else f"−{abs(gap_val):.1f}"
                )
                ax.text(
                    c2c[i] + 3.2, i, gap_str,
                    va="center", ha="left", fontsize=5.35, fontweight="bold", color=C_CRIMSON, zorder=5,
                )

        # Markers with crisp white halo so overlapping near-100% points remain distinct
        ax.scatter(c2c, y, color=C_BLUE, edgecolor="white", linewidth=0.65, s=30, zorder=4,
                   label="C2C (clean scene + seen prompt, 80 ep)")
        ax.scatter(c2r, y, color=C_ORANGE, edgecolor="white", linewidth=0.65, marker="D", s=25, zorder=5,
                   label="C2R (rand. scene + unseen prompt, 80 ep)")

        # 50-task mean reference lines + inline top tags
        ax.axvline(83.00, color=C_BLUE, linestyle="--", linewidth=0.85, alpha=0.75, zorder=1)
        ax.axvline(58.675, color=C_ORANGE, linestyle="--", linewidth=0.85, alpha=0.75, zorder=1)
        ax.text(83.00, 24.85, "C2C 83.0%", ha="center", va="bottom", fontsize=5.3,
                fontweight="bold", color=C_BLUE)
        ax.text(58.675, 24.85, "C2R 58.7%", ha="center", va="bottom", fontsize=5.3,
                fontweight="bold", color=C_ORANGE)

        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6.35)
        for tick, name in zip(ax.get_yticklabels(), names):
            if name in gap_highlight:
                tick.set_color(C_CRIMSON)
                tick.set_fontweight("bold")
            elif name in low_both:
                tick.set_color(C_PURPLE)
                tick.set_fontweight("bold")

        ax.set_xlim(-2, 111 if panel_idx == 0 else 106)
        ax.set_ylim(-0.7, len(subset) - 0.25)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("80-Episode Success Rate (%)", labelpad=3.5)
        ax.set_title(subtitle, fontweight="bold", fontsize=8.0, pad=13.5, color=INK)
        ax.grid(axis="x", linestyle="-", linewidth=0.45, color=GRID, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    p_gap = mpatches.Patch(facecolor="#FDECEC", edgecolor=C_CRIMSON, linewidth=0.65)
    p_low = mpatches.Patch(facecolor="#F3EFFA", edgecolor=C_PURPLE, linewidth=0.65)
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(
        h0 + [p_gap, p_low],
        l0 + ["Large C2C–C2R drop (C2C ≥ 70%, C2R ≤ 30%; Δ pp shown)", "Low in both settings (C2C ≤ 50%, C2R ≤ 25%)"],
        loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=2, frameon=True,
        facecolor=SURFACE, edgecolor=GRID, fontsize=6.25, columnspacing=1.2, borderpad=0.45,
    )

    save_fig(fig, "fig3_per_task_50")


def _compute_same_protocol_mismatch_curve() -> tuple[list[int], list[float], list[float]]:
    """Compute episode-index seed mismatch vs depth N for same-protocol 22k+8k vs +5k directly from NYU CSVs."""
    def load_seed_map(path: Path) -> dict[tuple[str, str, int], str]:
        out: dict[tuple[str, str, int], str] = {}
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                ep = int(row["episode"])
                out[(row["setting"], row["task"], ep)] = row["seed"]
        return out

    m_a = load_seed_map(NYU_EXPORTS / "s22k8k_8k_long_episodes.csv")
    m_b = load_seed_map(NYU_EXPORTS / "s22k8k_v3uni5k_long_episodes.csv")
    depths = [10, 20, 30, 40, 50]
    c2c_pcts, c2r_pcts = [], []
    for n in depths:
        for setting, acc in [("demo_clean", c2c_pcts), ("demo_randomized", c2r_pcts)]:
            keys = [k for k in m_b if k[0] == setting and k[2] <= n and k in m_a]
            mis = sum(1 for k in keys if m_a[k] != m_b[k])
            acc.append(100.0 * mis / len(keys))
    return depths, c2c_pcts, c2r_pcts


# =============================================================================
# Fig. 4: Two-Panel Selection Audit (Matching Fig. 2's Dedicated Summary Strip)
# =============================================================================
def make_fig4(nyu: dict) -> None:
    p5k = nyu["vs_plus5k_50ep"]
    depths, c2c_mis, c2r_mis = _compute_same_protocol_mismatch_curve()

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.46), facecolor="white")
    plt.subplots_adjust(wspace=0.23, bottom=0.19, top=0.88)

    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    # --- Panel (a): Same-protocol (cap-5) episode-index seed mismatch vs depth N ---
    ax = axes[0]
    ax.set_facecolor("white")
    ax.axhline(50.0, color="#94A3B8", linestyle="--", linewidth=0.8, zorder=1)
    ax.text(7.2, 50.8, "50% (half of episodes mismatched)", fontsize=5.5, color=MUTED, va="bottom", ha="left")

    # Subtle layered fills emphasizing rising drift
    ax.fill_between(depths, 8.0, c2c_mis, color=C_BLUE, alpha=0.06, zorder=1)
    ax.fill_between(depths, c2c_mis, c2r_mis, color=C_CRIMSON, alpha=0.09, zorder=1)

    ax.plot(depths, c2r_mis, color=C_CRIMSON, marker="s", markersize=5.2,
            markeredgecolor="white", markeredgewidth=0.85, linewidth=1.75, label="C2R index mismatch (cap-5)", zorder=4)
    ax.plot(depths, c2c_mis, color=C_BLUE, marker="o", markersize=5.5,
            markeredgecolor="white", markeredgewidth=0.85, linewidth=1.75, label="C2C index mismatch (cap-5)", zorder=4)

    for idx, (d, vc, vr) in enumerate(zip(depths, c2c_mis, c2r_mis)):
        if idx < len(depths) - 1:
            ax.text(d, vc - 2.6, f"{vc:.1f}%", ha="center", va="top", fontsize=6.0,
                    fontweight="bold", color=C_BLUE, path_effects=halo, zorder=5)
            ax.text(d, vr + 2.0, f"{vr:.1f}%", ha="center", va="bottom", fontsize=6.0,
                    fontweight="bold", color=C_CRIMSON, path_effects=halo, zorder=5)
        else:
            # Headline N=50 pill badges
            ax.text(d, vr + 2.2, f"{vr:.1f}%", ha="center", va="bottom", fontsize=6.2,
                    fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc=C_CRIMSON, ec="none"), zorder=6)
            ax.text(d, vc - 3.0, f"{vc:.1f}%", ha="center", va="top", fontsize=6.2,
                    fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc=C_BLUE, ec="none"), zorder=6)

    ax.set_xlim(6, 54.5)
    ax.set_xticks(depths)
    ax.set_ylim(8, 57.5)
    ax.set_xlabel("Evaluation Depth N (episodes / task)", labelpad=3.5)
    ax.set_ylabel("Episode-Index Seed Mismatch (%)", labelpad=4)
    ax.set_title("(a) Same-Protocol Index Drift (22k+8k vs. +5k)", fontweight="bold", fontsize=8.0, pad=5.5, color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), frameon=True,
              facecolor="white", edgecolor=GRID, fontsize=5.9, handlelength=1.9, borderpad=0.35)
    ax.grid(axis="y", linestyle="-", linewidth=0.45, color=GRID, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel (b): Seed-matched trajectory (N=5..50) | Table 3 Full-Pool 95% CIs ---
    ax = axes[1]
    ax.set_facecolor("white")
    tc = p5k["demo_clean"]["prefix_convergence"]
    tr = p5k["demo_randomized"]["prefix_convergence"]
    ns50 = np.array([t["N"] for t in tc])
    dc = np.array([t["seed_matched_delta_pp"] for t in tc])
    dr = np.array([t["seed_matched_delta_pp"] for t in tr])

    # Dedicated right-hand Table 3 Full-Pool summary strip (matching Fig. 2)
    ax.axvspan(52.8, 62.5, color=STRIP_BG, zorder=0)
    ax.axvline(52.8, color=BORDER, linestyle=":", linewidth=1.0, zorder=2)
    ax.text(57.65, 5.15, "Table 3 Pool\n50t 95% CI", ha="center", va="top",
            fontsize=5.35, fontweight="bold", color=MUTED, linespacing=1.15)

    # Zero parity line
    ax.axhline(0.0, color=MUTED, linestyle="--", linewidth=0.9, zorder=2)

    # Prefix trajectories (ep <= N pooled delta)
    ax.plot(ns50[4:], dc[4:], color=C_BLUE, linewidth=1.65, solid_capstyle="round", label="C2C Δ (ep≤N pooled)", zorder=4)
    ax.plot(ns50[4:], dr[4:], color=C_ORANGE, linewidth=1.65, solid_capstyle="round", label="C2R Δ (ep≤N pooled)", zorder=4)

    # Highlight early prefix peek points
    ax.scatter([10, 20], [dc[9], dc[19]], color=C_BLUE, edgecolor="white", s=30, zorder=5, linewidth=0.85)
    ax.scatter([10], [dr[9]], color=C_ORANGE, edgecolor="white", s=30, zorder=5, linewidth=0.85)
    ax.scatter([50], [dc[49]], color=C_BLUE, edgecolor="white", s=24, zorder=5, linewidth=0.8)
    ax.scatter([50], [dr[49]], color=C_ORANGE, edgecolor="white", s=24, zorder=5, linewidth=0.8)

    # Full-pool Table 3 task-equal deltas + 50-task cluster 95% CIs cleanly separated in right strip
    ci_c = p5k["demo_clean"]["exact_seed_matching"]["task_cluster_bootstrap"]
    ci_r = p5k["demo_randomized"]["exact_seed_matching"]["task_cluster_bootstrap"]
    pt_c = ci_c["task_eq_delta_pp"]
    pt_r = ci_r["task_eq_delta_pp"]

    ax.errorbar(
        [55.7], [pt_c],
        yerr=[[pt_c - ci_c["ci_low_pp"]], [ci_c["ci_high_pp"] - pt_c]],
        fmt="o", color=C_BLUE, markerfacecolor="white", markeredgewidth=1.35, markersize=4.8,
        ecolor=C_BLUE, elinewidth=1.45, capsize=3.2, capthick=1.1, zorder=6,
    )
    ax.errorbar(
        [59.5], [pt_r],
        yerr=[[pt_r - ci_r["ci_low_pp"]], [ci_r["ci_high_pp"] - pt_r]],
        fmt="D", color=C_ORANGE, markerfacecolor="white", markeredgewidth=1.35, markersize=4.4,
        ecolor=C_ORANGE, elinewidth=1.45, capsize=3.2, capthick=1.1, zorder=6,
    )
    ax.text(55.7, ci_c["ci_low_pp"] - 0.30, f"{pt_c:+.2f}", ha="center", va="top",
            fontsize=5.7, fontweight="bold", color=C_BLUE)
    ax.text(59.5, ci_r["ci_high_pp"] + 0.28, f"{pt_r:+.2f}", ha="center", va="bottom",
            fontsize=5.7, fontweight="bold", color=C_ORANGE)
    ax.text(57.65, -3.55, "Both 95% CIs\nspan 0\n(2,355 / 2,354)", ha="center", va="center",
            fontsize=5.0, color="#475569", linespacing=1.15)

    # Clean non-colliding callout for early C2C dip
    ax.annotate(
        "Early C2C dip: −2.7 pp (N=7–10),\n−2.3 pp (N=20) → −0.47 pp (N=50)",
        xy=(10.5, dc[9] - 0.15), xytext=(31.2, -3.55),
        fontsize=5.7, fontweight="bold", color=C_BLUE, ha="center", linespacing=1.2,
        arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.22",
                        color=C_BLUE, lw=0.9, connectionstyle="arc3,rad=-0.16", shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_BLUE, lw=0.75, alpha=0.98),
        zorder=7,
    )

    ax.set_xlim(3.8, 62.5)
    ax.set_ylim(-4.65, 5.45)
    ax.set_xticks([5, 10, 20, 30, 40, 50, 57.6])
    ax.set_xticklabels(["5", "10", "20", "30", "40", "50", "Pool"])
    ax.set_xlabel("Evaluation Depth N (ep / task)  |  Table 3", labelpad=3.5)
    ax.set_ylabel("Seed-Matched Δ (pp)", labelpad=3.5)
    ax.set_title("(b) Seed-Matched Convergence (+5k − 22k+8k)", fontweight="bold", fontsize=8.0, pad=5.5, color=INK)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID,
              fontsize=5.75, handlelength=1.3, borderpad=0.35)
    ax.grid(axis="y", linestyle="-", linewidth=0.45, color=GRID, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "fig4_selection_pitfalls")


def main() -> None:
    nyu = json.loads(NYU_JSON.read_text(encoding="utf-8"))
    make_fig1()
    make_fig2(nyu)
    make_fig3(nyu)
    make_fig4(nyu)
    print("All 4 redesigned publication-grade figures generated successfully.")


if __name__ == "__main__":
    main()
