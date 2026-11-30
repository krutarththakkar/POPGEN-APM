"""Generate poster-friendly storytelling visuals alongside sim.py / plot.py.

Usage:
    python story_visuals.py --out results
"""

import argparse
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

from sim import exact_fixation, run_cycle

matplotlib.use("Agg")

# Clean, high-contrast palette matching plot.py
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE_COL = "#2a78d6"
WHITE_FILL = "#f4f2ec"
GOLD_COL = "#eda100"
CORAL_COL = "#eb6834"
TEAL_COL = "#1baf7a"


def make_cycle_diagram(out_dir: Path) -> Path:
    """Poster-ready diagram of one cycle: Sexual (Spring) -> Cloning/Handsome (Fall)."""
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(10.5, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    ax.text(
        0.25, 4.05,
        "One Cycle = Sexual (Spring) + Cloning / 'Handsome Guy' (Fall)",
        fontsize=13, fontweight="bold", color=INK, va="center",
    )
    ax.text(
        0.25, 3.72,
        "Fixed population N; Blue is dominant in sexual step (White needs 2 White parents); "
        "Fall clones 1 parent (with prob q, 1 White gets weight N·h).",
        fontsize=9.2, color=INK_2, va="center",
    )

    stages = [
        (0.35, "Start (Gen t)", "Mix of White & Blue\nFraction x_t"),
        (3.75, "Sexual (Spring)", "2 parents per child\nWhite only if both White"),
        (7.15, "Cloning (Fall)", "1 parent per child\nHandsome h boosts 1 White"),
    ]

    for x0, title, desc in stages:
        box = FancyBboxPatch(
            (x0, 0.75), 2.95, 2.55,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor="#f7f6f2", edgecolor="#d5d3c8", linewidth=1.2,
        )
        ax.add_patch(box)
        ax.text(x0 + 1.475, 3.02, title, fontsize=10.5, fontweight="bold", color=INK, ha="center")
        ax.text(x0 + 1.475, 1.02, desc, fontsize=8.8, color=INK_2, ha="center", va="bottom")

    # Draw stylized individuals inside each stage box
    # Stage 1: mix of white and blue circles
    s1_types = ["W", "B", "W", "B", "W", "B"]
    for idx, tp in enumerate(s1_types):
        row, col = divmod(idx, 3)
        cx = 0.95 + col * 0.85
        cy = 2.35 - row * 0.62
        fc = WHITE_FILL if tp == "W" else BLUE_COL
        ec = INK if tp == "W" else BLUE_COL
        ax.add_patch(Circle((cx, cy), 0.21, facecolor=fc, edgecolor=ec, lw=1.6))

    # Stage 2: two parents -> child (show white+white -> white, white+blue -> blue)
    ax.add_patch(Circle((4.35, 2.35), 0.19, facecolor=WHITE_FILL, edgecolor=INK, lw=1.5))
    ax.add_patch(Circle((4.95, 2.35), 0.19, facecolor=WHITE_FILL, edgecolor=INK, lw=1.5))
    ax.annotate("", xy=(5.65, 2.35), xytext=(5.18, 2.35),
                arrowprops=dict(arrowstyle="->", color=INK_2, lw=1.3))
    ax.add_patch(Circle((5.92, 2.35), 0.19, facecolor=WHITE_FILL, edgecolor=INK, lw=1.5))

    ax.add_patch(Circle((4.35, 1.68), 0.19, facecolor=WHITE_FILL, edgecolor=INK, lw=1.5))
    ax.add_patch(Circle((4.95, 1.68), 0.19, facecolor=BLUE_COL, edgecolor=BLUE_COL, lw=1.5))
    ax.annotate("", xy=(5.65, 1.68), xytext=(5.18, 1.68),
                arrowprops=dict(arrowstyle="->", color=INK_2, lw=1.3))
    ax.add_patch(Circle((5.92, 1.68), 0.19, facecolor=BLUE_COL, edgecolor=BLUE_COL, lw=1.5))

    # Stage 3: "handsome guy" with gold halo sending clones
    handsome_pos = (7.85, 2.15)
    ax.add_patch(Circle(handsome_pos, 0.28, facecolor="none", edgecolor=GOLD_COL, lw=2.2, ls="--"))
    ax.add_patch(Circle(handsome_pos, 0.20, facecolor=WHITE_FILL, edgecolor=INK, lw=1.6))
    ax.text(7.85, 2.55, "h", fontsize=9.5, fontweight="bold", color=GOLD_COL, ha="center")

    for target_y in (2.52, 2.15, 1.78):
        ax.annotate(
            "", xy=(8.92, target_y), xytext=(8.12, 2.15),
            arrowprops=dict(arrowstyle="->", color=GOLD_COL, lw=1.5),
        )
        ax.add_patch(Circle((9.18, target_y), 0.17, facecolor=WHITE_FILL, edgecolor=INK, lw=1.5))

    # Arrows between boxes
    ax.annotate("", xy=(3.68, 2.02), xytext=(3.36, 2.02),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
    ax.annotate("", xy=(7.08, 2.02), xytext=(6.76, 2.02),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))

    out_path = out_dir / "fig1_cycle_diagram.png"
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_trajectories_and_fixation(out_dir: Path, N: int = 200, h: float = 8.0, q: float = 0.35, seed: int = 42) -> Path:
    """Two-panel story plot: (left) sample trajectories over cycles, (right) exact P(white fixes) curve."""
    rng = np.random.default_rng(seed)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), facecolor=SURFACE)

    # Left panel: sample trajectories from several starting fractions
    ax1.set_facecolor(SURFACE)
    max_steps = 80
    starts = [0.20, 0.45, 0.70, 0.85]
    colors = [BLUE_COL, TEAL_COL, CORAL_COL, GOLD_COL]

    for x0, col in zip(starts, colors):
        w = np.array([int(round(x0 * N))], dtype=np.int64)
        hist = [w[0] / N]
        for _ in range(max_steps):
            w = run_cycle(w, N, h, q, rng)
            hist.append(w[0] / N)
        ax1.plot(np.arange(len(hist)), hist, lw=2.0, color=col, label=f"start x₀ = {x0:.2f}")

    ax1.set_title(f"Sample Trajectories (N={N}, h={h:g}, q={q:g})", fontsize=11, loc="left", color=INK)
    ax1.set_xlabel("Cycle (sexual + asexual step)", color=INK_2)
    ax1.set_ylabel("White fraction x_t", color=INK_2)
    ax1.set_ylim(-0.04, 1.04)
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.legend(frameon=False, fontsize=8.8, loc="center right")
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    # Right panel: exact fixation probability & tipping point (P = 0.5)
    ax2.set_facecolor(SURFACE)
    p_fix = exact_fixation(N, h, q)
    xs = np.linspace(0, 1, N + 1)
    ax2.plot(xs, p_fix, lw=2.3, color=CORAL_COL, label="Exact P(White fixes)")
    ax2.axhline(0.5, color=MUTED, ls="--", lw=1.0)

    # Find approximate crossing where p_fix crosses 0.5
    idx = int(np.argmin(np.abs(p_fix - 0.5)))
    x_tip = xs[idx]
    ax2.plot([x_tip], [p_fix[idx]], marker="o", ms=7, color=INK)
    ax2.annotate(
        f"Tipping point ≈ {x_tip:.2f}\n(50/50 takeover)",
        xy=(x_tip, p_fix[idx]),
        xytext=(min(0.62, x_tip + 0.12), 0.25),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.1),
        fontsize=8.8, color=INK,
    )

    ax2.set_title("Absorbing States (0 or 1) & Tipping Point", fontsize=11, loc="left", color=INK)
    ax2.set_xlabel("Starting white fraction x₀", color=INK_2)
    ax2.set_ylabel("Probability White reaches 1", color=INK_2)
    ax2.set_ylim(-0.04, 1.04)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper left")
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    fig.suptitle("From Step-by-Step Dynamics to Tipping Points", fontsize=13, x=0.01, ha="left", y=1.02, color=INK)
    fig.tight_layout()
    out_path = out_dir / "fig2_trajectories_and_fixation.png"
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_coalescence_burst_diagram(out_dir: Path) -> Path:
    """Visual contrast: pairwise/small merges (Kingman-like) vs. single-parent cloning burst."""
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), facecolor=SURFACE)

    for ax, title, subtitle in [
        (ax1, "Normal / Low-Burst Step", "Mostly pairwise or small merges\n(closer to Kingman intuition)"),
        (ax2, "'Handsome Guy' Cloning Step", "One parent gets big weight N·h\n(multiple lineages merge together)"),
    ]:
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 4.2)
        ax.axis("off")
        ax.set_title(title, fontsize=11, loc="left", color=INK, pad=6)
        ax.text(0.0, 3.85, subtitle, fontsize=8.8, color=INK_2, va="top")

    # Left: 6 individuals at bottom -> 4 parents at top, mostly 1-to-1 or 2-to-1
    bottom_x = np.linspace(0.7, 5.3, 6)
    top_x_left = np.linspace(1.1, 4.9, 4)
    left_edges = [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (5, 3)]
    for b_idx, t_idx in left_edges:
        ax1.plot([bottom_x[b_idx], top_x_left[t_idx]], [0.8, 2.5], color=BLUE_COL, lw=1.6)
    for x in bottom_x:
        ax1.add_patch(Circle((x, 0.8), 0.16, facecolor=WHITE_FILL, edgecolor=INK, lw=1.4, zorder=3))
    for x in top_x_left:
        ax1.add_patch(Circle((x, 2.5), 0.16, facecolor=BLUE_COL, edgecolor=BLUE_COL, lw=1.4, zorder=3))

    # Right: 6 individuals at bottom -> 4 parents at top, 4 of them trace to ONE "handsome" parent
    top_x_right = np.linspace(1.1, 4.9, 4)
    handsome_parent_x = top_x_right[1]
    right_edges = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 0), (5, 3)]
    for b_idx, t_idx in right_edges:
        col = GOLD_COL if t_idx == 1 else BLUE_COL
        lw = 2.2 if t_idx == 1 else 1.4
        ax2.plot([bottom_x[b_idx], top_x_right[t_idx]], [0.8, 2.5], color=col, lw=lw)
    for x in bottom_x:
        ax2.add_patch(Circle((x, 0.8), 0.16, facecolor=WHITE_FILL, edgecolor=INK, lw=1.4, zorder=3))
    for idx, x in enumerate(top_x_right):
        if idx == 1:
            ax2.add_patch(Circle((x, 2.5), 0.25, facecolor="none", edgecolor=GOLD_COL, lw=2.0, ls="--", zorder=2))
            ax2.add_patch(Circle((x, 2.5), 0.17, facecolor=WHITE_FILL, edgecolor=INK, lw=1.5, zorder=3))
            ax2.text(x, 2.88, "h burst", fontsize=8.5, fontweight="bold", color=GOLD_COL, ha="center")
        else:
            ax2.add_patch(Circle((x, 2.5), 0.16, facecolor=BLUE_COL, edgecolor=BLUE_COL, lw=1.4, zorder=3))

    fig.suptitle("Why 'Handsome Guy' Cloning Can Depart from Pure Kingman Coalescence",
                 fontsize=12.5, x=0.01, ha="left", y=1.02, color=INK)
    fig.tight_layout()
    out_path = out_dir / "fig3_coalescence_bursts.png"
    fig.savefig(out_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate storytelling visuals for poster and demo.")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output folder for PNGs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    p1 = make_cycle_diagram(args.out)
    p2 = make_trajectories_and_fixation(args.out)
    p3 = make_coalescence_burst_diagram(args.out)
    print(f"Saved:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()