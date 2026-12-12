"""Generate clean, publication-quality vector PDF figures for the COMS 4705 Final Report.

Reads:
  - <results_dir>/outputs/<run_id>/{config.json, predictions.jsonl, sc_summary.json}
  - <results_dir>/runs/<run_name>/train_log.jsonl
  - <results_dir>/analysis/mast_sample.json

Writes PDF figures to <fig_dir>:
  1. fig1_pareto_math.pdf          (Accuracy vs. Mean Generated Tokens on MATH Levels 3 to 5)
  2. fig2_pareto_gsm8k_and_3b.pdf  (GSM8K saturation control and Qwen2.5-3B scale check)
  3. fig3_training_dynamics.pdf    (Reward, dev accuracy, active groups, and response length)
  4. fig4_ablations_and_flips.pdf  (Mechanism ablations and solver-to-reviser transitions)
  5. fig5_difficulty_and_mast.pdf  (MATH difficulty breakdown and MAST failure taxonomy)

Note: 95% bootstrap confidence intervals are intentionally omitted from the main figures so
overlapping error bars do not obscure the data curves; complete intervals are tabulated in
Appendix A of the report.
"""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": ":",
    "figure.dpi": 220,
})

COLORS = {
    "b1": "#3B6EA5",      # Frozen base model (steel blue)
    "b2": "#E6842A",      # Frozen solver and reviser (warm orange)
    "s1": "#7E57C2",      # Single-agent GRPO step-matched (royal purple)
    "s2": "#2E8B57",      # Single-agent GRPO token-matched (forest green)
    "m1": "#D64545",      # Multi-agent GRPO team reward (crimson red)
    "shared": "#E6842A",  # Shared LoRA ablation
    "per_ag": "#7E57C2",  # Per-agent reward ablation
    "shaped": "#2A9D8F",  # Shaped reward ablation
    "two_r": "#D4A017",   # Two-round ablation
    "b3": "#8C564B",      # Frozen 3B base model (warm brown)
}


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rolling(xs, w=10):
    arr = np.asarray(xs, dtype=float)
    if len(arr) < w:
        return arr
    out = np.convolve(arr, np.ones(w) / w, mode="valid")
    pad = np.array([arr[:i + 1].mean() for i in range(w - 1)])
    return np.concatenate([pad, out])


def sc_points(out_dir, run_id, greedy_id=None, tag_prefix="SC@"):
    pts = []
    if greedy_id:
        cfg = load_json(os.path.join(out_dir, greedy_id, "config.json"))
        if cfg:
            pts.append((cfg["mean_gen_tokens"], cfg["accuracy"], "greedy"))
    cfg_sc = load_json(os.path.join(out_dir, run_id, "config.json"))
    if cfg_sc and "sc_curve" in cfg_sc:
        for k_str in sorted(cfg_sc["sc_curve"].keys(), key=int):
            v = cfg_sc["sc_curve"][k_str]
            pts.append((v["mean_gen_tokens"], v["sc_acc"], f"{tag_prefix}{k_str}"))
    return pts


def plot_pareto_panel(ax, series_list, title, xlabel="Mean Generated Tokens per Problem",
                      ylim=None, legend_loc="lower right", add_greedy_hint=True):
    """Plot clean accuracy vs. token-budget curves without overlapping error bars."""
    handles = []
    for s in series_list:
        pts = s["points"]
        if not pts:
            continue
        greedy_pts = [p for p in pts if p[2] == "greedy"]
        sc_pts = [p for p in pts if p[2] != "greedy"]
        lw = s.get("linewidth", 2.0)
        ms = s.get("markersize", 6.2)
        zo = s.get("zorder", 3)
        if sc_pts:
            xs = [p[0] for p in sc_pts]
            ys = [100.0 * p[1] for p in sc_pts]
            line, = ax.plot(
                xs, ys,
                label=s["label"],
                color=s["color"],
                marker=s["marker"],
                linestyle=s.get("linestyle", "-"),
                linewidth=lw,
                markersize=ms,
                markeredgecolor="white",
                markeredgewidth=0.7,
                alpha=0.95,
                zorder=zo,
            )
            handles.append(line)
            ann_map = s.get("annotate_tags", {})
            for p in sc_pts:
                if p[2] in ann_map:
                    dx, dy = ann_map[p[2]]
                    ax.annotate(
                        p[2], (p[0], 100.0 * p[1]),
                        textcoords="offset points", xytext=(dx, dy),
                        fontsize=7.6, fontweight="bold", color=s["color"],
                    )
        for p in greedy_pts:
            ax.scatter(
                [p[0]], [100.0 * p[1]],
                color=s["color"], marker=s["marker"],
                s=58, facecolors="white", linewidths=1.7, zorder=zo + 4,
            )
    if add_greedy_hint:
        hollow = Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor="white", markeredgecolor="#444444",
            markeredgewidth=1.5, markersize=6.2,
            label="Hollow marker: Greedy decoding",
        )
        handles.append(hollow)
    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Exact-Match Accuracy (%)")
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(handles=handles, frameon=True, facecolor="white", framealpha=0.94,
              edgecolor="#DDDDDD", loc=legend_loc)


def draw_gap_arrow(ax, x, y_low, y_high, label, text_offset_x=110, color="#333333"):
    ax.annotate(
        "", xy=(x, y_high - 0.15), xytext=(x, y_low + 0.15),
        arrowprops=dict(arrowstyle="<->", color=color, lw=1.2, shrinkA=0, shrinkB=0),
        zorder=7,
    )
    ax.text(
        x + text_offset_x, 0.5 * (y_low + y_high), label,
        ha="left" if text_offset_x >= 0 else "right",
        va="center", fontsize=8.0, fontweight="bold", color=color,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        zorder=8,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--fig_dir", required=True)
    args = p.parse_args()
    out_dir = os.path.join(args.results_dir, "outputs")
    runs_dir = os.path.join(args.results_dir, "runs")
    os.makedirs(args.fig_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: MATH Levels 3 to 5 Pareto frontier (Qwen2.5-1.5B)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    series = [
        {"label": "Frozen Base Model, B1", "color": COLORS["b1"], "marker": "o",
         "linestyle": "--", "linewidth": 1.8, "zorder": 3,
         "points": sc_points(out_dir, "b1_math_test_sc8", "b1_math_test")},
        {"label": "Frozen Solver and Reviser, B2", "color": COLORS["b2"], "marker": "s",
         "linestyle": "--", "linewidth": 1.8, "zorder": 3,
         "points": sc_points(out_dir, "b2_math_test_sc4", "b2_math_test")},
        {"label": "Single-Agent GRPO, S1, G = 8", "color": COLORS["s1"], "marker": "^",
         "linestyle": "-", "linewidth": 2.2, "markersize": 6.8, "zorder": 5,
         "annotate_tags": {"SC@1": (-10, -14), "SC@4": (-28, 7), "SC@8": (-36, 7)},
         "points": sc_points(out_dir, "s1_math_test_sc8", "s1_math_test")},
        {"label": "Single-Agent GRPO, S2, G = 16", "color": COLORS["s2"], "marker": "D",
         "linestyle": "-", "linewidth": 2.1, "markersize": 5.8, "zorder": 4,
         "points": sc_points(out_dir, "s2_math_test_sc8", "s2_math_test")},
        {"label": "Multi-Agent GRPO, M1, Team Reward", "color": COLORS["m1"], "marker": "*",
         "linestyle": "-", "linewidth": 2.2, "markersize": 8.5, "zorder": 5,
         "annotate_tags": {"SC@1": (6, -12), "SC@2": (-10, -13), "SC@4": (-28, -13)},
         "points": sc_points(out_dir, "m1_math_test_sc4", "m1_math_test")},
    ]
    if any(s["points"] for s in series):
        plot_pareto_panel(
            ax, series,
            "MATH Levels 3 to 5: Accuracy vs. Inference Token Budget, Qwen2.5-1.5B",
            ylim=(43.2, 59.5), legend_loc="lower right",
        )
        ax.set_xlim(350, 5400)
        # Highlight key matched-budget gaps between S1 and M1
        draw_gap_arrow(ax, 2440, 45.25, 53.09, "+7.8 pp", text_offset_x=95)
        draw_gap_arrow(ax, 4880, 51.04, 57.13, "+6.1 pp", text_offset_x=-135)
        fig.tight_layout()
        fig.savefig(os.path.join(args.fig_dir, "fig1_pareto_math.pdf"))
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: GSM8K Saturation Control & Qwen2.5-3B Scale Check
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    gsm_series = [
        {"label": "Frozen Base Model, B1", "color": COLORS["b1"], "marker": "o",
         "linestyle": "--", "linewidth": 1.9, "zorder": 4,
         "points": sc_points(out_dir, "b1_gsm8k_test_sc8", "b1_gsm8k_test")},
        {"label": "Single-Agent GRPO, S2, G = 16", "color": COLORS["s2"], "marker": "D",
         "linestyle": "-", "linewidth": 2.1, "markersize": 5.8, "zorder": 5,
         "annotate_tags": {"SC@4": (-24, 7), "SC@8": (-26, 8)},
         "points": sc_points(out_dir, "s2_gsm8k_test_sc8", "s2_gsm8k_test")},
        {"label": "Multi-Agent GRPO, M1", "color": COLORS["m1"], "marker": "*",
         "linestyle": "-", "linewidth": 2.4, "markersize": 8.5, "zorder": 3,
         "annotate_tags": {"SC@2": (-10, -14), "SC@4": (-14, -14)},
         "points": sc_points(out_dir, "m1_gsm8k_test_sc4", "m1_gsm8k_test")},
        {"label": "Frozen Solver and Reviser, B2", "color": COLORS["b2"], "marker": "s",
         "linestyle": "--", "linewidth": 1.6, "markersize": 5.4, "zorder": 4,
         "points": sc_points(out_dir, "b2_gsm8k_test_sc4", "b2_gsm8k_test")},
    ]
    m3b_series = [
        {"label": "Frozen 3B Base, B1", "color": COLORS["b1"], "marker": "o",
         "linestyle": "--", "linewidth": 1.8, "markersize": 5.8, "zorder": 3,
         "points": sc_points(out_dir, "b1_math3b_test_sc8", "b1_math3b_test")},
        {"label": "Frozen 3B Solver+Rev, B2", "color": COLORS["b2"], "marker": "s",
         "linestyle": "--", "linewidth": 1.7, "markersize": 5.4, "zorder": 3,
         "points": sc_points(out_dir, "b2_math3b_test_sc4", "b2_math3b_test")},
        {"label": "Single-Agent GRPO 3B, S2", "color": COLORS["s2"], "marker": "D",
         "linestyle": "-", "linewidth": 2.2, "markersize": 6.0, "zorder": 5,
         "annotate_tags": {"SC@4": (-24, 8), "SC@8": (-34, 8)},
         "points": sc_points(out_dir, "s2_math3b_step60_test_sc8", "s2_math3b_step60_test")},
        {"label": "Multi-Agent GRPO 3B, M1", "color": COLORS["m1"], "marker": "*",
         "linestyle": "-", "linewidth": 2.2, "markersize": 8.6, "zorder": 5,
         "annotate_tags": {"SC@2": (-10, -14), "SC@4": (-28, -14)},
         "points": sc_points(out_dir, "m1_math3b_test_sc4", "m1_math3b_test")},
    ]
    if any(s["points"] for s in gsm_series) or any(s["points"] for s in m3b_series):
        plot_pareto_panel(
            ax1, gsm_series,
            "A. GSM8K Saturation Control, Qwen2.5-1.5B",
            ylim=(71.2, 84.8), legend_loc="lower right",
        )
        ax1.set_xlim(150, 2650)
        draw_gap_arrow(ax1, 1200, 73.24, 78.50, "+5.3 pp", text_offset_x=65)
        draw_gap_arrow(ax1, 2400, 79.30, 81.24, "+1.9 pp", text_offset_x=-80)

        plot_pareto_panel(
            ax2, m3b_series,
            "B. MATH Levels 3 to 5 Scale-Up, Qwen2.5-3B",
            ylim=(54.8, 70.2), legend_loc="lower right",
        )
        ax2.set_xlim(400, 5650)
        draw_gap_arrow(ax2, 2540, 57.38, 62.49, "+5.1 pp", text_offset_x=115)
        draw_gap_arrow(ax2, 5080, 63.21, 66.99, "+3.8 pp", text_offset_x=-145)

        fig.tight_layout(w_pad=2.2)
        fig.savefig(os.path.join(args.fig_dir, "fig2_pareto_gsm8k_and_3b.pdf"))
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Training Dynamics on MATH Levels 3 to 5 (1.5B)
    # ------------------------------------------------------------------
    run_specs = [
        ("math_single_step", "Single-Agent GRPO, S1, G = 8", COLORS["s1"]),
        ("math_single_tok_g", "Single-Agent GRPO, S2, G = 16", COLORS["s2"]),
        ("math_multi", "Multi-Agent GRPO, M1, G = 8", COLORS["m1"]),
    ]
    logs = [(lbl, col, load_jsonl(os.path.join(runs_dir, rn, "train_log.jsonl")))
            for rn, lbl, col in run_specs]
    if any(lg for _, _, lg in logs):
        fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4))
        legend_handles = []
        for lbl, col, lg in logs:
            if not lg:
                continue
            toks_m = [r["gen_tokens"] / 1e6 for r in lg if r["step"] > 0]
            rew = [r["reward_mean"] for r in lg if r["step"] > 0]
            h, = axes[0, 0].plot(toks_m, rolling(rew, 10), label=lbl, color=col, linewidth=1.9)
            legend_handles.append(h)

            dev_pts = [(r["dev_at_gen_tokens"] / 1e6, 100.0 * r["dev_acc"])
                       for r in lg if "dev_acc" in r]
            if dev_pts:
                axes[0, 1].plot(
                    [pt[0] for pt in dev_pts], [pt[1] for pt in dev_pts],
                    marker="o", markersize=5.5, color=col, linewidth=1.9,
                )

            mixed_pct = [100.0 * (1.0 - r["frac_zero_std_groups"])
                         for r in lg if r["step"] > 0]
            axes[1, 0].plot(toks_m, rolling(mixed_pct, 10), color=col, linewidth=1.9)

            lens = [r.get("gen_len_solver", 0) for r in lg if r["step"] > 0]
            axes[1, 1].plot(toks_m, rolling(lens, 10), color=col, linewidth=1.9)

        axes[0, 0].set_title("A. Training Rollout Reward, 10-Step Average")
        axes[0, 0].set_xlabel("Cumulative Generated Training Tokens, Millions")
        axes[0, 0].set_ylabel("Mean Rollout Reward")

        axes[0, 1].set_title("B. MATH Development Set Accuracy")
        axes[0, 1].set_xlabel("Cumulative Generated Training Tokens, Millions")
        axes[0, 1].set_ylabel("Development Accuracy (%)")
        axes[0, 1].set_ylim(61.4, 67.3)

        axes[1, 0].set_title("C. Active Learning Signal, Mixed-Reward Groups")
        axes[1, 0].set_xlabel("Cumulative Generated Training Tokens, Millions")
        axes[1, 0].set_ylabel("Mixed-Reward Groups (%)")
        axes[1, 0].set_ylim(38, 78)

        axes[1, 1].set_title("D. Mean Solver Completion Length")
        axes[1, 1].set_xlabel("Cumulative Generated Training Tokens, Millions")
        axes[1, 1].set_ylabel("Tokens per Solution")

        fig.legend(
            handles=legend_handles, loc="upper center", ncol=3,
            frameon=True, facecolor="white", edgecolor="#DDDDDD",
            fontsize=9.0, bbox_to_anchor=(0.5, 0.995),
        )
        fig.tight_layout(rect=[0, 0, 1, 0.935], h_pad=1.8, w_pad=1.8)
        fig.savefig(os.path.join(args.fig_dir, "fig3_training_dynamics.pdf"))
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Mechanism Ablations & Solver-to-Reviser Transition Rates
    # ------------------------------------------------------------------
    abl_specs = [
        ("B1 Frozen\n1 pass", "b1_math_test", COLORS["b1"]),
        ("S2 Single\n1 pass", "s2_math_test", COLORS["s2"]),
        ("M1 Team\n2 passes", "m1_math_test", COLORS["m1"]),
        ("Shared\n2 passes", "m_shared_math_test", COLORS["shared"]),
        ("Per-Agent\n2 passes", "m_per_agent_math_test", COLORS["per_ag"]),
        ("Shaped\n2 passes", "m_shaped_math_test", COLORS["shaped"]),
        ("Two-Round\n4 passes", "m_2rounds_math_test", COLORS["two_r"]),
    ]
    abl_data = []
    for lbl, rid, col in abl_specs:
        c = load_json(os.path.join(out_dir, rid, "config.json"))
        if c:
            abl_data.append((lbl, c["accuracy"] * 100.0, col))

    flip_specs = [
        ("Frozen\n1.5B", "b2_math_test"),
        ("S1\nSelfRev", "s1_math_test_selfrev"),
        ("S2\nSelfRev", "s2_math_test_selfrev"),
        ("M1\nTeam", "m1_math_test"),
        ("Shared\nLoRA", "m_shared_math_test"),
        ("Per\nAgent", "m_per_agent_math_test"),
        ("Shaped\nRew", "m_shaped_math_test"),
        ("Two\nRound", "m_2rounds_math_test"),
        ("Frozen\n3B", "b2_math3b_test"),
        ("S2 3B\nSelfRev", "s2_math3b_step60_test_selfrev"),
        ("M1 3B\nTeam", "m1_math3b_test"),
    ]
    flip_data = []
    for lbl, rid in flip_specs:
        c = load_json(os.path.join(out_dir, rid, "config.json"))
        if c and c.get("flips"):
            fl = c["flips"]
            flip_data.append((lbl, 100.0 * fl["wrong_to_right"], 100.0 * fl["right_to_wrong"]))

    if abl_data and flip_data:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))

        xs = np.arange(len(abl_data))
        vals = [d[1] for d in abl_data]
        ax1.bar(xs, vals, color=[d[2] for d in abl_data], width=0.64,
                alpha=0.92, edgecolor="#333333", linewidth=0.6, zorder=3)
        s2_acc = vals[1]
        ax1.axhline(s2_acc, color=COLORS["s2"], linestyle="--", linewidth=1.3, zorder=4)
        ax1.text(len(abl_data) - 0.55, s2_acc + 0.35, f"S2 single-pass baseline: {s2_acc:.1f}%",
                 ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=COLORS["s2"])
        ax1.set_xticks(xs)
        ax1.set_xticklabels([d[0] for d in abl_data], fontsize=8.0)
        ax1.set_ylim(44.0, 52.0)
        ax1.set_ylabel("MATH Levels 3 to 5 Greedy Accuracy (%)")
        ax1.set_title("A. Mechanism Ablations, Greedy Decoding", pad=8)
        for i, v in enumerate(vals):
            ax1.text(i, v + 0.14, f"{v:.1f}%", ha="center", va="bottom",
                     fontsize=8.0, fontweight="bold", color="#222222")

        fx = np.arange(len(flip_data))
        w = 0.38
        w2r = [d[1] for d in flip_data]
        r2w = [d[2] for d in flip_data]
        ax2.bar(fx - w / 2, w2r, width=w, label="Wrong to Right, Correction",
                color=COLORS["s2"], edgecolor="#333333", linewidth=0.5, zorder=3)
        ax2.bar(fx + w / 2, r2w, width=w, label="Right to Wrong, Breakage",
                color=COLORS["m1"], edgecolor="#333333", linewidth=0.5, zorder=3)
        # Visual divider between 1.5B systems (8 bars) and 3B systems (3 bars)
        ax2.axvline(7.5, color="#777777", linestyle="--", linewidth=1.1, zorder=2)
        ax2.text(5.45, 6.48, "1.5B Models", ha="center", va="top", fontsize=8.4,
                 fontweight="bold", color="#555555")
        ax2.text(9.05, 6.48, "3B Models", ha="center", va="top", fontsize=8.4,
                 fontweight="bold", color="#555555")
        for i, (c_val, b_val) in enumerate(zip(w2r, r2w)):
            ax2.text(i - w / 2, c_val + 0.09, f"{c_val:.1f}", ha="center", va="bottom",
                     fontsize=6.6, color="#1F603B", fontweight="bold")
            ax2.text(i + w / 2, b_val + 0.09, f"{b_val:.1f}", ha="center", va="bottom",
                     fontsize=6.6, color="#9E2A2B", fontweight="bold")
        ax2.set_xticks(fx)
        ax2.set_xticklabels([d[0] for d in flip_data], fontsize=7.2)
        ax2.set_ylim(0, 6.8)
        ax2.set_ylabel("Transition Rate (%)")
        ax2.set_title("B. Solver-to-Reviser Answer Transitions, MATH", pad=8)
        ax2.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper left", fontsize=7.8)

        fig.tight_layout(w_pad=2.0)
        fig.savefig(os.path.join(args.fig_dir, "fig4_ablations_and_flips.pdf"))
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Difficulty Breakdown (Levels 3 to 5) & MAST Failure Modes
    # ------------------------------------------------------------------
    mast = load_json(os.path.join(args.results_dir, "analysis", "mast_sample.json"))
    lvl_runs = [
        ("Frozen 1.5B, B1", "b1_math_test", COLORS["b1"]),
        ("Single-Agent GRPO, S2", "s2_math_test", COLORS["s2"]),
        ("Multi-Agent GRPO, M1", "m1_math_test", COLORS["m1"]),
        ("Frozen 3B, B1", "b1_math3b_test", COLORS["b3"]),
    ]
    lvl_rows = []
    for lbl, rid, col in lvl_runs:
        c = load_json(os.path.join(out_dir, rid, "config.json"))
        if c and c.get("levels"):
            lvl_rows.append((lbl, [100.0 * c["levels"][k]["acc"] for k in ("3", "4", "5")], col))

    if lvl_rows and mast:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))
        lx = np.arange(3)
        bw = 0.19
        for idx, (lbl, vals, col) in enumerate(lvl_rows):
            offset = (idx - (len(lvl_rows) - 1) / 2.0) * bw
            ax1.bar(lx + offset, vals, width=bw, label=lbl, color=col,
                    edgecolor="#333333", linewidth=0.5, zorder=3)
            for j, v in enumerate(vals):
                ax1.text(lx[j] + offset, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=7.0, fontweight="bold", color="#222222")
        ax1.set_xticks(lx)
        ax1.set_xticklabels(["MATH Level 3", "MATH Level 4", "MATH Level 5"])
        ax1.set_ylim(0, 88)
        ax1.set_ylabel("Exact-Match Accuracy (%)")
        ax1.set_title("A. Greedy Accuracy by Problem Difficulty", pad=8)
        ax1.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right")

        cats = [
            ("Sycophancy or\nRubber-Stamping",
             mast["category_counts"].get("sycophancy_or_rubber_stamping", 0), COLORS["m1"]),
            ("Truncation or\nToken Limit",
             mast["category_counts"].get("truncation_or_budget_exhaustion", 0), COLORS["b2"]),
            ("Over-Correction\nRight to Wrong",
             mast["category_counts"].get("over_correction_right_to_wrong", 0), COLORS["per_ag"]),
        ]
        tot = mast["n_sampled"]
        cx = np.arange(len(cats))
        pcts = [100.0 * c[1] / tot for c in cats]
        ax2.bar(cx, pcts, color=[c[2] for c in cats], edgecolor="#333333",
                linewidth=0.6, width=0.52, zorder=3)
        ax2.set_xticks(cx)
        ax2.set_xticklabels([c[0] for c in cats], fontsize=8.5)
        ax2.set_ylim(0, 104)
        ax2.set_ylabel("Share of Sampled Failures (%)")
        ax2.set_title(f"B. Failure Modes in {tot} Random M1 Errors", pad=8)
        for i, (p_val, c) in enumerate(zip(pcts, cats)):
            ax2.text(i, p_val + 2.2, f"{p_val:.1f}%\n{c[1]} of {tot}",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#222222")

        fig.tight_layout(w_pad=2.2)
        fig.savefig(os.path.join(args.fig_dir, "fig5_difficulty_and_mast.pdf"))
        plt.close(fig)

    print(f"Finished clean figure generation in {args.fig_dir}")


if __name__ == "__main__":
    main()
