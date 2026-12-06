"""Generate all publication-quality vector PDF figures for the COMS 4705 Final Report.

Reads:
  - <results_dir>/outputs/<run_id>/{config.json, predictions.jsonl, sc_summary.json}
  - <results_dir>/runs/<run_name>/train_log.jsonl
  - <results_dir>/analysis/mast_sample.json

Writes PDF figures to <fig_dir>:
  1. fig1_pareto_math.pdf          (Accuracy vs. Mean Generated Tokens on MATH L3-5)
  2. fig2_pareto_gsm8k_and_3b.pdf  (GSM8K saturation regime & Qwen2.5-3B scale regime)
  3. fig3_training_dynamics.pdf    (Reward, dev acc vs train tokens, group mix, length)
  4. fig4_ablations_and_flips.pdf  (Ablation accuracy + Solver->Reviser transition rates)
  5. fig5_difficulty_and_mast.pdf  (MATH L3/L4/L5 + GSM8K breakdown & MAST failure modes)
"""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 200,
})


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
    pad = np.array([arr[:i+1].mean() for i in range(w - 1)])
    return np.concatenate([pad, out])


def plot_pareto_panel(ax, series_list, title, xlabel="Mean generated tokens / problem"):
    """series_list: list of dicts {label, color, marker, linestyle, annotate_sc, points: [(tok, acc, lo, hi, tag)]}"""
    for s in series_list:
        pts = s["points"]
        if not pts:
            continue
        greedy_pts = [p for p in pts if p[4] == "greedy"]
        sc_pts = [p for p in pts if p[4] != "greedy"]
        if sc_pts:
            xs = [p[0] for p in sc_pts]
            ys = [100.0 * p[1] for p in sc_pts]
            yerr_lo = [100.0 * (p[1] - p[2]) for p in sc_pts]
            yerr_hi = [100.0 * (p[3] - p[1]) for p in sc_pts]
            ax.errorbar(
                xs, ys, yerr=[yerr_lo, yerr_hi],
                label=s["label"], color=s["color"], marker=s["marker"],
                linestyle=s.get("linestyle", "-"), linewidth=1.8, markersize=5.8,
                capsize=2.5, alpha=0.92,
            )
            if s.get("annotate_sc", False):
                for p in sc_pts:
                    if p[4] in ("SC@1", "SC@4", "SC@8", "SC@2"):
                        ax.annotate(p[4], (p[0], 100.0 * p[1]), textcoords="offset points",
                                    xytext=(4, 5), fontsize=7.5, fontweight="bold", color=s["color"])
        for p in greedy_pts:
            ax.scatter([p[0]], [100.0 * p[1]], color=s["color"], marker=s["marker"],
                       s=52, facecolors="white", linewidths=1.6, zorder=6)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")


def sc_points(out_dir, run_id, greedy_id=None, tag_prefix="SC@"):
    pts = []
    if greedy_id:
        cfg = load_json(os.path.join(out_dir, greedy_id, "config.json"))
        if cfg:
            pts.append((cfg["mean_gen_tokens"], cfg["accuracy"], cfg["ci_lo"], cfg["ci_hi"], "greedy"))
    cfg_sc = load_json(os.path.join(out_dir, run_id, "config.json"))
    if cfg_sc and "sc_curve" in cfg_sc:
        for k_str in sorted(cfg_sc["sc_curve"].keys(), key=int):
            v = cfg_sc["sc_curve"][k_str]
            pts.append((v["mean_gen_tokens"], v["sc_acc"], v["sc_ci_lo"], v["sc_ci_hi"], f"{tag_prefix}{k_str}"))
    return pts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--fig_dir", required=True)
    args = p.parse_args()
    out_dir = os.path.join(args.results_dir, "outputs")
    runs_dir = os.path.join(args.results_dir, "runs")
    os.makedirs(args.fig_dir, exist_ok=True)

    # 1. Fig 1: MATH L3-5 Pareto (1.5B)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    series = [
        {"label": "Frozen Base (CoT + SC@k)", "color": "#4C78A8", "marker": "o", "linestyle": "--",
         "points": sc_points(out_dir, "b1_math_test_sc8", "b1_math_test")},
        {"label": "Frozen Solver-Reviser (+ SC@k)", "color": "#F58518", "marker": "s", "linestyle": "--",
         "points": sc_points(out_dir, "b2_math_test_sc4", "b2_math_test")},
        {"label": "Single GRPO (Step-matched, G=8)", "color": "#72B7B2", "marker": "^", "linestyle": "-", "annotate_sc": True,
         "points": sc_points(out_dir, "s1_math_test_sc8", "s1_math_test")},
        {"label": "Single GRPO (Token-matched, G=16)", "color": "#54A24B", "marker": "D", "linestyle": "-",
         "points": sc_points(out_dir, "s2_math_test_sc8", "s2_math_test")},
        {"label": "Single GRPO (Token-matched, 2x steps)", "color": "#B279A2", "marker": "v", "linestyle": "-.",
         "points": sc_points(out_dir, "s3_math_test_sc8", "s3_math_test")},
        {"label": "Multi-Agent GRPO (Solver-Reviser)", "color": "#E45756", "marker": "*", "linestyle": "-", "annotate_sc": True,
         "points": sc_points(out_dir, "m1_math_test_sc4", "m1_math_test")},
    ]
    if any(s["points"] for s in series):
        plot_pareto_panel(ax, series, "MATH (Levels 3–5): Accuracy vs. Inference Token Budget (Qwen2.5-1.5B)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.fig_dir, "fig1_pareto_math.pdf"))
        plt.close(fig)

    # 2. Fig 2: GSM8K & 3B MATH side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    gsm_series = [
        {"label": "Frozen CoT + SC@k", "color": "#4C78A8", "marker": "o", "linestyle": "--",
         "points": sc_points(out_dir, "b1_gsm8k_test_sc8", "b1_gsm8k_test")},
        {"label": "Frozen Solver-Reviser", "color": "#F58518", "marker": "s", "linestyle": "--",
         "points": sc_points(out_dir, "b2_gsm8k_test_sc4", "b2_gsm8k_test")},
        {"label": "Single GRPO (Tok-matched G=16)", "color": "#54A24B", "marker": "D", "linestyle": "-",
         "points": sc_points(out_dir, "s2_gsm8k_test_sc8", "s2_gsm8k_test")},
        {"label": "Multi-Agent GRPO", "color": "#E45756", "marker": "*", "linestyle": "-",
         "points": sc_points(out_dir, "m1_gsm8k_test_sc4", "m1_gsm8k_test")},
    ]
    m3b_series = [
        {"label": "Frozen 3B CoT + SC@k", "color": "#4C78A8", "marker": "o", "linestyle": "--",
         "points": sc_points(out_dir, "b1_math3b_test_sc8", "b1_math3b_test")},
        {"label": "Frozen 3B Solver-Reviser", "color": "#F58518", "marker": "s", "linestyle": "--",
         "points": sc_points(out_dir, "b2_math3b_test_sc4", "b2_math3b_test")},
        {"label": "Single GRPO 3B (Tok-matched)", "color": "#54A24B", "marker": "D", "linestyle": "-",
         "points": sc_points(out_dir, "s2_math3b_test_sc8", "s2_math3b_test")},
        {"label": "Multi-Agent GRPO 3B", "color": "#E45756", "marker": "*", "linestyle": "-",
         "points": sc_points(out_dir, "m1_math3b_test_sc4", "m1_math3b_test")},
    ]
    if any(s["points"] for s in gsm_series) or any(s["points"] for s in m3b_series):
        plot_pareto_panel(ax1, gsm_series, "GSM8K Saturation Regime (Qwen2.5-1.5B)")
        plot_pareto_panel(ax2, m3b_series, "MATH Levels 3–5 Scale Check (Qwen2.5-3B)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.fig_dir, "fig2_pareto_gsm8k_and_3b.pdf"))
        plt.close(fig)

    # 3. Fig 3: Training Dynamics on MATH 1.5B
    run_specs = [
        ("math_single_step", "Single GRPO (G=8, 1x tok)", "#72B7B2"),
        ("math_single_tok_g", "Single GRPO (G=16, 2x tok)", "#54A24B"),
        ("math_multi", "Multi-Agent GRPO (G=8, 2x tok)", "#E45756"),
    ]
    logs = [(lbl, col, load_jsonl(os.path.join(runs_dir, rn, "train_log.jsonl"))) for rn, lbl, col in run_specs]
    if any(lg for _, _, lg in logs):
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2))
        for lbl, col, lg in logs:
            if not lg:
                continue
            steps = [r["step"] for r in lg if r["step"] > 0]
            toks_m = [r["gen_tokens"] / 1e6 for r in lg if r["step"] > 0]
            rew = [r["reward_mean"] for r in lg if r["step"] > 0]
            axes[0, 0].plot(toks_m, rolling(rew, 10), label=lbl, color=col, linewidth=1.7)
            dev_pts = [(r["dev_at_gen_tokens"] / 1e6, 100.0 * r["dev_acc"]) for r in lg if "dev_acc" in r]
            if dev_pts:
                axes[0, 1].plot([p[0] for p in dev_pts], [p[1] for p in dev_pts],
                                marker="o", label=lbl, color=col, linewidth=1.7)
            mixed = [1.0 - r["frac_zero_std_groups"] for r in lg if r["step"] > 0]
            axes[1, 0].plot(toks_m, rolling(mixed, 10), label=lbl, color=col, linewidth=1.7)
            lens = [r.get("gen_len_solver", 0) for r in lg if r["step"] > 0]
            axes[1, 1].plot(toks_m, rolling(lens, 10), label=lbl, color=col, linewidth=1.7)
        axes[0, 0].set_title("Training Reward vs. Cumulative Gen Tokens")
        axes[0, 0].set_xlabel("Cumulative Training Gen Tokens (M)")
        axes[0, 0].set_ylabel("Mean Rollout Reward")
        axes[0, 1].set_title("MATH Dev Accuracy vs. Cumulative Gen Tokens")
        axes[0, 1].set_xlabel("Cumulative Training Gen Tokens (M)")
        axes[0, 1].set_ylabel("Dev Accuracy (%)")
        axes[1, 0].set_title("Active Learning Signal (Mixed-Reward Groups)")
        axes[1, 0].set_xlabel("Cumulative Training Gen Tokens (M)")
        axes[1, 0].set_ylabel("Fraction Mixed Groups")
        axes[1, 1].set_title("Mean Solver Completion Length")
        axes[1, 1].set_xlabel("Cumulative Training Gen Tokens (M)")
        axes[1, 1].set_ylabel("Tokens")
        for ax in axes.flat:
            ax.legend(frameon=True, facecolor="white", framealpha=0.85)
        fig.tight_layout()
        fig.savefig(os.path.join(args.fig_dir, "fig3_training_dynamics.pdf"))
        plt.close(fig)

    # 4. Fig 4: Mechanism Ablations & Solver->Reviser Transition Rates
    abl_specs = [
        ("B1 Frozen\n(1 gen)", "b1_math_test", "#4C78A8"),
        ("S2 Single\n(1 gen)", "s2_math_test", "#54A24B"),
        ("M1 Team\n(2 gens)", "m1_math_test", "#E45756"),
        ("Shared\n(2 gens)", "m_shared_math_test", "#F58518"),
        ("Per-Agent\n(2 gens)", "m_per_agent_math_test", "#B279A2"),
        ("Shaped\n(2 gens)", "m_shaped_math_test", "#72B7B2"),
        ("2-Rounds\n(4 gens)", "m_2rounds_math_test", "#EECA3B"),
    ]
    abl_data = []
    for lbl, rid, col in abl_specs:
        c = load_json(os.path.join(out_dir, rid, "config.json"))
        if c:
            abl_data.append((lbl, c["accuracy"] * 100, (c["accuracy"] - c["ci_lo"]) * 100, (c["ci_hi"] - c["accuracy"]) * 100, col))

    flip_specs = [
        ("Frozen 1.5B\n(MATH)", "b2_math_test"),
        ("S1 Self-Rev\n(MATH)", "s1_math_test_selfrev"),
        ("S2 Self-Rev\n(MATH)", "s2_math_test_selfrev"),
        ("M1 Team\n(MATH)", "m1_math_test"),
        ("Shared LoRA\n(MATH)", "m_shared_math_test"),
        ("Per-Agent\n(MATH)", "m_per_agent_math_test"),
        ("Shaped\n(MATH)", "m_shaped_math_test"),
        ("Frozen 3B\n(MATH)", "b2_math3b_test"),
    ]
    flip_data = []
    for lbl, rid in flip_specs:
        c = load_json(os.path.join(out_dir, rid, "config.json"))
        if c and c.get("flips"):
            fl = c["flips"]
            flip_data.append((lbl, 100 * fl["wrong_to_right"], 100 * fl["right_to_wrong"], 100 * fl["no_change"]))

    if abl_data and flip_data:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
        xs = np.arange(len(abl_data))
        ax1.bar(xs, [d[1] for d in abl_data], yerr=[[d[2] for d in abl_data], [d[3] for d in abl_data]],
                color=[d[4] for d in abl_data], capsize=3, alpha=0.9, edgecolor="black", linewidth=0.5)
        ax1.set_xticks(xs)
        ax1.set_xticklabels([d[0] for d in abl_data], fontsize=7.8)
        ax1.set_ylim(42, 56)
        ax1.set_ylabel("MATH L3–5 Accuracy (%)")
        ax1.set_title("(a) Mechanism Ablations (Greedy, 95% CI)")
        for i, d in enumerate(abl_data):
            ax1.text(i, d[1] + d[3] + 0.4, f"{d[1]:.1f}%", ha="center", va="bottom", fontsize=7.5)

        fx = np.arange(len(flip_data))
        w = 0.36
        ax2.bar(fx - w/2, [d[1] for d in flip_data], width=w, label="P(Wrong → Right)", color="#54A24B", edgecolor="black", linewidth=0.5)
        ax2.bar(fx + w/2, [d[2] for d in flip_data], width=w, label="P(Right → Wrong)", color="#E45756", edgecolor="black", linewidth=0.5)
        ax2.set_xticks(fx)
        ax2.set_xticklabels([d[0] for d in flip_data], fontsize=7.4)
        ax2.set_ylabel("Transition Rate (%)")
        ax2.set_title("(b) Solver→Reviser Answer Transitions")
        ax2.legend(frameon=True, facecolor="white")
        fig.tight_layout()
        fig.savefig(os.path.join(args.fig_dir, "fig4_ablations_and_flips.pdf"))
        plt.close(fig)

    # 5. Fig 5: Difficulty Breakdown (L3, L4, L5) & MAST Failure Modes
    mast = load_json(os.path.join(args.results_dir, "analysis", "mast_sample.json"))
    lvl_runs = [
        ("Frozen 1.5B (B1)", "b1_math_test", "#4C78A8"),
        ("S2 Single GRPO", "s2_math_test", "#54A24B"),
        ("M1 Multi GRPO", "m1_math_test", "#E45756"),
        ("Frozen 3B (B1)", "b1_math3b_test", "#9D755D"),
    ]
    lvl_rows = []
    for lbl, rid, col in lvl_runs:
        c = load_json(os.path.join(out_dir, rid, "config.json"))
        if c and c.get("levels"):
            lvl_rows.append((lbl, [100 * c["levels"][k]["acc"] for k in ("3", "4", "5")], col))

    if lvl_rows and mast:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
        lx = np.arange(3)
        bw = 0.19
        for idx, (lbl, vals, col) in enumerate(lvl_rows):
            offset = (idx - (len(lvl_rows) - 1) / 2) * bw
            ax1.bar(lx + offset, vals, width=bw, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        ax1.set_xticks(lx)
        ax1.set_xticklabels(["MATH Level 3", "MATH Level 4", "MATH Level 5"])
        ax1.set_ylabel("Exact-Match Accuracy (%)")
        ax1.set_title("(a) Accuracy by Problem Difficulty")
        ax1.legend(frameon=True, facecolor="white", loc="upper right")

        cats = [
            ("Sycophancy /\nRubber-Stamping", mast["category_counts"].get("sycophancy_or_rubber_stamping", 0), "#E45756"),
            ("Truncation /\nBudget Cap", mast["category_counts"].get("truncation_or_budget_exhaustion", 0), "#F58518"),
            ("Over-Correction\n(Right → Wrong)", mast["category_counts"].get("over_correction_right_to_wrong", 0), "#B279A2"),
        ]
        tot = mast["n_sampled"]
        cx = np.arange(len(cats))
        pcts = [100.0 * c[1] / tot for c in cats]
        ax2.bar(cx, pcts, color=[c[2] for c in cats], edgecolor="black", linewidth=0.6, width=0.55)
        ax2.set_xticks(cx)
        ax2.set_xticklabels([c[0] for c in cats], fontsize=8.5)
        ax2.set_ylim(0, 102)
        ax2.set_ylabel("Share of Sampled Failures (%)")
        ax2.set_title(f"(b) MAST Failure Taxonomy on M1 (n={tot} random failures)")
        for i, (p_val, c) in enumerate(zip(pcts, cats)):
            ax2.text(i, p_val + 2.0, f"{p_val:.1f}%\n({c[1]}/{tot})", ha="center", va="bottom", fontsize=8.2)
        fig.tight_layout()
        fig.savefig(os.path.join(args.fig_dir, "fig5_difficulty_and_mast.pdf"))
        plt.close(fig)

    print(f"Finished figure generation in {args.fig_dir}")


if __name__ == "__main__":
    main()
