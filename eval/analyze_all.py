"""Comprehensive statistical analysis, LaTeX table generation, and MAST failure sampling
for the COMS 4705 Final Project.
"""
import argparse
import json
import math
import os
import random
from collections import Counter

from eval.metrics import (
    accuracy,
    bootstrap_ci,
    flip_rates,
    level_summary,
    load_run,
    mcnemar,
    mean_gen_tokens,
    paired_bootstrap,
)


def load_config(run_dir):
    with open(os.path.join(run_dir, "config.json")) as f:
        return json.load(f)


def load_sc(run_dir):
    p = os.path.join(run_dir, "sc_summary.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def paired_sc_test(sc_a, sc_b, n_boot=2000, seed=0):
    """Paired bootstrap CI and sign-flip p-value on per-problem SC scores."""
    assert len(sc_a) == len(sc_b)
    diffs = [b - a for a, b in zip(sc_a, sc_b)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]
    # Two-sided paired bootstrap p-value
    p_pos = sum(1 for x in boots if x <= 0) / n_boot
    p_neg = sum(1 for x in boots if x >= 0) / n_boot
    p_val = min(1.0, 2 * min(p_pos, p_neg))
    return {"diff": mean_d, "ci_lo": lo, "ci_hi": hi, "p_boot": p_val}


def sample_mast_failures(run_dir, out_json, out_md, n_sample=60, seed=42):
    """Extract a deterministic random sample of failed multi-agent collaborations
    with structural pre-coding and readable transcripts for MAST analysis."""
    rows = load_run(run_dir)
    failures = [r for r in rows if not r["final_correct"]]
    rng = random.Random(seed)
    sample = rng.sample(failures, min(n_sample, len(failures)))

    coded = []
    counts = Counter()
    for r in sample:
        t0, t1 = r["turns"][0], r["turns"][-1]
        s_ok = bool(t0["correct"])
        r_trunc = t1.get("finish_reason") == "length"
        s_trunc = t0.get("finish_reason") == "length"
        no_box = t1.get("method") != "boxed"
        same_ans = (t0.get("pred") == t1.get("pred"))

        if s_ok:
            cat = "over_correction_right_to_wrong"
        elif r_trunc or s_trunc:
            cat = "truncation_or_budget_exhaustion"
        elif no_box:
            cat = "format_extraction_failure"
        elif same_ans:
            cat = "sycophancy_or_rubber_stamping"
        else:
            cat = "failed_revision_wrong_to_wrong"
        counts[cat] += 1
        coded.append({
            "qid": r["qid"],
            "level": r.get("level"),
            "subject": r.get("subject"),
            "gold": r["gold"],
            "solver_pred": t0.get("pred"),
            "solver_correct": s_ok,
            "reviser_pred": t1.get("pred"),
            "reviser_correct": bool(t1["correct"]),
            "structural_category": cat,
            "solver_tokens": t0["gen_tokens"],
            "reviser_tokens": t1["gen_tokens"],
            "solver_text": t0["text"],
            "reviser_text": t1["text"],
        })

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"n_total_failures": len(failures), "n_sampled": len(coded),
                   "category_counts": dict(counts), "items": coded}, f, indent=2)

    with open(out_md, "w") as f:
        f.write(f"# MAST Failure Sample ({len(coded)} of {len(failures)} failures)\n\n")
        for k, v in counts.most_common():
            f.write(f"- **{k}**: {v} ({100*v/len(coded):.1f}%)\n")
        f.write("\n---\n")
        for idx, item in enumerate(coded[:15], 1):
            f.write(f"\n## Case {idx}: `{item['qid']}` (Level {item['level']}, {item['subject']}) — `{item['structural_category']}`\n")
            f.write(f"- Gold: `{item['gold']}` | Solver: `{item['solver_pred']}` ({item['solver_correct']}) | Reviser: `{item['reviser_pred']}`\n\n")
            f.write(f"**Solver ({item['solver_tokens']} tok):**\n{item['solver_text'][:1200]}\n\n")
            f.write(f"**Reviser ({item['reviser_tokens']} tok):**\n{item['reviser_text'][:1200]}\n")

    print(f"MAST sample written: {out_json} | counts={dict(counts)}")
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mast_run", help="Run dir to sample MAST failures from")
    p.add_argument("--out_dir", default="analysis")
    args = p.parse_args()
    if args.mast_run:
        sample_mast_failures(
            args.mast_run,
            os.path.join(args.out_dir, "mast_sample.json"),
            os.path.join(args.out_dir, "mast_sample.md"),
        )
