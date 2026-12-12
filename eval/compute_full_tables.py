"""Compute all exact statistical tests (McNemar, paired bootstrap), compute ledgers,
and summary tables across every completed run in results/.
"""
import json
import os
import random
from eval.metrics import load_run, mcnemar, paired_bootstrap, accuracy, bootstrap_ci, mean_gen_tokens, flip_rates, level_summary

RESULTS = "/Users/andyge/Desktop/COMS4705W Natural Language Processing/COMS4705_Project_Code/results"
OUT = os.path.join(RESULTS, "outputs")
RUNS = os.path.join(RESULTS, "runs")


def paired_sc(run_a, k_a, run_b, k_b, n_boot=2000):
    sa = json.load(open(os.path.join(OUT, run_a, "sc_summary.json")))[str(k_a)]["per_problem_sc"]
    sb = json.load(open(os.path.join(OUT, run_b, "sc_summary.json")))[str(k_b)]["per_problem_sc"]
    assert len(sa) == len(sb)
    diffs = [b - a for a, b in zip(sa, sb)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(0)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]
    p_val = min(1.0, 2 * min(sum(1 for x in boots if x <= 0) / n_boot, sum(1 for x in boots if x >= 0) / n_boot))
    return mean_d, lo, hi, p_val


def main():
    print("=== PAIRWISE MCNEMAR & PAIRED BOOTSTRAP (GREEDY) ===")
    pairs = [
        ("MATH B1 vs B2", "b1_math_test", "b2_math_test"),
        ("MATH B1 vs S1", "b1_math_test", "s1_math_test"),
        ("MATH B1 vs S2", "b1_math_test", "s2_math_test"),
        ("MATH B1 vs M1", "b1_math_test", "m1_math_test"),
        ("MATH S2 vs M1", "s2_math_test", "m1_math_test"),
        ("MATH M1 vs Shared", "m1_math_test", "m_shared_math_test"),
        ("MATH M1 vs PerAgent", "m1_math_test", "m_per_agent_math_test"),
        ("MATH M1 vs Shaped", "m1_math_test", "m_shaped_math_test"),
        ("GSM8K B1 vs B2", "b1_gsm8k_test", "b2_gsm8k_test"),
        ("GSM8K B1 vs S2", "b1_gsm8k_test", "s2_gsm8k_test"),
        ("GSM8K S2 vs M1", "s2_gsm8k_test", "m1_gsm8k_test"),
        ("3B MATH B1 vs B2", "b1_math3b_test", "b2_math3b_test"),
        ("3B MATH B1 vs S2(60)", "b1_math3b_test", "s2_math3b_step60_test"),
        ("3B MATH B2 vs M1(60)", "b2_math3b_test", "m1_math3b_test"),
        ("3B MATH S2(60) vs M1(60)", "s2_math3b_step60_test", "m1_math3b_test"),
        ("3B MATH S2-selfrev vs M1", "s2_math3b_step60_test_selfrev", "m1_math3b_test"),
        ("3B MATH S2 vs S2-selfrev", "s2_math3b_step60_test", "s2_math3b_step60_test_selfrev"),
    ]
    for label, a_id, b_id in pairs:
        pa, pb = os.path.join(OUT, a_id), os.path.join(OUT, b_id)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        ra, rb = load_run(pa), load_run(pb)
        b_only, a_only, pval = mcnemar(ra, rb)
        diff, lo, hi = paired_bootstrap(ra, rb, n_boot=2000)
        print(f"{label:24s}: B-A = {100*diff:+5.2f}pp [{100*lo:+5.2f}, {100*hi:+5.2f}], B-only={b_only:2d}, A-only={a_only:2d}, McNemar p={pval:.4g}")

    print("\n=== PAIRWISE COMPUTE-MATCHED SC@k COMPARISONS (PAIRED BOOTSTRAP) ===")
    sc_pairs = [
        ("MATH Frozen SC@4 vs B2 SC@2 (~2.5k tok)", "b2_math_test_sc4", 2, "b1_math_test_sc8", 4),
        ("MATH Frozen SC@8 vs B2 SC@4 (~5.0k tok)", "b2_math_test_sc4", 4, "b1_math_test_sc8", 8),
        ("MATH S1 SC@4 vs M1 SC@2 (~2.4k tok)", "m1_math_test_sc4", 2, "s1_math_test_sc8", 4),
        ("MATH S1 SC@8 vs M1 SC@4 (~4.9k tok)", "m1_math_test_sc4", 4, "s1_math_test_sc8", 8),
        ("MATH S2 SC@4 vs M1 SC@2 (~2.5k tok)", "m1_math_test_sc4", 2, "s2_math_test_sc8", 4),
        ("MATH S2 SC@8 vs M1 SC@4 (~4.9k tok)", "m1_math_test_sc4", 4, "s2_math_test_sc8", 8),
        ("GSM8K Frozen SC@8 vs B2 SC@4 (~2.4k tok)", "b2_gsm8k_test_sc4", 4, "b1_gsm8k_test_sc8", 8),
        ("GSM8K S2 SC@4 vs M1 SC@2 (~1.2k tok)", "m1_gsm8k_test_sc4", 2, "s2_gsm8k_test_sc8", 4),
        ("GSM8K S2 SC@8 vs M1 SC@4 (~2.4k tok)", "m1_gsm8k_test_sc4", 4, "s2_gsm8k_test_sc8", 8),
        ("3B MATH Frozen SC@4 vs B2 SC@2 (~2.6k tok)", "b2_math3b_test_sc4", 2, "b1_math3b_test_sc8", 4),
        ("3B MATH Frozen SC@8 vs B2 SC@4 (~5.2k tok)", "b2_math3b_test_sc4", 4, "b1_math3b_test_sc8", 8),
        ("3B MATH S2(60) SC@4 vs M1(60) SC@2 (~2.5k)", "m1_math3b_test_sc4", 2, "s2_math3b_step60_test_sc8", 4),
        ("3B MATH S2(60) SC@8 vs M1(60) SC@4 (~5.1k)", "m1_math3b_test_sc4", 4, "s2_math3b_step60_test_sc8", 8),
    ]
    for label, a_id, ka, b_id, kb in sc_pairs:
        if not (os.path.exists(os.path.join(OUT, a_id, "sc_summary.json")) and os.path.exists(os.path.join(OUT, b_id, "sc_summary.json"))):
            continue
        diff, lo, hi, pval = paired_sc(a_id, ka, b_id, kb)
        print(f"{label:44s}: Single-Multi = {100*diff:+5.2f}pp [{100*lo:+5.2f}, {100*hi:+5.2f}], p={pval:.4g}")

    print("\n=== TRAINING COMPUTE LEDGER ===")
    for rn in sorted(os.listdir(RUNS)):
        lp = os.path.join(RUNS, rn, "train_log.jsonl")
        if not os.path.exists(lp):
            continue
        rows = [json.loads(l) for l in open(lp) if l.strip()]
        step_rows = [r for r in rows if r["step"] > 0]
        if not step_rows:
            continue
        last = step_rows[-1]
        tot_s = sum(r.get("step_seconds", 0) for r in step_rows)
        devs = [(r["step"], round(100 * r["dev_acc"], 1)) for r in rows if "dev_acc" in r]
        print(f"{rn:24s} | steps={last['step']:3d} | gen={last['gen_tokens']/1e6:5.2f}M | pre={last['prefill_tokens']/1e6:5.2f}M | bwd={last['bwd_tokens']/1e6:5.2f}M | GPU-h={tot_s/3600:4.2f} | devs={devs}")


if __name__ == "__main__":
    main()
