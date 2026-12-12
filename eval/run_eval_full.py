"""Extended evaluation harness for COMS 4705 Final Project.

Supports:
  - Single-agent (frozen or trained LoRA): greedy (k=1), paired self-revision, and SC@k (exact subset average)
  - Multi-agent (separate solver & reviser LoRAs, n_rounds >= 1): greedy and joint SC@k
  - Paired solver reuse (--solver_predictions) to eliminate vLLM batching nondeterminism
  - Both GSM8K and MATH (levels 3-5) with identical prompts, grading, and cost accounting
"""
import argparse
import itertools
import json
import math
import os
import subprocess
from collections import Counter
from dataclasses import asdict

from common.answer import grade, normalize, normalize_math
from common.cost import Cost, Timer
from common.data import DATASET_INFO, get_records, level_counts
from common.prompts import render, reviser_messages, solver_messages
from eval.metrics import bootstrap_ci, flip_rates, level_summary

MAX_TOKENS = {"gsm8k": 512, "math": 1536}


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def vote_key(pred, dataset):
    if pred is None:
        return None
    return normalize(pred) if dataset == "gsm8k" else normalize_math(pred)


def vote_credit(sample_dicts, dataset):
    """Majority-vote credit in [0, 1] for a subset of samples on one problem.
    Tie-breaking: if m answers tie for highest count and c of those are correct, credit = c / m.
    """
    valid = [(vote_key(s["pred"], dataset), bool(s["correct"])) for s in sample_dicts if s["pred"] is not None]
    if not valid:
        return 0.0
    counts = Counter(k for k, _ in valid)
    top = max(counts.values())
    winners = [k for k, c in counts.items() if c == top]
    # A key's correctness: True if any sample with that key was graded correct
    key_correct = {}
    for k, ok in valid:
        key_correct[k] = key_correct.get(k, False) or ok
    return sum(1.0 for w in winners if key_correct[w]) / len(winners)


def exact_sc_curve(all_problem_samples, ks, dataset):
    """Exact subset-averaged SC@k and pass@k over N samples per problem."""
    out = {}
    N = len(all_problem_samples[0])
    for k in ks:
        if k > N:
            continue
        sc_scores = []
        pass_scores = []
        gen_toks = []
        for samples in all_problem_samples:
            combos = list(itertools.combinations(range(N), k))
            sc_scores.append(
                sum(vote_credit([samples[i] for i in idxs], dataset) for idxs in combos) / len(combos)
            )
            c = sum(1 for s in samples if s["correct"])
            p_k = 1.0 - (math.comb(N - c, k) / math.comb(N, k)) if N - c >= k else 1.0
            pass_scores.append(p_k)
            gen_toks.append(k * sum(s["total_gen_tokens"] for s in samples) / N)
        # Bootstrap CI over problems
        import random
        rng = random.Random(0)
        n_prob = len(sc_scores)
        boots = sorted(
            sum(sc_scores[rng.randrange(n_prob)] for _ in range(n_prob)) / n_prob
            for _ in range(1000)
        )
        out[str(k)] = {
            "k": k,
            "sc_acc": sum(sc_scores) / n_prob,
            "sc_ci_lo": boots[25],
            "sc_ci_hi": boots[975],
            "pass_acc": sum(pass_scores) / n_prob,
            "mean_gen_tokens": sum(gen_toks) / n_prob,
            "per_problem_sc": sc_scores,
        }
    return out


class MultiAdapterRunner:
    def __init__(self, model_name, solver_adapter=None, reviser_adapter=None,
                 max_lora_rank=64, dtype="bfloat16", gpu_memory_utilization=0.9,
                 max_model_len=6144, seed=0):
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        from common.vllm_compat import extra_llm_kwargs

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.max_model_len = max_model_len
        use_lora = bool(solver_adapter or reviser_adapter)
        kw = dict(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=2) if use_lora else {}
        kw.update(extra_llm_kwargs())
        self.llm = LLM(
            model=model_name,
            seed=seed,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            **kw,
        )
        self.loras = {}
        next_id = 1
        by_path = {}
        for role, path in (("solver", solver_adapter), ("reviser", reviser_adapter)):
            if path:
                if path not in by_path:
                    by_path[path] = LoRARequest(f"{role}_{next_id}", next_id, path)
                    next_id += 1
                self.loras[role] = by_path[path]

    def generate(self, messages_list, params, role="solver"):
        prompts = [render(self.tok, m) for m in messages_list]
        max_prompt = self.max_model_len - getattr(params, "max_tokens", 1024) - 16
        safe_prompts = []
        for p in prompts:
            ids = self.tok.encode(p, add_special_tokens=False)
            if len(ids) > max_prompt:
                p = self.tok.decode(ids[:max_prompt], skip_special_tokens=False)
            safe_prompts.append(p)
        return self.llm.generate(safe_prompts, params, lora_request=self.loras.get(role))


def make_turn(agent, out, k, gold, dataset):
    c = out.outputs[k]
    g = grade(c.text, gold, dataset=dataset)
    turn = {
        "agent": agent,
        "text": c.text,
        "pred": g["pred"],
        "method": g["method"],
        "correct": g["correct"],
        "finish_reason": c.finish_reason,
        "prefill_tokens": len(out.prompt_token_ids),
        "gen_tokens": len(c.token_ids),
    }
    if dataset == "math":
        turn.update(pred_raw=g["pred_raw"], decided_by=g["decided_by"])
    return turn


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["single", "revise", "multi"])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--solver_adapter", default=None)
    p.add_argument("--reviser_adapter", default=None,
                   help="Defaults to solver_adapter in revise mode if omitted")
    p.add_argument("--solver_predictions", default=None,
                   help="Optional JSONL of cached greedy solver outputs for paired revision")
    p.add_argument("--n_rounds", type=int, default=1)
    p.add_argument("--dataset", default="math", choices=sorted(MAX_TOKENS))
    p.add_argument("--levels", default="3,4,5")
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--stratified_per_level", type=int, default=None,
                   help="Deterministic stratified sample of K problems per MATH level (seed=0)")
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--max_model_len", type=int, default=6144)
    p.add_argument("--max_lora_rank", type=int, default=64)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sc_n", type=int, default=1, help="Number of sampled trajectories per problem (1=greedy)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--system", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--run_id", required=True)
    p.add_argument("--out_dir", default="outputs")
    args = p.parse_args(argv)
    args.levels = sorted(int(x) for x in str(args.levels).replace(" ", "").strip("[]").split(","))
    if args.max_tokens is None:
        args.max_tokens = MAX_TOKENS[args.dataset]
    if args.mode == "revise" and args.reviser_adapter is None:
        args.reviser_adapter = args.solver_adapter
    return args


def main(argv=None):
    from vllm import SamplingParams

    args = parse_args(argv)
    problems = get_records(args.dataset, args.split, tuple(args.levels))
    if args.stratified_per_level and args.dataset == "math":
        import random
        by_lvl = {}
        for pr in problems:
            by_lvl.setdefault(pr["level"], []).append(pr)
        rng = random.Random(0)
        sampled = []
        for lvl in sorted(by_lvl):
            pool = list(by_lvl[lvl])
            rng.shuffle(pool)
            sampled.extend(pool[:args.stratified_per_level])
        problems = sampled
    if args.limit:
        problems = problems[:args.limit]

    runner = MultiAdapterRunner(
        model_name=args.model,
        solver_adapter=args.solver_adapter,
        reviser_adapter=args.reviser_adapter,
        max_lora_rank=args.max_lora_rank,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        seed=args.seed,
    )

    cost = Cost()
    questions = [pr["question"] for pr in problems]
    run_dir = os.path.join(args.out_dir, args.run_id)
    os.makedirs(run_dir, exist_ok=True)

    if args.sc_n == 1:
        greedy = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        rows = [
            {
                "run_id": args.run_id,
                "system": args.system,
                "dataset": args.dataset,
                "qid": pr["qid"],
                "level": pr.get("level"),
                "subject": pr.get("subject"),
                "gold": normalize(pr["gold"]) if args.dataset == "gsm8k" else pr["gold"],
                "turns": [],
            }
            for pr in problems
        ]

        # Turn 0: solver (either cached or freshly generated)
        if args.solver_predictions:
            with open(args.solver_predictions) as f:
                cached = {r["qid"]: r for r in (json.loads(line) for line in f if line.strip())}
            prev_texts = []
            for row, pr in zip(rows, problems):
                c_turn = dict(cached[pr["qid"]]["turns"][0])
                row["turns"].append(c_turn)
                prev_texts.append(c_turn["text"])
        else:
            with Timer(cost, "gen_seconds"):
                s_outs = runner.generate([solver_messages(q) for q in questions], greedy, role="solver")
            prev_texts = []
            for row, pr, out in zip(rows, problems, s_outs):
                cost.add_vllm_output(out)
                row["turns"].append(make_turn("solver", out, 0, pr["gold"], args.dataset))
                prev_texts.append(out.outputs[0].text)

        if args.mode in ("revise", "multi"):
            roles = ["reviser"] + ["solver", "reviser"] * (args.n_rounds - 1)
            for role in roles:
                with Timer(cost, "gen_seconds"):
                    outs = runner.generate(
                        [reviser_messages(q, t) for q, t in zip(questions, prev_texts)],
                        greedy,
                        role=role,
                    )
                prev_texts = []
                for row, pr, out in zip(rows, problems, outs):
                    cost.add_vllm_output(out)
                    row["turns"].append(make_turn(role, out, 0, pr["gold"], args.dataset))
                    prev_texts.append(out.outputs[0].text)

        for row in rows:
            last = row["turns"][-1]
            row["final_pred"] = last["pred"]
            row["final_correct"] = last["correct"]
            row["total_gen_tokens"] = sum(t["gen_tokens"] for t in row["turns"])
            row["total_prefill_tokens"] = sum(t["prefill_tokens"] for t in row["turns"])

        with open(os.path.join(run_dir, "predictions.jsonl"), "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        acc = sum(r["final_correct"] for r in rows) / len(rows)
        lo, hi = bootstrap_ci(rows)
        meta = {
            **vars(args),
            **DATASET_INFO[args.dataset],
            "git_commit": git_commit(),
            "n": len(rows),
            "accuracy": acc,
            "ci_lo": lo,
            "ci_hi": hi,
            "mean_gen_tokens": sum(r["total_gen_tokens"] for r in rows) / len(rows),
            "flips": flip_rates(rows),
            "levels": level_summary(rows),
            "cost": asdict(cost),
        }
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"{args.run_id}: acc={acc:.4f} [{lo:.4f}, {hi:.4f}] tok={meta['mean_gen_tokens']:.1f} (n={len(rows)})")
    else:
        # Self-Consistency mode: sample sc_n independent trajectories per problem
        sp_n = SamplingParams(
            n=args.sc_n, temperature=args.temperature, top_p=args.top_p,
            max_tokens=args.max_tokens, seed=args.seed * 1009 + 17
        )
        sp_1 = SamplingParams(
            n=1, temperature=args.temperature, top_p=args.top_p,
            max_tokens=args.max_tokens, seed=args.seed * 1009 + 31
        )
        with Timer(cost, "gen_seconds"):
            s_outs = runner.generate([solver_messages(q) for q in questions], sp_n, role="solver")

        all_samples = []
        for pr, out in zip(problems, s_outs):
            cost.add_vllm_output(out)
            samples = []
            for k in range(args.sc_n):
                t = make_turn("solver", out, k, pr["gold"], args.dataset)
                samples.append({"turns": [t]})
            all_samples.append(samples)

        if args.mode in ("revise", "multi"):
            roles = ["reviser"] + ["solver", "reviser"] * (args.n_rounds - 1)
            for role in roles:
                flat_msgs = []
                flat_refs = []
                for pr, samples in zip(problems, all_samples):
                    for s in samples:
                        flat_msgs.append(reviser_messages(pr["question"], s["turns"][-1]["text"]))
                        flat_refs.append((pr, s))
                with Timer(cost, "gen_seconds"):
                    r_outs = runner.generate(flat_msgs, sp_1, role=role)
                for (pr, s), out in zip(flat_refs, r_outs):
                    cost.add_vllm_output(out)
                    s["turns"].append(make_turn(role, out, 0, pr["gold"], args.dataset))

        # Finalize per-sample fields
        for samples in all_samples:
            for s in samples:
                last = s["turns"][-1]
                s["pred"] = last["pred"]
                s["correct"] = last["correct"]
                s["total_gen_tokens"] = sum(t["gen_tokens"] for t in s["turns"])
                s["total_prefill_tokens"] = sum(t["prefill_tokens"] for t in s["turns"])

        ks = [k for k in (1, 2, 3, 4, 8) if k <= args.sc_n]
        curve = exact_sc_curve(all_samples, ks, args.dataset)

        # Save lightweight samples JSONL + SC summary
        with open(os.path.join(run_dir, "sc_samples.jsonl"), "w") as f:
            for pr, samples in zip(problems, all_samples):
                f.write(json.dumps({
                    "qid": pr["qid"],
                    "level": pr.get("level"),
                    "subject": pr.get("subject"),
                    "gold": normalize(pr["gold"]) if args.dataset == "gsm8k" else pr["gold"],
                    "samples": [
                        {
                            "pred": s["pred"],
                            "correct": s["correct"],
                            "total_gen_tokens": s["total_gen_tokens"],
                            "turns": [
                                {k: v for k, v in t.items() if k != "text"} for t in s["turns"]
                            ],
                        }
                        for s in samples
                    ],
                }) + "\n")

        # Save curve summary (without per_problem arrays in config.json, full in sc_summary.json)
        with open(os.path.join(run_dir, "sc_summary.json"), "w") as f:
            json.dump(curve, f, indent=2)

        compact_curve = {
            k: {kk: vv for kk, vv in v.items() if kk != "per_problem_sc"}
            for k, v in curve.items()
        }
        meta = {
            **vars(args),
            **DATASET_INFO[args.dataset],
            "git_commit": git_commit(),
            "n": len(problems),
            "sc_curve": compact_curve,
            "cost": asdict(cost),
        }
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(meta, f, indent=2)
        for k, v in compact_curve.items():
            print(f"{args.run_id} SC@{k}: acc={v['sc_acc']:.4f} [{v['sc_ci_lo']:.4f}, {v['sc_ci_hi']:.4f}] "
                  f"pass@{k}={v['pass_acc']:.4f} tok={v['mean_gen_tokens']:.1f}")


if __name__ == "__main__":
    main()
