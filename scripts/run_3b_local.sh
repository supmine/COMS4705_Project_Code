#!/usr/bin/env bash
# Bulletproof one-click local runner for Qwen2.5-3B-Instruct Single vs. Multi-Agent GRPO on MATH.
# - Acquires H100 / A100 / G4 (never L4); reuses existing 'nlp_3b_local' session if alive.
# - ALL long-running remote stages (setup+probe, S2 train+eval, M1 train+eval) run detached
#   with nohup + HTTPS polling — 100% immune to Colab Jupyter WebSocket disconnects!
# - Auto-probes & verifies vLLM + PyTorch bf16 on the live GPU (automatically selects
#   TRITON_ATTN on Blackwell/G4 sm_120 to avoid _vllm_fa2_C PTX toolchain mismatch).
# - Keeps GPU alive on error so you can resume immediately; stops GPU automatically once ALL done.
#
# Run from your macOS Terminal:
#   bash "/Users/andyge/Desktop/COMS4705W Natural Language Processing/COMS4705_Project_Code/scripts/run_3b_local.sh"

set -euo pipefail

# Prevent macOS idle sleep while waiting for GPU / sending Colab heartbeats
if [ "$(uname -s)" = "Darwin" ] && [ "${COMS4705_CAFFEINATED:-0}" != "1" ] && command -v caffeinate >/dev/null 2>&1; then
  exec env COMS4705_CAFFEINATED=1 caffeinate -i bash "$0" "$@"
fi

REPO_DIR="/Users/andyge/Desktop/COMS4705W Natural Language Processing/COMS4705_Project_Code"
RESULTS_DIR="$REPO_DIR/results"
CFG="/tmp/colab_3b_local.json"
SESSION="nlp_3b_local"
TAR_LOCAL="/tmp/coms4705_repo_3b.tar.gz"
ALLOCATED=0
ALL_DONE=0

mkdir -p "$RESULTS_DIR"

on_exit() {
  if [ "$ALL_DONE" -eq 1 ]; then
    echo ""
    echo "[cleanup] All 3B experiments succeeded! Stopping Colab session '$SESSION'..."
    colab --config "$CFG" stop -s "$SESSION" || true
  elif [ "$ALLOCATED" -eq 1 ]; then
    echo ""
    echo "[keep-alive] Script exited early — KEEPING GPU session '$SESSION' alive!"
    echo "             Re-run this script to resume, or stop manually with:"
    echo "             colab --config $CFG stop -s $SESSION"
  fi
}
trap on_exit EXIT

print_failure_summary() {
  local log_path="$1"
  echo "  [ERROR] Root-cause error lines in $log_path:"
  python3 - "$log_path" <<'PY' || true
import sys
lines = open(sys.argv[1], errors="replace").read().splitlines()
hits = [
    (i + 1, ln) for i, ln in enumerate(lines)
    if any(k in ln for k in ("CUDA error:", "RuntimeError:", "ValueError:", "TypeError:",
                             "ImportError:", "OutOfMemoryError", "FATAL:", "AssertionError:"))
]
for idx, ln in hits[:12]:
    print(f"    L{idx}: {ln}")
PY
  echo "  [ERROR] Last 25 lines of $log_path:"
  tail -n 25 "$log_path" | sed 's/^/    /' || true
}

wait_for_remote_job() {
  local tag="$1"
  local interval="${2:-60}"
  local done_file="/content/${tag}.done"
  local fail_file="/content/${tag}.fail"
  local log_file="/content/${tag}.log"
  local misses=0
  local ticks=$(( (interval + 4) / 5 ))
  [ "$ticks" -lt 1 ] && ticks=1
  echo "  [watch] Monitoring remote job '$tag' (${interval}s kernel keepalive + HTTPS log polling)..."
  while true; do
    if colab --config "$CFG" download -s "$SESSION" "$log_file" "/tmp/${tag}.log" >/dev/null 2>&1; then
      misses=0
      echo "  [$(date '+%H:%M:%S')] Last 3 lines of ${tag}.log:"
      tail -n 3 "/tmp/${tag}.log" | sed 's/^/    /'
    else
      misses=$((misses + 1))
      if [ "$misses" -ge 4 ]; then
        if ! colab --config "$CFG" status -s "$SESSION" 2>&1 | grep -q "\[$SESSION\]"; then
          echo "  [ERROR] Colab session '$SESSION' is no longer running!"
          ALLOCATED=0
          return 1
        fi
        misses=0
      fi
    fi
    if colab --config "$CFG" download -s "$SESSION" "$done_file" "/tmp/${tag}.done" >/dev/null 2>&1; then
      echo "  [OK] Remote job '$tag' finished cleanly!"
      return 0
    fi
    if colab --config "$CFG" download -s "$SESSION" "$fail_file" "/tmp/${tag}.fail" >/dev/null 2>&1; then
      colab --config "$CFG" download -s "$SESSION" "$log_file" "/tmp/${tag}.log" >/dev/null 2>&1 || true
      echo "  [ERROR] Remote job '$tag' FAILED! Full log saved at /tmp/${tag}.log"
      print_failure_summary "/tmp/${tag}.log"
      return 1
    fi
    # Keep the Colab Jupyter kernel actively busy (resets Colab's ~20-min idle-kernel reaper)
    # while checking for .done/.fail every 5s. Wrapped with a hard OS-level timeout so a
    # half-open WebSocket can NEVER hang the polling loop.
    local t0 t1 elapsed rem
    t0=$(date +%s)
    python3 - "$CFG" "$SESSION" "$ticks" "$done_file" "$fail_file" "$((interval + 25))" <<'PYWRAP' >/dev/null 2>&1 || true
import subprocess, sys
cfg, session, ticks, done_f, fail_f, hard_to = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6])
code = (
    "import os, time\n"
    f"for _ in range({ticks}):\n"
    f"    if os.path.exists({done_f!r}) or os.path.exists({fail_f!r}):\n"
    "        break\n"
    "    print('.', end='', flush=True)\n"
    "    time.sleep(5)\n"
    "print('ok', flush=True)\n"
)
try:
    subprocess.run(
        ["colab", "--config", cfg, "exec", "-s", session, "--timeout", "30"],
        input=code, text=True, timeout=hard_to,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
except subprocess.TimeoutExpired:
    pass
PYWRAP
    t1=$(date +%s)
    elapsed=$((t1 - t0))
    if [ "$elapsed" -lt "$interval" ]; then
      # If heartbeat returned early due to .done/.fail, check immediately; if due to quick WS error, sleep remainder
      if ! colab --config "$CFG" download -s "$SESSION" "$done_file" "/tmp/${tag}.done" >/dev/null 2>&1 \
         && ! colab --config "$CFG" download -s "$SESSION" "$fail_file" "/tmp/${tag}.fail" >/dev/null 2>&1; then
        rem=$((interval - elapsed))
        [ "$rem" -gt 0 ] && sleep "$rem"
      fi
    fi
  done
}

echo "=== Step 1: Packaging repo ==="
tar czf "$TAR_LOCAL" -C "$REPO_DIR" \
  --exclude='.git' --exclude='outputs' --exclude='runs' --exclude='results' --exclude='__pycache__' .

echo "=== Step 2: Checking existing session or acquiring H100 / A100 / G4 ==="
if colab --config "$CFG" status -s "$SESSION" 2>&1 | grep -q "\[$SESSION\]"; then
  echo "  [OK] Reusing already-running session '$SESSION'!"
  ALLOCATED=1
else
  ROUND=1
  while [ "$ALLOCATED" -eq 0 ]; do
    echo "[Round $ROUND] $(date '+%Y-%m-%d %H:%M:%S') — trying H100 -> A100 -> G4..."
    for GPU in H100 A100 G4; do
      echo "  -> Requesting $GPU..."
      if python3 -c "
import subprocess, sys
try:
    p = subprocess.run(['colab', '--config', '$CFG', 'new', '-s', '$SESSION', '--gpu', '$GPU'], timeout=35)
    sys.exit(p.returncode)
except subprocess.TimeoutExpired:
    sys.exit(124)
"; then
        echo "  [OK] Acquired $GPU!"
        ALLOCATED=1
        break
      else
        echo "  [--] $GPU unavailable (503 / timeout)."
      fi
    done
    if [ "$ALLOCATED" -eq 0 ]; then
      echo "  No high-end GPU available yet. Sleeping 10 minutes before round $((ROUND + 1))..."
      ROUND=$((ROUND + 1))
      sleep 600
    fi
  done
fi

echo "=== Step 3: Uploading repo, installing deps & verifying GPU/vLLM backend ==="
colab --config "$CFG" upload -s "$SESSION" "$TAR_LOCAL" /content/repo.tar.gz

cat <<'PYEOF' > /tmp/launch_3b_setup.py
import subprocess

script = r"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/project
tar xzf /content/repo.tar.gz -C /content/project
cd /content/project
if python3 -c "import torch, vllm, peft, math_verify" 2>/dev/null; then
  echo "[OK] Dependencies already installed."
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  bash /content/project/scripts/colab_setup.sh
fi
if [ -f /content/vllm_env.sh ]; then
  echo "[OK] Reusing verified /content/vllm_env.sh:"
  cat /content/vllm_env.sh
else
  python3 /content/project/scripts/probe_vllm_env.py --model Qwen/Qwen2.5-3B-Instruct --out /content/vllm_env.sh --project_dir /content/project
fi
touch /content/job_setup.done
"""
open("/content/run_setup.sh", "w").write(script)
subprocess.run(
    ["bash", "-c", "rm -f /content/job_setup.done /content/job_setup.fail && "
                   "nohup bash -c 'bash /content/run_setup.sh || touch /content/job_setup.fail' "
                   "> /content/job_setup.log 2>&1 < /dev/null &"],
    check=True,
)
print("[OK] Launched detached job_setup (install + vLLM/PyTorch GPU verification)", flush=True)
PYEOF
colab --config "$CFG" exec -s "$SESSION" -f /tmp/launch_3b_setup.py --timeout 60
wait_for_remote_job "job_setup" 15

if [ ! -f "$RESULTS_DIR/math3b_s2_bundle.tar.gz" ]; then
  echo "=== Step 4: Launching detached 3B Single-Agent GRPO (G=16, 60 steps) ==="
  cat <<'PYEOF' > /tmp/launch_3b_s2.py
import subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
gpu_name, vram_mb = [x.strip() for x in out.rsplit(",", 1)]
vram_gb = float(vram_mb) / 1024.0
if vram_gb >= 70:
    gpu_util, mb_tok, max_len, mb_sz = 0.45, 8192, 4096, ""
elif vram_gb >= 35:
    gpu_util, mb_tok, max_len, mb_sz = 0.36, 3072, 4096, ""
else:
    gpu_util, mb_tok, max_len, mb_sz = 0.45, 2048, 3072, "--micro_batch_size 1"

script = f"""#!/usr/bin/env bash
set -euo pipefail
source /content/vllm_env.sh
cd /content/project
MODEL="Qwen/Qwen2.5-3B-Instruct"
echo "[GPU] {gpu_name} ({vram_gb:.1f} GB) | util={gpu_util} mb_tok={mb_tok} max_len={max_len} {mb_sz}"
echo "[ENV] VLLM_ATTN_BACKEND=${{VLLM_ATTN_BACKEND:-default}} VLLM_ENFORCE_EAGER=${{VLLM_ENFORCE_EAGER:-0}}"

if [ ! -f /content/math3b_s2_bundle.tar.gz ]; then
  python3 -m train.run_train train/configs/math3b_single_tok_g.yaml \\
    --max_steps 60 {mb_sz} --set max_new_tokens=1024 --set max_model_len={max_len} \\
    --set gpu_memory_utilization={gpu_util} --set micro_batch_tokens={mb_tok} \\
    --set eval_every=20 --set save_every=30 --set eval_dev_size=200

  CKPT=runs/math3b_single_tok_g/checkpoints/best/solver
  [ -d "$CKPT" ] || CKPT=runs/math3b_single_tok_g/checkpoints/step_60/solver

  python3 -m eval.run_eval_full --mode single --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$CKPT" --system grpo_3b_tok_g --group single_agent --run_id s2_math3b_test
  python3 -m eval.run_eval_full --mode revise --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$CKPT" --solver_predictions outputs/s2_math3b_test/predictions.jsonl --system grpo_3b_tok_g_selfrev --group single_agent --run_id s2_math3b_test_selfrev
  python3 -m eval.run_eval_full --mode single --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$CKPT" --sc_n 8 --system grpo_3b_tok_g_sc --group single_agent --run_id s2_math3b_test_sc8

  tar czf /content/math3b_s2_bundle.tar.gz \\
    runs/math3b_single_tok_g/config.json runs/math3b_single_tok_g/train_log.jsonl runs/math3b_single_tok_g/best_dev.json \\
    outputs/s2_math3b_test outputs/s2_math3b_test_selfrev outputs/s2_math3b_test_sc8
fi
touch /content/job_s2.done
"""
open("/content/run_s2.sh", "w").write(script)
subprocess.run(
    ["bash", "-c", "rm -f /content/job_s2.done /content/job_s2.fail && "
                   "nohup bash -c 'bash /content/run_s2.sh || touch /content/job_s2.fail' "
                   "> /content/job_s2.log 2>&1 < /dev/null &"],
    check=True,
)
print("[OK] Launched detached job_s2", flush=True)
PYEOF
  colab --config "$CFG" exec -s "$SESSION" -f /tmp/launch_3b_s2.py --timeout 60
  wait_for_remote_job "job_s2" 60

  echo "=== Downloading 3B Single-Agent results ==="
  colab --config "$CFG" download -s "$SESSION" /content/math3b_s2_bundle.tar.gz "$RESULTS_DIR/math3b_s2_bundle.tar.gz"
  tar xzf "$RESULTS_DIR/math3b_s2_bundle.tar.gz" -C "$RESULTS_DIR"
  echo "[OK] Saved 3B Single-Agent results to $RESULTS_DIR"
else
  echo "=== Step 4 already complete, skipping ==="
fi

if [ ! -f "$RESULTS_DIR/math3b_m1_bundle.tar.gz" ]; then
  echo "=== Step 5: Launching detached 3B Multi-Agent GRPO (G=8, 60 steps) ==="
  cat <<'PYEOF' > /tmp/launch_3b_m1.py
import subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
gpu_name, vram_mb = [x.strip() for x in out.rsplit(",", 1)]
vram_gb = float(vram_mb) / 1024.0
if vram_gb >= 70:
    gpu_util, mb_tok, max_len, mb_sz = 0.45, 8192, 4096, ""
elif vram_gb >= 35:
    gpu_util, mb_tok, max_len, mb_sz = 0.36, 3072, 4096, ""
else:
    gpu_util, mb_tok, max_len, mb_sz = 0.45, 2048, 3072, "--micro_batch_size 1"

script = f"""#!/usr/bin/env bash
set -euo pipefail
source /content/vllm_env.sh
cd /content/project
MODEL="Qwen/Qwen2.5-3B-Instruct"
echo "[GPU] {gpu_name} ({vram_gb:.1f} GB) | util={gpu_util} mb_tok={mb_tok} max_len={max_len} {mb_sz}"
echo "[ENV] VLLM_ATTN_BACKEND=${{VLLM_ATTN_BACKEND:-default}} VLLM_ENFORCE_EAGER=${{VLLM_ENFORCE_EAGER:-0}}"

if [ ! -f /content/math3b_m1_bundle.tar.gz ]; then
  # Also evaluate trained S2 step_60 checkpoint (since best_dev was step_0 on 3B S2)
  if [ -d runs/math3b_single_tok_g/checkpoints/step_60/solver ] && [ ! -f outputs/s2_math3b_step60_test/config.json ]; then
    S2_60=runs/math3b_single_tok_g/checkpoints/step_60/solver
    python3 -m eval.run_eval_full --mode single --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$S2_60" --system grpo_3b_tok_g_step60 --group single_agent --run_id s2_math3b_step60_test
    python3 -m eval.run_eval_full --mode revise --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$S2_60" --solver_predictions outputs/s2_math3b_step60_test/predictions.jsonl --system grpo_3b_tok_g_step60_selfrev --group single_agent --run_id s2_math3b_step60_test_selfrev
    python3 -m eval.run_eval_full --mode single --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$S2_60" --sc_n 8 --system grpo_3b_tok_g_step60_sc --group single_agent --run_id s2_math3b_step60_test_sc8
  fi

  python3 -m train.run_train train/configs/math3b_multi.yaml \\
    --max_steps 60 {mb_sz} --set max_new_tokens=1024 --set max_model_len={max_len} \\
    --set gpu_memory_utilization={gpu_util} --set micro_batch_tokens={mb_tok} \\
    --set eval_every=20 --set save_every=30 --set eval_dev_size=200

  # Pick best trained checkpoint (step > 0); never evaluate untrained step_0
  CKPT=$(python3 -c '
import json, os
p = "runs/math3b_multi/best_dev.json"
d = json.load(open(p)) if os.path.exists(p) else {{}}
if d.get("step", 0) > 0 and os.path.isdir("runs/math3b_multi/checkpoints/best/solver"):
    print("runs/math3b_multi/checkpoints/best")
else:
    print("runs/math3b_multi/checkpoints/step_60")
')
  echo "[M1] Evaluating checkpoint: $CKPT"

  python3 -m eval.run_eval_full --mode multi --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$CKPT/solver" --reviser_adapter "$CKPT/reviser" --system multi_3b_grpo --group multi_agent --run_id m1_math3b_test
  python3 -m eval.run_eval_full --mode single --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$CKPT/solver" --system multi_3b_solver_only --group multi_agent --run_id m1_math3b_test_solver_only
  python3 -m eval.run_eval_full --mode multi --model "$MODEL" --dataset math --split test --stratified_per_level 200 --solver_adapter "$CKPT/solver" --reviser_adapter "$CKPT/reviser" --sc_n 4 --system multi_3b_grpo_sc --group multi_agent --run_id m1_math3b_test_sc4

  EXTRA_S2=""
  [ -d outputs/s2_math3b_step60_test ] && EXTRA_S2="outputs/s2_math3b_step60_test outputs/s2_math3b_step60_test_selfrev outputs/s2_math3b_step60_test_sc8"

  tar czf /content/math3b_m1_bundle.tar.gz \\
    runs/math3b_multi/config.json runs/math3b_multi/train_log.jsonl runs/math3b_multi/best_dev.json \\
    outputs/m1_math3b_test outputs/m1_math3b_test_solver_only outputs/m1_math3b_test_sc4 $EXTRA_S2
fi
touch /content/job_m1.done
"""
open("/content/run_m1.sh", "w").write(script)
subprocess.run(
    ["bash", "-c", "rm -f /content/job_m1.done /content/job_m1.fail && "
                   "nohup bash -c 'bash /content/run_m1.sh || touch /content/job_m1.fail' "
                   "> /content/job_m1.log 2>&1 < /dev/null &"],
    check=True,
)
print("[OK] Launched detached job_m1", flush=True)
PYEOF
  colab --config "$CFG" exec -s "$SESSION" -f /tmp/launch_3b_m1.py --timeout 60
  wait_for_remote_job "job_m1" 60

  echo "=== Downloading 3B Multi-Agent results ==="
  colab --config "$CFG" download -s "$SESSION" /content/math3b_m1_bundle.tar.gz "$RESULTS_DIR/math3b_m1_bundle.tar.gz"
  tar xzf "$RESULTS_DIR/math3b_m1_bundle.tar.gz" -C "$RESULTS_DIR"
  echo "[OK] Saved 3B Multi-Agent results to $RESULTS_DIR"
else
  echo "=== Step 5 already complete, skipping ==="
fi

ALL_DONE=1
echo "=== ALL 3B RL EXPERIMENTS COMPLETE! ==="
