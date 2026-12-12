"""Probe and auto-configure a verified vLLM + PyTorch environment on the current GPU.

On Colab G4 (NVIDIA RTX PRO 6000 Blackwell, sm_120), recent PyPI vLLM wheels built
against CUDA 13.0 can fail in `_vllm_fa2_C.varlen_fwd` with
`cudaErrorUnsupportedPtxVersion` when Colab's host driver rejects CUDA 13.0 PTX.
Switching the attention backend to `TRITON_ATTN` (or falling back to a driver-matched
vLLM CUDA wheel if needed) resolves this cleanly.

Writes verified `export ...` lines to `/content/vllm_env.sh` (or `--out`).
"""
import argparse
import os
import re
import subprocess
import sys

MODEL_DEFAULT = "Qwen/Qwen2.5-3B-Instruct"

CHILD_TEST = r"""
import os, sys, torch
from vllm import LLM, SamplingParams
from common.vllm_compat import extra_llm_kwargs

model_name = sys.argv[1]
gpu_util = float(sys.argv[2])
max_len = int(sys.argv[3])

extra = extra_llm_kwargs()
print(f"[probe-child] env: VLLM_ATTN_BACKEND={os.environ.get('VLLM_ATTN_BACKEND', '')!r} "
      f"VLLM_ENFORCE_EAGER={os.environ.get('VLLM_ENFORCE_EAGER', '')!r} "
      f"VLLM_DISABLE_FLASHINFER_AUTOTUNE={os.environ.get('VLLM_DISABLE_FLASHINFER_AUTOTUNE', '')!r} "
      f"extra_kwargs={extra}", flush=True)

llm = LLM(
    model=model_name,
    dtype="bfloat16",
    seed=0,
    enable_lora=True,
    max_lora_rank=16,
    max_loras=2,
    gpu_memory_utilization=gpu_util,
    max_model_len=max_len,
    enable_prefix_caching=True,
    **extra,
)
outs = llm.generate(
    ["What is 2 + 2? Answer with just the number."],
    SamplingParams(temperature=0.0, max_tokens=16),
    use_tqdm=False,
)
txt = outs[0].outputs[0].text.strip()
print(f"[probe-child] generated: {txt!r}", flush=True)
assert len(txt) > 0, "Empty generation from vLLM"
"""


def get_driver_cuda():
    """Return (driver_ver, cuda_ver_str) parsed from nvidia-smi, or (None, None)."""
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
        m_drv = re.search(r"Driver Version:\s*([\d.]+)", out)
        m_cu = re.search(r"CUDA Version:\s*([\d.]+)", out)
        return (m_drv.group(1) if m_drv else None, m_cu.group(1) if m_cu else None)
    except Exception:
        return None, None


def verify_pytorch_cuda():
    """Verify PyTorch bf16 forward + backward works cleanly on CUDA."""
    import torch

    assert torch.cuda.is_available(), "CUDA not available!"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    drv, drv_cu = get_driver_cuda()
    print(f"[probe] GPU: {name} | sm_{cap[0]}{cap[1]} | {vram_gb:.1f} GB | "
          f"driver={drv} max_cuda={drv_cu} | torch={torch.__version__}", flush=True)

    # Tiny bf16 SDPA + linear forward/backward check (mirrors HF training path)
    x = torch.randn(2, 4, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
    y.sum().backward()
    torch.cuda.synchronize()
    del x, y
    torch.cuda.empty_cache()
    print("[probe] PyTorch bf16 SDPA forward+backward: OK", flush=True)
    return cap, vram_gb, drv_cu


def run_candidate(model_name, gpu_util, max_len, env_overrides, project_dir):
    env = os.environ.copy()
    for k in ("VLLM_ATTN_BACKEND", "VLLM_ENFORCE_EAGER",
              "VLLM_DISABLE_FLASHINFER_AUTOTUNE", "VLLM_ATTENTION_BACKEND"):
        env.pop(k, None)
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    env["PYTHONPATH"] = project_dir
    env.update(env_overrides)

    p = subprocess.run(
        [sys.executable, "-c", CHILD_TEST, model_name, str(gpu_util), str(max_len)],
        cwd=project_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    if p.returncode == 0:
        for line in p.stdout.splitlines():
            if "[probe-child]" in line or "attention |" in line or "Using " in line:
                print("  " + line, flush=True)
        return True, p.stdout
    # Extract the most informative error lines
    err_lines = [
        ln for ln in p.stdout.splitlines()
        if any(tok in ln for tok in ("RuntimeError:", "ValueError:", "TypeError:",
                                     "ImportError:", "CUDA error:", "Unsupported", "ERROR"))
    ]
    summary = "\n".join(err_lines[:8]) if err_lines else "\n".join(p.stdout.splitlines()[-15:])
    print(f"[probe] Candidate {env_overrides} FAILED (rc={p.returncode}):\n{summary}", flush=True)
    return False, p.stdout


def try_driver_matched_reinstall(drv_cu):
    """If driver max CUDA is 12.x while installed torch/vllm is 13.x, try cu129/cu128 vLLM wheels."""
    import torch

    torch_cu = torch.version.cuda or ""
    print(f"[probe] Checking CUDA wheel mismatch: driver_max={drv_cu}, torch_cuda={torch_cu}", flush=True)
    if not drv_cu or not drv_cu.startswith("12."):
        return False
    if not torch_cu.startswith("13."):
        return False

    try:
        import vllm
        vllm_ver = vllm.__version__
    except Exception:
        return False

    # Try cu129 (driver >= 12.9) then cu128
    variants = ["cu129", "cu128"] if float(drv_cu) >= 12.9 else ["cu128"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
    for var in variants:
        print(f"[probe] Attempting driver-matched reinstall: vllm=={vllm_ver} ({var})...", flush=True)
        cmd = [
            "uv", "pip", "install", "--system",
            "--reinstall-package", "vllm", "--reinstall-package", "torch",
            f"vllm=={vllm_ver}",
            "--extra-index-url", f"https://wheels.vllm.ai/{vllm_ver}/{var}",
            f"--torch-backend={var}",
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode == 0:
            print(f"[probe] Reinstalled vllm=={vllm_ver} for {var}!", flush=True)
            return True
        print(f"[probe] Reinstall for {var} failed (rc={p.returncode}):\n"
              + "\n".join(p.stdout.splitlines()[-10:]), flush=True)
    return False


def write_env_file(out_path, env_overrides):
    lines = [
        "# Auto-generated by scripts/probe_vllm_env.py (verified on this GPU)",
        "export VLLM_USE_FLASHINFER_SAMPLER=0",
    ]
    for k, v in sorted(env_overrides.items()):
        lines.append(f"export {k}={v}")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[probe] Wrote verified environment to {out_path}:\n" + "\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--out", default="/content/vllm_env.sh")
    ap.add_argument("--project_dir", default="/content/project")
    args = ap.parse_args()

    cap, vram_gb, drv_cu = verify_pytorch_cuda()
    gpu_util = 0.45 if vram_gb >= 70 else (0.36 if vram_gb >= 35 else 0.45)
    max_len = 4096 if vram_gb >= 35 else 3072

    if cap[0] >= 12:
        # Blackwell sm_120 (e.g., Colab G4 RTX PRO 6000): try TRITON_ATTN first to avoid _vllm_fa2_C PTX mismatch
        candidates = [
            {"VLLM_ATTN_BACKEND": "TRITON_ATTN"},
            {"VLLM_ATTN_BACKEND": "TRITON_ATTN", "VLLM_ENFORCE_EAGER": "1", "VLLM_DISABLE_FLASHINFER_AUTOTUNE": "1"},
            {"VLLM_ATTN_BACKEND": "FLEX_ATTENTION", "VLLM_DISABLE_FLASHINFER_AUTOTUNE": "1"},
            {"VLLM_ATTN_BACKEND": "FLASHINFER"},
            {},
        ]
    else:
        candidates = [
            {},
            {"VLLM_ATTN_BACKEND": "TRITON_ATTN"},
            {"VLLM_ATTN_BACKEND": "TRITON_ATTN", "VLLM_ENFORCE_EAGER": "1", "VLLM_DISABLE_FLASHINFER_AUTOTUNE": "1"},
        ]

    saw_ptx_error = False
    for cand in candidates:
        print(f"[probe] Testing vLLM candidate: {cand or {'default': 'FLASH_ATTN'}} ...", flush=True)
        ok, out = run_candidate(args.model, gpu_util, max_len, cand, args.project_dir)
        if ok:
            write_env_file(args.out, cand)
            return
        if "UnsupportedPtxVersion" in out or "unsupported toolchain" in out:
            saw_ptx_error = True

    if saw_ptx_error and try_driver_matched_reinstall(drv_cu):
        for cand in ({}, {"VLLM_ATTN_BACKEND": "TRITON_ATTN"},
                     {"VLLM_ATTN_BACKEND": "TRITON_ATTN", "VLLM_ENFORCE_EAGER": "1"}):
            print(f"[probe] Re-testing after driver-matched reinstall: {cand} ...", flush=True)
            ok, _ = run_candidate(args.model, gpu_util, max_len, cand, args.project_dir)
            if ok:
                write_env_file(args.out, cand)
                return

    raise SystemExit("[probe] FATAL: All vLLM backend candidates failed on this GPU.")


if __name__ == "__main__":
    main()
