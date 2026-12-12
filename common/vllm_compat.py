"""vLLM initialization compatibility helpers (e.g., Blackwell/sm_120 backend overrides).

Controlled via environment variables so training/eval configs stay clean and portable:
  - VLLM_ATTN_BACKEND: e.g. 'TRITON_ATTN', 'FLASHINFER', 'FLEX_ATTENTION', 'FLASH_ATTN'
  - VLLM_ENFORCE_EAGER: '1' / 'true' to set enforce_eager=True
  - VLLM_DISABLE_FLASHINFER_AUTOTUNE: '1' / 'true' to disable FlashInfer kernel autotune
"""
import inspect
import os


def _engine_arg_names():
    names = set()
    try:
        from vllm.engine.arg_utils import EngineArgs
        names.update(inspect.signature(EngineArgs.__init__).parameters)
    except Exception:
        pass
    try:
        from vllm import LLM
        names.update(inspect.signature(LLM.__init__).parameters)
    except Exception:
        pass
    return names


def _make_attention_config(backend):
    try:
        from vllm.config import AttentionConfig
        val = backend
        for mod_path in (
            "vllm.v1.attention.backends.registry",
            "vllm.attention.backends.registry",
        ):
            try:
                mod = __import__(mod_path, fromlist=["AttentionBackendEnum"])
                enum_cls = getattr(mod, "AttentionBackendEnum", None)
                if enum_cls is not None and hasattr(enum_cls, backend):
                    val = getattr(enum_cls, backend)
                    break
            except Exception:
                continue
        return AttentionConfig(backend=val)
    except Exception:
        return {"backend": backend}


def _make_kernel_config_no_fi_autotune():
    try:
        from vllm.config import KernelConfig
        return KernelConfig(enable_flashinfer_autotune=False)
    except Exception:
        return {"enable_flashinfer_autotune": False}


def extra_llm_kwargs():
    """Build version-safe extra kwargs for `vllm.LLM(...)` from environment variables."""
    kw = {}
    accepted = _engine_arg_names()

    if os.environ.get("VLLM_ENFORCE_EAGER", "").strip().lower() in ("1", "true", "yes"):
        kw["enforce_eager"] = True

    if os.environ.get("VLLM_DISABLE_FLASHINFER_AUTOTUNE", "").strip().lower() in ("1", "true", "yes"):
        if "kernel_config" in accepted:
            kw["kernel_config"] = _make_kernel_config_no_fi_autotune()

    backend = os.environ.get("VLLM_ATTN_BACKEND", "").strip()
    if backend:
        if "attention_backend" in accepted:
            kw["attention_backend"] = backend
        elif "attention_config" in accepted:
            kw["attention_config"] = _make_attention_config(backend)
        else:
            os.environ["VLLM_ATTENTION_BACKEND"] = backend

    return kw
