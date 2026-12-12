"""Unit tests for common.vllm_compat."""
import os

from common import vllm_compat


def test_extra_llm_kwargs_empty_by_default(monkeypatch):
    for k in ("VLLM_ATTN_BACKEND", "VLLM_ENFORCE_EAGER",
              "VLLM_DISABLE_FLASHINFER_AUTOTUNE", "VLLM_ATTENTION_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(vllm_compat, "_engine_arg_names", lambda: {"attention_backend", "attention_config"})
    assert vllm_compat.extra_llm_kwargs() == {}


def test_extra_llm_kwargs_attention_backend(monkeypatch):
    monkeypatch.setenv("VLLM_ATTN_BACKEND", "TRITON_ATTN")
    monkeypatch.setenv("VLLM_ENFORCE_EAGER", "1")
    monkeypatch.setenv("VLLM_DISABLE_FLASHINFER_AUTOTUNE", "1")
    monkeypatch.setattr(
        vllm_compat,
        "_engine_arg_names",
        lambda: {"attention_backend", "attention_config", "kernel_config"},
    )
    kw = vllm_compat.extra_llm_kwargs()
    assert kw["attention_backend"] == "TRITON_ATTN"
    assert kw["enforce_eager"] is True
    assert kw["kernel_config"] == {"enable_flashinfer_autotune": False}


def test_extra_llm_kwargs_attention_config_only(monkeypatch):
    monkeypatch.setenv("VLLM_ATTN_BACKEND", "TRITON_ATTN")
    monkeypatch.delenv("VLLM_ENFORCE_EAGER", raising=False)
    monkeypatch.delenv("VLLM_DISABLE_FLASHINFER_AUTOTUNE", raising=False)
    monkeypatch.setattr(vllm_compat, "_engine_arg_names", lambda: {"attention_config"})
    kw = vllm_compat.extra_llm_kwargs()
    assert kw == {"attention_config": {"backend": "TRITON_ATTN"}}


def test_extra_llm_kwargs_legacy_env_fallback(monkeypatch):
    monkeypatch.setenv("VLLM_ATTN_BACKEND", "TRITON_ATTN")
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    monkeypatch.setattr(vllm_compat, "_engine_arg_names", lambda: set())
    kw = vllm_compat.extra_llm_kwargs()
    assert kw == {}
    assert os.environ["VLLM_ATTENTION_BACKEND"] == "TRITON_ATTN"
