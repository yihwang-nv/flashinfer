"""Shared fixtures for CPU-only GEMM code generation checks."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def sm100_codegen(tmp_path, monkeypatch):
    from flashinfer.jit.gemm import core

    monkeypatch.setenv("FLASHINFER_GEMM_JIT_GRANULARITY", "fine")
    monkeypatch.setattr(core.jit_env, "get_aot_artifacts", lambda name: ())
    monkeypatch.setattr(core.jit_env, "FLASHINFER_GEN_SRC_DIR", tmp_path)
    monkeypatch.setattr(
        core.jit_env,
        "FLASHINFER_CSRC_DIR",
        Path(__file__).resolve().parents[3] / "csrc",
    )
    monkeypatch.setattr(
        core.current_compilation_context, "get_nvcc_flags_list", lambda **kwargs: []
    )
    # Keep temporary source paths out of the process-wide JIT registry.
    monkeypatch.setattr(
        core,
        "gen_jit_spec",
        lambda name, sources, **kwargs: SimpleNamespace(
            name=name, sources=sources, **kwargs
        ),
    )
