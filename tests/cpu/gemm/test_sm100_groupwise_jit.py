"""Check SM100 per-operation dispatch without compiling CUDA."""

import functools
from unittest.mock import Mock

import pytest

from flashinfer.gemm import gemm_base
from flashinfer.jit.gemm import core

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("sm100_codegen")]

_OPS = {
    "gemm_fp8_nt_groupwise": ("gemm_groupwise", "gemm_sm100_binding.cu", None),
    "group_gemm_fp8_nt_groupwise": (
        "group_gemm_fp8_groupwise",
        "group_gemm_sm100_binding.cu",
        "FP8",
    ),
    "group_gemm_mxfp4_nt_groupwise": (
        "group_gemm_mxfp4_groupwise",
        "group_gemm_sm100_binding.cu",
        "MXFP4",
    ),
}


@pytest.mark.parametrize("op", _OPS)
def test_requested_operation_only(op):
    prefix, binding, guard = _OPS[op]
    spec = core.gen_gemm_sm100_module(op)
    assert spec.name == f"gemm_sm100_{op}"
    names = {p.name for p in spec.sources}
    assert len(names) == len(spec.sources)
    assert binding in names
    assert f"{prefix}_sm100.cu" in names
    assert all(name.startswith(prefix + "_") for name in names - {binding})
    guards = {flag for flag in spec.extra_cuda_cflags if flag.endswith("_ONLY")}
    assert guards == (
        {f"-DFLASHINFER_SM100_GROUP_GEMM_{guard}_ONLY"} if guard else set()
    )


@pytest.mark.parametrize("aot", [True, False])
def test_full_and_aot_share_module(monkeypatch, aot):
    if aot:
        monkeypatch.setattr(
            core.jit_env,
            "get_aot_artifacts",
            lambda name: (object(),) if name == "gemm_sm100" else (),
        )
    else:
        monkeypatch.delenv("FLASHINFER_GEMM_JIT_GRANULARITY")
    full = core.gen_gemm_sm100_module()
    assert full.name == "gemm_sm100"
    assert len(full.sources) == 53
    for op in _OPS:
        assert core.gen_gemm_sm100_module(op) == full
    generate = Mock()
    monkeypatch.setattr(gemm_base, "gen_gemm_sm100_module", generate)
    get_module = functools.cache(gemm_base.get_gemm_sm100_module.__wrapped__)
    monkeypatch.setattr(gemm_base, "get_gemm_sm100_module", get_module)
    for op in _OPS:
        assert get_module(op) is get_module()
    generate.return_value.build_and_load.assert_called_once()


def test_invalid_config(monkeypatch):
    with pytest.raises(ValueError, match="Unknown SM100"):
        core.gen_gemm_sm100_module("other")
    monkeypatch.setenv("FLASHINFER_GEMM_JIT_GRANULARITY", "unknown")
    with pytest.raises(ValueError, match="FLASHINFER_GEMM_JIT_GRANULARITY"):
        core.gen_gemm_sm100_module("gemm_fp8_nt_groupwise")
