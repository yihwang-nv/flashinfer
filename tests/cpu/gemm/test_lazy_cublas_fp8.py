"""A cuBLAS FP8 candidate can share the segment module without eagerly building it."""

from unittest.mock import Mock

import pytest
import torch

from flashinfer.gemm import gemm_base

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def lazy_module(monkeypatch):
    generate = Mock()
    monkeypatch.setattr(gemm_base, "gen_gemm_module", generate)
    module = gemm_base.get_gemm_module.__wrapped__()
    return module, generate


def _inputs():
    a = torch.empty(1, 16, 32, dtype=torch.float8_e4m3fn)
    b = torch.empty(1, 16, 32, dtype=a.dtype).transpose(-1, -2)
    out = torch.empty(1, 16, 16, dtype=torch.bfloat16)
    return [a, b, torch.ones(1), torch.ones(1), out, torch.empty(1, dtype=torch.uint8)]


def test_unused_cublas_candidate_skips_jit(lazy_module, monkeypatch):
    module, generate = lazy_module
    monkeypatch.setattr(gemm_base, "get_gemm_module", lambda: module)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: (10, 0))
    cutlass = Mock()
    monkeypatch.setattr(gemm_base, "get_gemm_sm100_module_cutlass_fp8", lambda: cutlass)
    tuner = Mock()
    tuner.choose_one.side_effect = lambda op, runners, config, inputs: (runners[0], -1)
    monkeypatch.setattr(gemm_base.AutoTuner, "get", lambda: tuner)

    inputs = _inputs()
    gemm_base.fp8_gemm_sm100(*inputs, ["cutlass_sm10x", "cublas"])
    cutlass.cutlass_fp8_gemm_runner.return_value.assert_called_once()
    runner = module.cublas_fp8_gemm_runner()
    assert tuner.choose_one.call_args.args[1][1] is runner
    expected = tuple(inputs[i].dtype for i in (0, 1, 4))
    assert runner.get_cache_key_extras(inputs) == expected
    generate.assert_not_called()


def test_cublas_descriptor_and_capture_reuse_warmed_module(lazy_module, monkeypatch):
    module, generate = lazy_module
    runner = module.cublas_fp8_gemm_runner()
    native = generate.return_value.build_and_load.return_value
    monkeypatch.setattr(gemm_base, "_cublaslt_device_key", lambda device: (0, 10, 0))
    tuner = Mock()
    tuner.get_effective_map_to_tuning_buckets.return_value = lambda m: m
    monkeypatch.setattr(gemm_base.AutoTuner, "get", lambda: tuner)

    def enumerate_algos(a, b, out, sa, sb, workspace, descriptors, identities, m, bias):
        descriptors.zero_()
        identities.fill_(1)
        return 1

    native.bmm_fp8_get_algos.side_effect = enumerate_algos
    native.bmm_fp8_run_with_descriptor.return_value = 1
    inputs = _inputs()
    generate.assert_not_called()
    (tactic,) = runner.get_valid_tactics(inputs, None)
    assert runner.get_tactic_identity(inputs, tactic) == (
        "cublasLt",
        (1,) * gemm_base._CUBLASLT_ALGO_IDENTITY_FIELDS,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not runner.can_resolve_tactic(inputs, tactic)
    assert runner(inputs, tactic=tactic) is inputs[4]
    native.bmm_fp8_get_algos.assert_called_once()
    native.bmm_fp8_run_with_descriptor.assert_called_once()
    generate.return_value.build_and_load.assert_called_once()


def test_segment_gemm_and_direct_algorithm_lookup_share_module(lazy_module):
    module, generate = lazy_module
    native = generate.return_value.build_and_load.return_value
    args = [torch.empty(1) for _ in range(10)]
    generate.assert_not_called()
    module.cutlass_segment_gemm(*args, False)
    native.cutlass_segment_gemm.assert_called_once_with(*args[:8], args[9], False)
    assert module.bmm_fp8_get_algos(*args) is native.bmm_fp8_get_algos.return_value
    native.bmm_fp8_get_algos.assert_called_once_with(*args)
    inputs = _inputs()
    assert module.cublas_fp8_gemm_runner()(inputs) is inputs[4]
    native.bmm_fp8.assert_called_once()
    generate.return_value.build_and_load.assert_called_once()
