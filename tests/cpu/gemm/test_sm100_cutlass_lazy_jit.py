"""SM100 CUTLASS candidates should build only when profiled or selected."""

import functools
from unittest.mock import Mock, call

import pytest
import torch

from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune
from flashinfer.gemm import gemm_base
from flashinfer.jit import env as jit_env

pytestmark = pytest.mark.cpu_only


def _inputs(dtype=torch.bfloat16, n=16):
    a = torch.empty(2, 8, 32, dtype=dtype)
    b = torch.empty(2, n, 32, dtype=dtype).transpose(-2, -1)
    out = torch.empty(2, 8, n, dtype=torch.bfloat16)
    return [a, b, None, False, out, torch.empty(1, dtype=torch.uint8)]


def test_bf16_auto_builds_only_when_tuning_cutlass(monkeypatch):
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(gemm_base, "is_sm100f_supported", lambda device: True)
    monkeypatch.setattr(gemm_base, "_BF16_GEMM_SM100_TUNING_CONFIG", TuningConfig())
    monkeypatch.setattr(
        gemm_base,
        "get_gemm_sm100_module_cutlass_bf16",
        functools.cache(gemm_base.get_gemm_sm100_module_cutlass_bf16.__wrapped__),
    )

    class CudnnRunner(TunableRunner):
        get_valid_tactics = Mock(return_value=[0])
        forward = Mock()

    cudnn = CudnnRunner()
    monkeypatch.setattr(gemm_base, "_cudnn_gemm_bf16_runner", lambda **kwargs: cudnn)
    generate = Mock()
    module = generate.return_value.build_and_load.return_value
    module.bf16_gemm_tactic_num.return_value = 2
    monkeypatch.setattr(gemm_base, "gen_gemm_sm100_module_cutlass_bf16", generate)

    inputs = _inputs()
    backends = ["cudnn", "cutlass"]
    gemm_base.bf16_gemm_sm100(*inputs, backends)
    cudnn.forward.assert_called_once()
    generate.assert_not_called()

    profiled = []

    def profile(self, runner, inputs, tactic, config, **kwargs):
        if runner is cudnn:
            return 3.0
        profiled.append(tactic)
        return 2.0 - tactic

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    with autotune():
        gemm_base.bf16_gemm_sm100(*inputs, backends)
    assert sorted(profiled) == [0, 1]
    assert module.bf16_gemm.call_args.args[-1] == 1
    module.bf16_gemm.reset_mock()
    gemm_base.bf16_gemm_sm100(*inputs, backends)
    module.bf16_gemm.assert_called_once()
    assert module.bf16_gemm.call_args.args[-1] == 1
    generate.return_value.build_and_load.assert_called_once()


@pytest.mark.parametrize("granularity", ["module", "fine"])
def test_bf16_cutlass_reuses_builds_across_calls(monkeypatch, granularity):
    monkeypatch.setenv("FLASHINFER_GEMM_JIT_GRANULARITY", granularity)
    monkeypatch.setattr(jit_env, "get_aot_artifacts", lambda name: ())
    generate = Mock()
    monkeypatch.setattr(gemm_base, "gen_gemm_sm100_module_cutlass_bf16", generate)
    factory = gemm_base.get_gemm_sm100_module_cutlass_bf16.__wrapped__()
    runner = factory.cutlass_bf16_gemm_runner()
    runner_hash = hash(runner)
    assert runner.get_valid_tactics(_inputs(n=7), None) == []
    generate.assert_not_called()

    inputs = _inputs()
    dtypes = [torch.bfloat16, torch.float32, torch.float16]
    for dtype in [*dtypes, torch.bfloat16]:
        inputs[4] = torch.empty_like(inputs[4], dtype=dtype)
        assert runner(inputs) is inputs[4]
    expected = dtypes if granularity == "fine" else [None]
    assert generate.call_args_list == [call(out_dtype=dtype) for dtype in expected]
    assert generate.return_value.build_and_load.call_count == len(expected)
    assert factory.cutlass_bf16_gemm_runner() is runner
    assert hash(runner) == runner_hash


def test_fp8_cutlass_shares_build_between_tactics_and_execution(monkeypatch):
    generate = Mock()
    module = generate.return_value.build_and_load.return_value
    module.fp8_gemm_tactic_num.return_value = 2
    monkeypatch.setattr(gemm_base, "gen_gemm_sm100_module_cutlass_fp8", generate)
    factory = gemm_base.get_gemm_sm100_module_cutlass_fp8.__wrapped__()
    runner = factory.cutlass_fp8_gemm_runner()
    generate.assert_not_called()

    inputs = _inputs(torch.float8_e4m3fn)
    inputs[2:4] = [torch.ones(1), torch.ones(1)]
    assert runner.get_valid_tactics(inputs, None) == [0, 1]
    assert runner(inputs, tactic=1) is inputs[4]
    assert module.fp8_gemm.call_args.args[-1] == 1
    generate.return_value.build_and_load.assert_called_once()
