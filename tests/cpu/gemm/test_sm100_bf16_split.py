"""Check SM100 BF16 CUTLASS source generation without invoking NVCC."""

from collections import Counter

import pytest
import torch

from flashinfer.jit.gemm import core

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("sm100_codegen")]


def _instances(path):
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if "INSTANCE_BF16_GEMM_TEMPLATE_SM100(" in line
    ]


@pytest.mark.parametrize(
    "dtype,ctype",
    [
        (torch.bfloat16, "__nv_bfloat16"),
        (torch.float16, "half"),
        (torch.float32, "float"),
    ],
)
def test_fine_jit_preserves_all_tactics(dtype, ctype):
    full = core.gen_gemm_sm100_module_cutlass_bf16()
    split = core.gen_gemm_sm100_module_cutlass_bf16(dtype)
    assert full.name == "bf16_gemm_cutlass"
    assert len(full.sources) == 16
    assert split.name == f"bf16_gemm_cutlass_{str(dtype).removeprefix('torch.')}"
    assert split.sources[0] == full.sources[0]
    assert len(set(split.sources)) == len(split.sources) == 11
    assert f"-DFLASHINFER_BF16_GEMM_OUT_TYPE={ctype}" in split.extra_cuda_cflags

    expected = [
        line
        for src in full.sources[1:]
        for line in _instances(src)
        if f"({ctype}," in line
    ]
    actual = []
    for src in split.sources[1:]:
        instances = _instances(src)
        if src.stem.endswith("_1sm"):
            assert len(instances) == 3 and all("_1SM" in line for line in instances)
        else:
            assert src.stem.endswith("_2sm")
            assert len(instances) == 2 and all("_2SM" in line for line in instances)
        actual.extend(instances)
    assert len(set(expected)) == len(expected) == 25
    assert Counter(actual) == Counter(expected)


@pytest.mark.parametrize("aot", [False, True])
def test_default_and_aot_keep_full_module(monkeypatch, aot):
    if aot:
        monkeypatch.setattr(
            core.jit_env,
            "get_aot_artifacts",
            lambda name: (object(),) if name == "bf16_gemm_cutlass" else (),
        )
    else:
        monkeypatch.delenv("FLASHINFER_GEMM_JIT_GRANULARITY")
    full = core.gen_gemm_sm100_module_cutlass_bf16()
    assert core.gen_gemm_sm100_module_cutlass_bf16(torch.bfloat16) == full
