"""Check dense FP8 SM100 template coverage without compiling CUDA."""

import re
from collections import Counter
from itertools import product

import pytest

from flashinfer.jit.gemm import core

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("sm100_codegen")]


@pytest.mark.parametrize(
    "granularity,has_aot,split",
    [("module", False, False), ("fine", True, False), ("fine", False, True)],
)
def test_dense_fp8_instantiations(monkeypatch, granularity, has_aot, split):
    monkeypatch.setenv("FLASHINFER_GEMM_JIT_GRANULARITY", granularity)
    monkeypatch.setattr(
        core.jit_env, "get_aot_artifacts", lambda name: (object(),) if has_aot else ()
    )
    sources = core.gen_gemm_sm100_module("gemm_fp8_nt_groupwise").sources
    dense = [path for path in sources if path.name.startswith("gemm_groupwise_e")]
    assert len(dense) == (24 if split else 16)

    expected = Counter()
    for major, dtype_in, dtype_out in product(
        ("true", "false"),
        ("cutlass::float_e4m3_t", "cutlass::float_e5m2_t"),
        ("cutlass::half_t", "cutlass::bfloat16_t"),
    ):
        for scale_m, mma_sm in product(("1", "128"), ("1", "2")):
            expected["", scale_m, major, mma_sm, dtype_in, dtype_out] += 1
        expected["LowLatency", "1", major, "1", dtype_in, dtype_out] += 1

    actual = Counter()
    for path in dense:
        entries = re.findall(
            r"CutlassGroupwiseScaledGEMMSM100(LowLatency)?<"
            r"(\d+),128,128,(true|false),(\d+),([^,]+),([^>]+)>",
            "".join(path.read_text().split()),
        )
        if split:
            assert len({entry[0] for entry in entries}) == 1
        actual.update(entries)
    assert actual == expected
