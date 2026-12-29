"""Check the SM100 grouped MXFP4 dispatch and instantiation sets together."""

import re
from itertools import product

import pytest

from flashinfer.jit.gemm import core

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("sm100_codegen")]

_OP = "group_gemm_mxfp4_nt_groupwise"
_TILES = list(product([64, 128, 192, 256], [128, 256]))
_TILE = re.compile(
    r"CutlassMXFP4GroupwiseScaledGroupGEMMSM100<\s*128,\s*(\d+),\s*(\d+),"
)


def _check_tiles(spec, expected):
    sources = [
        p for p in spec.sources if p.name.startswith("group_gemm_mxfp4_groupwise_e")
    ]
    assert len(sources) == 16
    expected_pairs = [(str(n), str(k)) for n, k in expected]
    for path in sources:
        assert _TILE.findall(path.read_text()) == expected_pairs


@pytest.mark.parametrize("n,k", _TILES)
def test_mxfp4_tile_specialization(n, k):
    spec = core.gen_gemm_sm100_module(_OP, tile_n=n, tile_k=k)
    assert spec.name == f"gemm_sm100_{_OP}_n{n}_k{k}"
    assert f"-DFLASHINFER_SM100_MXFP4_TILE_N={n}" in spec.extra_cuda_cflags
    assert f"-DFLASHINFER_SM100_MXFP4_TILE_K={k}" in spec.extra_cuda_cflags
    _check_tiles(spec, [(n, k)])


@pytest.mark.parametrize("mode", ["module", "aot", "all_tiles"])
def test_mxfp4_preserves_full_dispatch(mode, monkeypatch):
    if mode == "module":
        monkeypatch.delenv("FLASHINFER_GEMM_JIT_GRANULARITY")
    elif mode == "aot":
        monkeypatch.setattr(core.jit_env, "get_aot_artifacts", lambda name: (object(),))

    if mode == "all_tiles":
        spec = core.gen_gemm_sm100_module(_OP)
        assert spec.name == f"gemm_sm100_{_OP}"
    else:
        spec = core.gen_gemm_sm100_module(_OP, tile_n=128, tile_k=256)
        assert spec.name == "gemm_sm100"
    assert not any("MXFP4_TILE_" in flag for flag in spec.extra_cuda_cflags)
    _check_tiles(spec, _TILES)


@pytest.mark.parametrize(
    "op,n,k",
    [
        (_OP, 32, 128),
        (_OP, 64, 64),
        (_OP, 128, None),
        (_OP, None, 128),
        ("group_gemm_fp8_nt_groupwise", 128, 128),
    ],
)
def test_invalid_mxfp4_tile(op, n, k):
    with pytest.raises(ValueError, match="Invalid SM100 MXFP4 tile"):
        core.gen_gemm_sm100_module(op, tile_n=n, tile_k=k)
