"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os
from itertools import product

import jinja2
import torch

from ...artifacts import ArtifactPath, CheckSumHash
from .. import env as jit_env
from ..core import (
    JitSpec,
    gen_jit_spec,
    sm90a_nvcc_flags,
    sm100a_nvcc_flags,
    sm100f_nvcc_flags,
    sm107a_nvcc_flags,
    current_compilation_context,
)
from ..cubin_loader import (
    get_artifact,
    get_meta_hash,
    ensure_symlink,
    verify_symlinked_headers,
)
from ..cpp_ext import is_windows
from ..utils import dtype_cutlass_map, filename_safe_dtype_map, write_if_different
from ..windows_header_overlay import get_windows_header_overlay

GEMM_EXPORT_HEADERS = [
    "Enums.h",
    "GemmInterface.h",
    "GemmOptions.h",
    "KernelParams.h",
    "KernelParamsDecl.h",
    "KernelTraits.h",
    "TmaDescriptor.h",
    "trtllm/gen/CommonUtils.h",
    "trtllm/gen/CudaArchDecl.h",
    "trtllm/gen/CudaKernelLauncher.h",
    "trtllm/gen/DtypeDecl.h",
    "trtllm/gen/MmaDecl.h",
    "trtllm/gen/SfLayoutDecl.h",
    "trtllm/gen/SparsityDecl.h",
]


def gen_gemm_module() -> JitSpec:
    return gen_jit_spec(
        "gemm",
        [
            jit_env.FLASHINFER_CSRC_DIR / "bmm_fp8.cu",
            jit_env.FLASHINFER_CSRC_DIR / "group_gemm.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_gemm_binding.cu",
        ],
        extra_ldflags=["-lcublas", "-lcublasLt"],
    )


def gen_mm_bf16_cublaslt_module() -> JitSpec:
    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[8, 9, 10, 11, 12]
    )
    return gen_jit_spec(
        "mm_bf16_cublaslt",
        [
            jit_env.FLASHINFER_CSRC_DIR / "mm_bf16_cublaslt.cu",
        ],
        extra_cuda_cflags=nvcc_flags,
        extra_ldflags=["-lcublas", "-lcublasLt"],
    )


def gen_gemm_sm100_module_cutlass_fp4() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm100_cutlass_fp4"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass.cu",
    ]

    with open(jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())
        dtype_list = ["__nv_bfloat16", "half"]
        cta_m_n_k_list = [
            (128, 64, 128),
            (128, 256, 128),
            (128, 128, 256),
            (128, 256, 256),
        ]
        for cta_m, cta_n, cta_k in cta_m_n_k_list:
            for dtype in dtype_list:
                dest_path = (
                    gen_directory
                    / f"fp4_gemm_cutlass_{dtype}_{cta_m}_{cta_n}_{cta_k}.cu"
                )
                source_paths.append(dest_path)
                source = kernel_inst_templ.render(
                    type=dtype,
                    cta_m=cta_m,
                    cta_n=cta_n,
                    cta_k=cta_k,
                )
                write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10, 11], map_sm107_to_100f=True
    )
    return gen_jit_spec(
        "fp4_gemm_cutlass",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DENABLE_FP4",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def gen_gemm_sm100_module_cutlass_nvfp4_svdquant() -> JitSpec:
    gen_directory = (
        jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm100_cutlass_nvfp4_svdquant"
    )
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "nvfp4_svdquant_gemm_cutlass_sm100.cu",
        jit_env.FLASHINFER_CSRC_DIR / "nvfp4_smooth_quantize_sm100.cu",
    ]

    with open(
        jit_env.FLASHINFER_CSRC_DIR / "nvfp4_svdquant_gemm_cutlass_sm100.jinja"
    ) as f:
        kernel_inst_templ = jinja2.Template(f.read())
        # One TU per kernel shape (27 runtime tactics = 8 shapes x dynamic clusters).
        config_list = [
            "Tactic1Sm128x256x128Config",
            "Tactic2Sm256x256x128Config",
            "Tactic1Sm128x128x128Config",
            "Tactic2Sm256x192x128Config",
            "Tactic1Sm128x64x128Config",
            "Tactic1Sm128x128x256Config",
            "Tactic2Sm256x128x256Config",
            "Tactic2Sm256x256x256Config",
        ]
        for config in config_list:
            dest_path = gen_directory / f"nvfp4_svdquant_gemm_cutlass_{config}.cu"
            source_paths.append(dest_path)
            source = kernel_inst_templ.render(config=config)
            write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10], map_sm107_to_100f=True
    )
    return gen_jit_spec(
        "nvfp4_svdquant_gemm_cutlass",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DENABLE_FP4",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def gen_gemm_sm103_module_cutlass_fp4() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm103_cutlass_fp4"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass_sm103.cu",
    ]

    with open(jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass_sm103.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())
        dtype_list = ["__nv_bfloat16", "half"]
        cta_m_n_k_list = [(128, 128, 768), (128, 192, 768), (128, 256, 768)]
        for cta_m, cta_n, cta_k in cta_m_n_k_list:
            for dtype in dtype_list:
                dest_path = (
                    gen_directory
                    / f"fp4_gemm_cutlass_{dtype}_{cta_m}_{cta_n}_{cta_k}.cu"
                )
                source_paths.append(dest_path)
                source = kernel_inst_templ.render(
                    type=dtype,
                    cta_m=cta_m,
                    cta_n=cta_n,
                    cta_k=cta_k,
                )
                write_if_different(dest_path, source)

    dtype_list = ["__nv_bfloat16", "half"]
    generic_cta_m_n_k_list = [
        (128, 64, 128),
        (128, 256, 128),
        (128, 128, 256),
        (128, 256, 256),
    ]
    generic_templates = [
        ("fp4_gemm_cutlass.jinja", ""),
        ("fp4_gemm_cutlass_sm103_generic_store256.jinja", "_store256"),
    ]
    for template_name, file_suffix in generic_templates:
        with open(jit_env.FLASHINFER_CSRC_DIR / template_name) as f:
            kernel_inst_templ = jinja2.Template(f.read())
            for cta_m, cta_n, cta_k in generic_cta_m_n_k_list:
                for dtype in dtype_list:
                    dest_path = (
                        gen_directory
                        / f"fp4_gemm_cutlass{file_suffix}_{dtype}_{cta_m}_{cta_n}_{cta_k}.cu"
                    )
                    source_paths.append(dest_path)
                    source = kernel_inst_templ.render(
                        type=dtype,
                        cta_m=cta_m,
                        cta_n=cta_n,
                        cta_k=cta_k,
                    )
                    write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10, 11]
    )
    return gen_jit_spec(
        "fp4_gemm_cutlass_sm103",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DENABLE_FP4",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def gen_fp4_gemm_gelu_quantize_sm120_module() -> JitSpec:
    return gen_jit_spec(
        "fp4_gemm_gelu_quantize_sm120",
        [jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_gelu_quantize_sm120.cu"],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[12]
        )
        + ["-DENABLE_BF16", "-DENABLE_FP4"],
    )


def gen_gemm_sm120_module_cutlass_fp4() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm120_cutlass_fp4"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass_sm120.cu",
    ]

    with open(jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass_sm120.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())
        dtype_list = ["__nv_bfloat16", "half"]
        # SM120/121 tile configurations with implied 1x1x1 cluster shape
        cta_m_n_k_list = [
            (128, 128, 128),
            (128, 128, 256),
            (256, 128, 128),
            (128, 256, 128),
        ]
        if os.name != "nt":
            cta_m_n_k_list += [
                (128, 32, 128),
                (128, 32, 256),
                (128, 64, 128),
                (128, 64, 256),
            ]
        for cta_m, cta_n, cta_k in cta_m_n_k_list:
            for dtype in dtype_list:
                dest_path = (
                    gen_directory
                    / f"fp4_gemm_cutlass_{dtype}_{cta_m}_{cta_n}_{cta_k}.cu"
                )
                source_paths.append(dest_path)
                source = kernel_inst_templ.render(
                    type=dtype,
                    cta_m=cta_m,
                    cta_n=cta_n,
                    cta_k=cta_k,
                )
                write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[12]
    )
    return gen_jit_spec(
        "fp4_gemm_cutlass_sm120",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DENABLE_FP4",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def gen_gemm_sm100_module_cutlass_fp8() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm100_cutlass_fp8"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "fp8_gemm_cutlass.cu",
    ]

    with open(jit_env.FLASHINFER_CSRC_DIR / "fp8_gemm_cutlass.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())
        dtype_list = ["__nv_bfloat16", "half"]
        cta_m_n_k_list = [
            (64, 64, 128),
            (64, 128, 128),
            (64, 256, 128),
            (128, 64, 128),
            (128, 128, 128),
            (128, 256, 128),
        ]
        for cta_m, cta_n, cta_k in cta_m_n_k_list:
            for dtype in dtype_list:
                dest_path = (
                    gen_directory
                    / f"fp8_gemm_cutlass_{dtype}_{cta_m}_{cta_n}_{cta_k}.cu"
                )
                source_paths.append(dest_path)
                source = kernel_inst_templ.render(
                    type=dtype,
                    cta_m=cta_m,
                    cta_n=cta_n,
                    cta_k=cta_k,
                )
                write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10, 11], map_sm107_to_100f=True
    )

    return gen_jit_spec(
        "fp8_gemm_cutlass",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def _use_fine_grained_jit(name: str) -> bool:
    granularity = os.environ.get("FLASHINFER_GEMM_JIT_GRANULARITY", "module")
    if granularity not in ("module", "fine"):
        raise ValueError("FLASHINFER_GEMM_JIT_GRANULARITY must be 'module' or 'fine'")
    # Existing AOT packages contain all variants under the original module name.
    return granularity == "fine" and not jit_env.get_aot_artifacts(name)


def gen_gemm_sm100_module_cutlass_bf16(out_dtype: torch.dtype | None = None) -> JitSpec:
    name = "bf16_gemm_cutlass"
    output_types = {
        torch.bfloat16: "__nv_bfloat16",
        torch.float16: "half",
        torch.float32: "float",
    }
    dtype_list = list(output_types.values())
    schedules: tuple[int | None, ...] = (None,)
    extra_flags = []
    directory = "gen_gemm_sm100_cutlass_bf16"
    if out_dtype is not None and _use_fine_grained_jit(name):
        if out_dtype not in output_types:
            raise ValueError(f"Unsupported BF16 GEMM output dtype: {out_dtype}")
        dtype = output_types[out_dtype]
        dtype_list = [dtype]
        # Keep clusters with the same CUTLASS schedule in one translation unit.
        # The 1-SM and 2-SM mainloops can then instantiate in parallel.
        schedules = (1, 2)
        suffix = str(out_dtype).removeprefix("torch.")
        name += f"_{suffix}"
        directory += f"_{suffix}"
        extra_flags.append(f"-DFLASHINFER_BF16_GEMM_OUT_TYPE={dtype}")

    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / directory
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "bf16_gemm_cutlass.cu",
    ]

    with open(jit_env.FLASHINFER_CSRC_DIR / "bf16_gemm_cutlass.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read(), trim_blocks=True)
        cta_m_n_k_list = [
            (64, 64, 128),
            (64, 128, 128),
            (64, 256, 128),
            (128, 64, 128),
            (128, 128, 128),
        ]
        for (cta_m, cta_n, cta_k), dtype, mma_sm in product(
            cta_m_n_k_list, dtype_list, schedules
        ):
            schedule_suffix = f"_{mma_sm}sm" if mma_sm is not None else ""
            dest_path = (
                gen_directory
                / f"bf16_gemm_cutlass_{dtype}_{cta_m}_{cta_n}_{cta_k}{schedule_suffix}.cu"
            )
            source_paths.append(dest_path)
            source = kernel_inst_templ.render(
                type=dtype, cta_m=cta_m, cta_n=cta_n, cta_k=cta_k, mma_sm=mma_sm
            )
            write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10, 11], map_sm107_to_100f=True
    )

    return gen_jit_spec(
        name,
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
            *extra_flags,
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def gen_gemm_sm100_module_cutlass_mxfp8() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm100_cutlass_mxfp8"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "mxfp8_gemm_cutlass.cu",
    ]

    with open(jit_env.FLASHINFER_CSRC_DIR / "mxfp8_gemm_cutlass.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())
        dtype_list = ["__nv_bfloat16", "half"]
        cta_m_n_k_list = [
            (128, 64, 128),
            (128, 256, 128),
            (128, 128, 256),
            (128, 256, 256),
        ]
        for cta_m, cta_n, cta_k in cta_m_n_k_list:
            for dtype in dtype_list:
                dest_path = (
                    gen_directory
                    / f"mxfp8_gemm_cutlass_{dtype}_{cta_m}_{cta_n}_{cta_k}.cu"
                )
                source_paths.append(dest_path)
                source = kernel_inst_templ.render(
                    type=dtype,
                    cta_m=cta_m,
                    cta_n=cta_n,
                    cta_k=cta_k,
                )
                write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10, 11], map_sm107_to_100f=True
    )
    return gen_jit_spec(
        "mxfp8_gemm_cutlass",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def gen_gemm_sm120_module_cutlass_mxfp8() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm120_cutlass_mxfp8"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "mxfp8_gemm_cutlass_sm120.cu",
    ]

    with open(jit_env.FLASHINFER_CSRC_DIR / "mxfp8_gemm_cutlass_sm120.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())
        dtype_list = ["__nv_bfloat16", "half"]
        # SM120 tile configs matching CutlassTileConfigSM120 enum entries.
        # ClusterShape is always 1x1x1 for SM120 (no programmatic multicast).
        cta_m_n_k_list = [
            (128, 128, 128),
        ]
        if os.name != "nt":
            cta_m_n_k_list += [
                (128, 32, 128),
                (128, 64, 128),
            ]
        for cta_m, cta_n, cta_k in cta_m_n_k_list:
            for dtype in dtype_list:
                dest_path = (
                    gen_directory
                    / f"mxfp8_gemm_cutlass_sm120_{dtype}_{cta_m}_{cta_n}_{cta_k}.cu"
                )
                source_paths.append(dest_path)
                source = kernel_inst_templ.render(
                    type=dtype,
                    cta_m=cta_m,
                    cta_n=cta_n,
                    cta_k=cta_k,
                )
                write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[12]
    )
    return gen_jit_spec(
        "mxfp8_gemm_cutlass_sm120",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DENABLE_BF16",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
        extra_cflags=[
            "-DFAST_BUILD",
        ],
    )


def gen_gemm_sm100_module(
    op: str | None = None, *, tile_n: int | None = None, tile_k: int | None = None
) -> JitSpec:
    fp8_ops = {
        "gemm_fp8_nt_groupwise": "gemm_groupwise",
        "group_gemm_fp8_nt_groupwise": "group_gemm_fp8_groupwise",
    }
    mxfp4_op = "group_gemm_mxfp4_nt_groupwise"
    if op is not None and op not in fp8_ops and op != mxfp4_op:
        raise ValueError(f"Unknown SM100 groupwise GEMM operation: {op}")
    tile_n_list = [64, 128, 192, 256]
    tile_k_list = [128, 256]
    if tile_n is not None or tile_k is not None:
        if op != mxfp4_op or tile_n not in tile_n_list or tile_k not in tile_k_list:
            raise ValueError(f"Invalid SM100 MXFP4 tile for {op}: ({tile_n}, {tile_k})")
    if op is not None and not _use_fine_grained_jit("gemm_sm100"):
        op = None
    name = "gemm_sm100" if op is None else f"gemm_sm100_{op}"
    tile_flags = []
    if op == mxfp4_op and tile_n is not None and tile_k is not None:
        tile_n, tile_k = int(tile_n), int(tile_k)
        name += f"_n{tile_n}_k{tile_k}"
        tile_n_list, tile_k_list = [tile_n], [tile_k]
        # The dispatch code must reference exactly the instantiated tiles.
        tile_flags = [
            f"-DFLASHINFER_SM100_MXFP4_TILE_N={tile_n}",
            f"-DFLASHINFER_SM100_MXFP4_TILE_K={tile_k}",
        ]
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / f"gen_{name}"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = []
    filenames = []
    for fp8_op, prefix in fp8_ops.items():
        if op is not None and op != fp8_op:
            continue
        filenames.append(f"{prefix}_sm100.cu")
        with open(
            jit_env.FLASHINFER_CSRC_DIR / f"{prefix}_sm100_kernel_inst.jinja"
        ) as f:
            kernel_inst_templ = jinja2.Template(f.read())
        dtype_in_list = [torch.float8_e4m3fn, torch.float8_e5m2]
        dtype_out_list = [torch.float16, torch.bfloat16]
        scale_major_k_list = ["true", "false"]
        # The dense small-batch kernel is independent of the regular MMA
        # schedule. Give it its own source in fine mode, otherwise co-locate
        # it with the 1SM instantiations to keep the AOT source count stable.
        split_low_latency = op == "gemm_fp8_nt_groupwise"
        mma_sm_list = [1, 2, None] if split_low_latency else [1, 2]
        for dtype_in, dtype_out, scale_major_k, mma_sm in product(
            dtype_in_list, dtype_out_list, scale_major_k_list, mma_sm_list
        ):
            name_dtype_in = filename_safe_dtype_map[dtype_in]
            name_dtype_out = filename_safe_dtype_map[dtype_out]
            variant = f"mma{mma_sm}" if mma_sm is not None else "low_latency"
            dest_path = (
                gen_directory
                / f"{prefix}_{name_dtype_in}_{name_dtype_out}_major{scale_major_k}_{variant}_sm100.cu"
            )
            source_paths.append(dest_path)
            source = kernel_inst_templ.render(
                dtype_in=dtype_cutlass_map[dtype_in],
                dtype_out=dtype_cutlass_map[dtype_out],
                scale_major_k=scale_major_k,
                mma_sm=mma_sm,
                low_latency=mma_sm is None or (mma_sm == 1 and not split_low_latency),
            )
            write_if_different(dest_path, source)
    if op is None or op == mxfp4_op:
        prefix = "group_gemm_mxfp4_groupwise"
        filenames.append(f"{prefix}_sm100.cu")
        with open(
            jit_env.FLASHINFER_CSRC_DIR / f"{prefix}_sm100_kernel_inst.jinja"
        ) as f:
            kernel_inst_templ = jinja2.Template(f.read())
        dtype_a_list = [torch.float8_e4m3fn, torch.float8_e5m2]
        dtype_d_list = [torch.float16, torch.bfloat16]
        mma_sm_list = [1, 2]
        swap_ab_list = ["true", "false"]
        for dtype_a, dtype_d, mma_sm, swap_ab in product(
            dtype_a_list, dtype_d_list, mma_sm_list, swap_ab_list
        ):
            name_dtype_a = filename_safe_dtype_map[dtype_a]
            name_dtype_d = filename_safe_dtype_map[dtype_d]
            dest_path = (
                gen_directory
                / f"{prefix}_{name_dtype_a}_{name_dtype_d}_mma{mma_sm}_swap{swap_ab}_sm100.cu"
            )
            source_paths.append(dest_path)
            source = kernel_inst_templ.render(
                dtype_a=dtype_cutlass_map[dtype_a],
                dtype_b="cutlass::float_e2m1_t",
                dtype_d=dtype_cutlass_map[dtype_d],
                mma_sm=mma_sm,
                swap_ab=swap_ab,
                tile_n_list=tile_n_list,
                tile_k_list=tile_k_list,
            )
            write_if_different(dest_path, source)
    if op is None or op == "gemm_fp8_nt_groupwise":
        filenames.append("gemm_sm100_binding.cu")
    if op != "gemm_fp8_nt_groupwise":
        filenames.append("group_gemm_sm100_binding.cu")
    for filename in filenames:
        src_path = jit_env.FLASHINFER_CSRC_DIR / filename
        dest_path = gen_directory / filename
        source_paths.append(dest_path)
        with open(src_path, "r") as f:
            source = f.read()
        write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10], map_sm107_to_100f=True
    )
    # The two grouped operations share a binding file. Only export linked launchers.
    nvcc_flags = nvcc_flags + ["-DCUTLASS_ENABLE_GDC_FOR_SM100=1"]
    if op == "group_gemm_fp8_nt_groupwise":
        nvcc_flags.append("-DFLASHINFER_SM100_GROUP_GEMM_FP8_ONLY")
    elif op == mxfp4_op:
        nvcc_flags.append("-DFLASHINFER_SM100_GROUP_GEMM_MXFP4_ONLY")
        nvcc_flags.extend(tile_flags)
    return gen_jit_spec(name, source_paths, extra_cuda_cflags=nvcc_flags)


def gen_gemm_sm120_module() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm120"
    gen_directory.mkdir(parents=True, exist_ok=True)
    source_paths = []

    # Generate kernel instantiations following SM100's approach
    prefix = "gemm_groupwise"
    dtype_in_list = [torch.float8_e4m3fn, torch.float8_e5m2]
    dtype_out_list = [torch.float16, torch.bfloat16]
    scale_major_k_list = ["true", "false"]
    # SM120/SM121 uses fixed 128x128x128 tiles with Cooperative schedule

    with open(jit_env.FLASHINFER_CSRC_DIR / f"{prefix}_sm120_kernel_inst.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())

    for dtype_in, dtype_out, scale_major_k in product(
        dtype_in_list,
        dtype_out_list,
        scale_major_k_list,
    ):
        name_dtype_in = filename_safe_dtype_map[dtype_in]
        name_dtype_out = filename_safe_dtype_map[dtype_out]
        dest_path = (
            gen_directory
            / f"{prefix}_{name_dtype_in}_{name_dtype_out}_major{scale_major_k}_sm120.cu"
        )
        source_paths.append(dest_path)
        source = kernel_inst_templ.render(
            dtype_in=dtype_cutlass_map[dtype_in],
            dtype_out=dtype_cutlass_map[dtype_out],
            scale_major_k=scale_major_k,
        )
        write_if_different(dest_path, source)

    # Generate group gemm kernel instantiations
    prefix = "group_gemm_fp8_groupwise"
    with open(jit_env.FLASHINFER_CSRC_DIR / f"{prefix}_sm120_kernel_inst.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())

    for dtype_in, dtype_out, scale_major_k in product(
        dtype_in_list,
        dtype_out_list,
        scale_major_k_list,
    ):
        name_dtype_in = filename_safe_dtype_map[dtype_in]
        name_dtype_out = filename_safe_dtype_map[dtype_out]
        dest_path = (
            gen_directory
            / f"{prefix}_{name_dtype_in}_{name_dtype_out}_major{scale_major_k}_sm120.cu"
        )
        source_paths.append(dest_path)
        source = kernel_inst_templ.render(
            dtype_in=dtype_cutlass_map[dtype_in],
            dtype_out=dtype_cutlass_map[dtype_out],
            scale_major_k=scale_major_k,
        )
        write_if_different(dest_path, source)

    # Generate group gemm kernel instantiations
    prefix = "group_gemm_mxfp4_groupwise"
    with open(jit_env.FLASHINFER_CSRC_DIR / f"{prefix}_sm120_kernel_inst.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())

    dtype_a_list = [torch.float8_e4m3fn, torch.float8_e5m2]
    dtype_d_list = [torch.float16, torch.bfloat16]

    for dtype_a, dtype_d in product(dtype_a_list, dtype_d_list):
        name_dtype_a = filename_safe_dtype_map[dtype_a]
        name_dtype_d = filename_safe_dtype_map[dtype_d]
        dest_path = gen_directory / f"{prefix}_{name_dtype_a}_{name_dtype_d}_sm120.cu"
        source_paths.append(dest_path)
        source = kernel_inst_templ.render(
            dtype_a=dtype_cutlass_map[dtype_a],
            dtype_b="cutlass::float_e2m1_t",
            dtype_d=dtype_cutlass_map[dtype_d],
        )
        write_if_different(dest_path, source)

    # Generate group gemm kernel instantiations for NVFP4
    prefix = "group_gemm_nvfp4_groupwise"
    with open(jit_env.FLASHINFER_CSRC_DIR / f"{prefix}_sm120_kernel_inst.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())

    dtype_d_list = [torch.float16, torch.bfloat16]

    for dtype_d in dtype_d_list:
        name_dtype_d = filename_safe_dtype_map[dtype_d]
        dest_path = gen_directory / f"{prefix}_{name_dtype_d}_sm120.cu"
        source_paths.append(dest_path)
        source = kernel_inst_templ.render(
            dtype_a="cutlass::float_e2m1_t",
            dtype_b="cutlass::float_e2m1_t",
            dtype_d=dtype_cutlass_map[dtype_d],
        )
        write_if_different(dest_path, source)

    # Copy source files
    for filename in [
        "gemm_groupwise_sm120.cu",
        "group_gemm_fp8_groupwise_sm120.cu",
        "group_gemm_mxfp4_groupwise_sm120.cu",
        "group_gemm_nvfp4_groupwise_sm120.cu",
        "gemm_sm120_binding.cu",
        "group_gemm_sm120_binding.cu",
    ]:
        src_path = jit_env.FLASHINFER_CSRC_DIR / filename
        dest_path = gen_directory / filename
        source_paths.append(dest_path)
        with open(src_path, "r") as f:
            source = f.read()
        write_if_different(dest_path, source)

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[
            12,
        ]
    )

    return gen_jit_spec(
        "gemm_sm120",
        source_paths,
        extra_cuda_cflags=nvcc_flags
        + [
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ],
    )


def _trtllm_gen_gemm_nvcc_flags(enable_rubin: bool) -> list[str]:
    if enable_rubin:
        return sm107a_nvcc_flags
    # The runner has no device code of its own (kernels ship as cubins), so target
    # the SM10x arch being built; an SM103 build must not embed an sm_100a image.
    return current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[10], map_sm107_to_100f=True
    )


def gen_trtllm_gen_gemm_module(enable_rubin: bool = False) -> JitSpec:
    # Fetch "flashinferMetaInfo.h" from the online kernel cache. This file
    # contains the `tllmGenGemmList` as the list of available kernels online.
    # It is included when compiling `trtllm_gemm_runner.cu`.
    # One GEMM package serves both Blackwell and Rubin; only the compile flags
    # and the module name still differ between the two variants.
    gemm_path = ArtifactPath.TRTLLM_GEN_GEMM
    gemm_checksum = CheckSumHash.TRTLLM_GEN_GEMM
    module_name = "trtllm_gemm_sm107" if enable_rubin else "trtllm_gemm"
    rubin_flags = ["-DTLLM_RUBIN_FEATURES"] if enable_rubin else []
    include_path = f"{gemm_path}/include"
    header_name = "flashinferMetaInfo"

    # Check if checksums.txt exists in the cubin directory
    checksum_path = f"{gemm_path}/checksums.txt"
    checksum = get_artifact(checksum_path, gemm_checksum)
    assert checksum, f"Failed to get checksums.txt from {checksum_path}"
    meta_hash = get_meta_hash(checksum)

    # use `get_artifact` to get "flashinferMetaInfo.h"
    metainfo = get_artifact(
        f"{include_path}/{header_name}.h",
        meta_hash,
    )
    # make sure "flashinferMetaInfo.h" is downloaded or cached
    assert metainfo, f"{header_name}.h not found"

    # Fetch GEMM export headers via get_artifact() and symlink for C++ includes.
    gemm_export_path = f"{include_path}/trtllmGen_gemm_export"
    for header in GEMM_EXPORT_HEADERS:
        h = get_artifact(
            f"{gemm_export_path}/{header}", get_meta_hash(checksum, header)
        )
        assert h, f"{header} not found"
    # Per-module export-header root: the Blackwell and Rubin variants must not
    # share this symlink, or an AOT build (all modules generated, then compiled)
    # lets the last gen_* call's target win and skews the other module's ABI.
    gen_root = jit_env.FLASHINFER_GEN_SRC_DIR / "trtllm_export" / module_name
    canonical_export_path = jit_env.FLASHINFER_CUBIN_DIR / gemm_export_path
    if is_windows:
        # On Windows the export headers come from a patched overlay instead of
        # a symlink (see windows_header_overlay.py); it must come first on the
        # include path.
        verify_symlinked_headers(canonical_export_path, GEMM_EXPORT_HEADERS, checksum)
        windows_header_overlay = get_windows_header_overlay(
            canonical_export_path,
            module_name,
            GEMM_EXPORT_HEADERS,
            ("flashinfer", "trtllm", "gemm", "trtllmGen_gemm_export"),
        )
    else:
        symlink_path = (
            gen_root / "flashinfer" / "trtllm" / "gemm" / "trtllmGen_gemm_export"
        )
        ensure_symlink(symlink_path, canonical_export_path)
        verify_symlinked_headers(symlink_path, GEMM_EXPORT_HEADERS, checksum)
        windows_header_overlay = None

    return gen_jit_spec(
        module_name,
        [
            jit_env.FLASHINFER_CSRC_DIR / "trtllm_gemm_runner.cu",
        ],
        extra_cuda_cflags=[
            "-DTLLM_GEN_EXPORT_INTERFACE",
            "-DTLLM_GEN_EXPORT_FLASHINFER",
            *rubin_flags,
            "-DTLLM_ENABLE_CUDA",
            f'-DTLLM_GEN_GEMM_CUBIN_PATH=\\"{gemm_path}\\"',
        ]
        + _trtllm_gen_gemm_nvcc_flags(enable_rubin),
        extra_include_paths=[
            *([windows_header_overlay] if windows_header_overlay is not None else []),
            gen_root,
            jit_env.FLASHINFER_GEN_SRC_DIR,
            jit_env.FLASHINFER_CUBIN_DIR,
            jit_env.FLASHINFER_CUBIN_DIR / include_path,
        ],
    )


def gen_tgv_gemm_sm10x_module(
    dtype: torch.dtype = torch.bfloat16, use_sm_100f: bool = False
) -> JitSpec:
    """
    Generate TGV GEMM module for SM100 architecture.

    Args:
        dtype: Data type for the GEMM operation (torch.bfloat16 or torch.float16)
        use_sm_100f: Whether to compile with SM100f flags (default: False), which makes the compiled kernel
            compatible with both B200 and B300 GPUs. However, it's only available with CUDA 12.9+.

    Returns:
        JitSpec for the TGV GEMM module
    """
    if dtype not in [torch.bfloat16, torch.float16]:
        raise ValueError(
            f"Unsupported dtype {dtype}. Only bfloat16 and float16 are supported."
        )

    dtype_str = "bf16" if dtype == torch.bfloat16 else "fp16"
    module_name = f"tgv_gemm_{dtype_str}"

    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / f"gen_tgv_gemm_{dtype_str}"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = [
        jit_env.FLASHINFER_CSRC_DIR / "tgv_gemm.cu",
    ]

    # Read the Jinja template
    with open(jit_env.FLASHINFER_CSRC_DIR / "tgv_gemm.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())

    # Define tile size configurations (cta_m, cta_n, dma_stages)
    cta_m_n_dma_list = [
        (64, 8, 6),
        (64, 8, 8),
        (64, 8, 10),
        (64, 8, 12),
        (64, 16, 6),
        (64, 16, 8),
        (64, 16, 10),
        (64, 32, 6),
        (64, 32, 8),
        (64, 64, 6),
        (128, 16, 6),
    ]

    # Generate instances for the specified dtype
    for cta_m, cta_n, dma_stage in cta_m_n_dma_list:
        dest_path = (
            gen_directory / f"tgv_gemm_{dtype_str}_{cta_m}x{cta_n}_{dma_stage}.cu"
        )
        source_paths.append(dest_path)
        source = kernel_inst_templ.render(
            cta_m=cta_m, cta_n=cta_n, dma_stage=dma_stage, dtype=dtype_str
        )
        write_if_different(dest_path, source)

    return gen_jit_spec(
        module_name,
        source_paths,
        extra_cuda_cflags=[
            "--expt-relaxed-constexpr",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
        ]
        + (sm100f_nvcc_flags if use_sm_100f else sm100a_nvcc_flags),
        extra_include_paths=[
            jit_env.FLASHINFER_INCLUDE_DIR,
            jit_env.FLASHINFER_CSRC_DIR,
        ],
    )


def gen_gemm_sm90_module() -> JitSpec:
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm90"
    os.makedirs(gen_directory, exist_ok=True)
    source_paths = []
    with open(jit_env.FLASHINFER_CSRC_DIR / "group_gemm_sm90_kernel_inst.jinja") as f:
        kernel_inst_templ = jinja2.Template(f.read())
    for dtype_in, dtype_out in [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e5m2, torch.float16),
        (torch.float8_e4m3fn, torch.bfloat16),
        (torch.float8_e5m2, torch.bfloat16),
    ]:
        name_dtype_in = filename_safe_dtype_map[dtype_in]
        name_dtype_out = filename_safe_dtype_map[dtype_out]
        dest_path = (
            gen_directory / f"group_gemm_{name_dtype_in}_{name_dtype_out}_sm90.cu"
        )
        source_paths.append(dest_path)
        source = kernel_inst_templ.render(
            dtype_in=dtype_cutlass_map[dtype_in],
            dtype_out=dtype_cutlass_map[dtype_out],
        )
        write_if_different(dest_path, source)
    for filename in [
        "group_gemm_sm90.cu",
        "flashinfer_gemm_sm90_binding.cu",
    ]:
        src_path = jit_env.FLASHINFER_CSRC_DIR / filename
        dest_path = gen_directory / filename
        source_paths.append(dest_path)
        with open(src_path, "r") as f:
            source = f.read()
        write_if_different(dest_path, source)
    return gen_jit_spec(
        "gemm_sm90",
        source_paths,
        extra_cuda_cflags=sm90a_nvcc_flags
        + [
            "-DCUTLASS_ENABLE_GDC_FOR_SM90=1",
        ],
    )


def gen_trtllm_low_latency_gemm_module(enable_rubin: bool = False) -> JitSpec:
    # One GEMM package serves both Blackwell and Rubin; only the compile flags
    # and the module name still differ between the two variants.
    gemm_path = ArtifactPath.TRTLLM_GEN_GEMM
    gemm_checksum = CheckSumHash.TRTLLM_GEN_GEMM
    module_name = (
        "trtllm_low_latency_gemm_sm107" if enable_rubin else "trtllm_low_latency_gemm"
    )
    rubin_flags = ["-DTLLM_RUBIN_FEATURES"] if enable_rubin else []
    include_path = f"{gemm_path}/include"
    header_name = "flashinferMetaInfo"

    # Check if checksums.txt exists in the cubin directory
    checksum_path = f"{gemm_path}/checksums.txt"
    checksum = get_artifact(checksum_path, gemm_checksum)
    assert checksum, f"Failed to get checksums.txt from {checksum_path}"
    meta_hash = get_meta_hash(checksum)

    # use `get_artifact` to get "flashinferMetaInfo.h"
    metainfo = get_artifact(
        f"{include_path}/{header_name}.h",
        meta_hash,
    )
    # make sure "flashinferMetaInfo.h" is downloaded or cached
    assert metainfo, f"{header_name}.h not found"

    # Fetch GEMM export headers via get_artifact() and symlink for C++ includes.
    gemm_export_path = f"{include_path}/trtllmGen_gemm_export"
    for header in GEMM_EXPORT_HEADERS:
        h = get_artifact(
            f"{gemm_export_path}/{header}", get_meta_hash(checksum, header)
        )
        assert h, f"{header} not found"
    # Per-module export-header root: the Blackwell and Rubin variants must not
    # share this symlink, or an AOT build (all modules generated, then compiled)
    # lets the last gen_* call's target win and skews the other module's ABI.
    gen_root = jit_env.FLASHINFER_GEN_SRC_DIR / "trtllm_export" / module_name
    canonical_export_path = jit_env.FLASHINFER_CUBIN_DIR / gemm_export_path
    if is_windows:
        # On Windows the export headers come from a patched overlay instead of
        # a symlink (see windows_header_overlay.py); it must come first on the
        # include path.
        verify_symlinked_headers(canonical_export_path, GEMM_EXPORT_HEADERS, checksum)
        windows_header_overlay = get_windows_header_overlay(
            canonical_export_path,
            module_name,
            GEMM_EXPORT_HEADERS,
            ("flashinfer", "trtllm", "gemm", "trtllmGen_gemm_export"),
        )
    else:
        symlink_path = (
            gen_root / "flashinfer" / "trtllm" / "gemm" / "trtllmGen_gemm_export"
        )
        ensure_symlink(symlink_path, canonical_export_path)
        verify_symlinked_headers(symlink_path, GEMM_EXPORT_HEADERS, checksum)
        windows_header_overlay = None

    return gen_jit_spec(
        module_name,
        [
            jit_env.FLASHINFER_CSRC_DIR / "trtllm_low_latency_gemm_runner.cu",
        ],
        extra_cuda_cflags=[
            "-DTLLM_GEN_EXPORT_INTERFACE",
            "-DTLLM_GEN_EXPORT_FLASHINFER",
            *rubin_flags,
            "-DTLLM_ENABLE_CUDA",
            f'-DTLLM_GEN_GEMM_CUBIN_PATH=\\"{gemm_path}\\"',
        ]
        + _trtllm_gen_gemm_nvcc_flags(enable_rubin),
        extra_include_paths=[
            *([windows_header_overlay] if windows_header_overlay is not None else []),
            gen_root,
            jit_env.FLASHINFER_GEN_SRC_DIR,
            jit_env.FLASHINFER_CUBIN_DIR,
            jit_env.FLASHINFER_CUBIN_DIR / include_path,
        ],
        extra_ldflags=["-lcuda"],
    )
