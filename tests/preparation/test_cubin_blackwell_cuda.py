# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live Blackwell (SM100+) CUDA verification for pruned Mercury cubins and Helios core replay."""

from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HELIOS_TESTS = ROOT / "helios" / "tests"

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device with FLARE_RUN_CUDA_TESTS=1",
)

CUDA_SOURCE = r"""
__device__ float shared_lut[16] = {
    1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
    9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f
};
__device__ float bss_scratch[1024];
__constant__ float const_lut[8] = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f};

__noinline__ __device__ float helper_fn(float x, int idx) {
    return x * shared_lut[idx & 15] + const_lut[idx & 7] + bss_scratch[idx & 1023];
}

extern "C" __global__ void live_kernel(const float* in, float* out, int n) {
    __shared__ float smem[2048];
    volatile float live_local[16];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    for (int i = tid; i < 2048; i += blockDim.x) {
        smem[i] = (i < n) ? in[i] : 0.0f;
    }
    __syncthreads();
    if (gid < n) {
        for (int i = 0; i < 16; ++i) {
            live_local[i] = smem[(gid + i) & 2047];
        }
        out[gid] = helper_fn(live_local[0], gid);
    }
}

extern "C" __global__ void dead_kernel(const float* in, float* out, int n) {
    __shared__ float dead_smem[1024];
    volatile float dead_local[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    for (int i = tid; i < 1024; i += blockDim.x) {
        dead_smem[i] = (i < n) ? in[i] * 2.0f + 1.0f : 3.0f;
    }
    __syncthreads();
    if (gid < n) {
        float acc = 0.0f;
        for (int i = 0; i < 32; ++i) {
            dead_local[i] = dead_smem[(tid + i) & 1023] + (float)i;
            acc += dead_local[i];
        }
        out[gid] = acc;
    }
}
"""


def _blackwell_sm_arch() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) if major >= 10 else None


def _run_isolated(fn_name: str, workdir: Path, *extra_args: str) -> None:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), str(HELIOS_TESTS), os.environ.get("PYTHONPATH")])
        ),
    }
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            f"from tests.preparation.test_cubin_blackwell_cuda import {fn_name}; "
            f"{fn_name}(Path(sys.argv[1]), *sys.argv[2:])",
            str(workdir),
            *extra_args,
        ],
        check=True,
        timeout=180,
        cwd=ROOT,
        env=env,
    )


def _run_helios_core_load_and_replay(spec_path: Path) -> None:
    subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--release",
            "--manifest-path",
            str(ROOT / "helios" / "Cargo.toml"),
            "--features",
            "runtime-core,server",
            "--lib",
            "--",
            "--ignored",
            "--exact",
            "--nocapture",
            "runtime_core::stack_limit::tests::exported_pruned_blackwell_core_loads_and_replays_in_helios",
        ],
        check=True,
        timeout=180,
        cwd=ROOT,
        env={**os.environ, "FLARE_BLACKWELL_CUBIN_TEST_CORE": str(spec_path)},
    )


def _expected_live_kernel_outputs(n: int) -> bytes:
    shared_lut = [float(i + 1) for i in range(16)]
    const_lut = [i + 0.5 for i in range(8)]
    values = [
        float(idx + 1) * 0.25 * shared_lut[idx & 15] + const_lut[idx & 7]
        for idx in range(n)
    ]
    return struct.pack(f"<{n}f", *values)


def _prepare_and_verify_nvcc_case(root: Path, lineinfo_flag: str) -> None:
    sys.path.insert(0, str(HELIOS_TESTS))
    from cuda_graph_fixture import KernelParams
    from fixture_frontend import server_config
    from signing import publisher
    from ignition.preparation.module_images import strip_debug
    from ignition.preparation.runtime_core import (
        Allocation,
        Argument,
        Kernel,
        Reference,
        Relocation,
        RuntimeCore,
        _Cuda,
    )

    lineinfo = lineinfo_flag == "1"
    cuda = _Cuda()
    cuda.call("cuInit", C.c_uint(0))
    device, context = C.c_int(), C.c_void_p()
    cuda.call("cuDeviceGet", C.byref(device), C.c_int(0))
    cuda.call("cuCtxCreate_v2", C.byref(context), C.c_uint(0), device)
    try:
        major, minor = C.c_int(), C.c_int()
        cuda.call("cuDeviceGetAttribute", C.byref(major), C.c_int(75), device)
        cuda.call("cuDeviceGetAttribute", C.byref(minor), C.c_int(76), device)
        arch = f"sm_{major.value}{minor.value}"

        cu_path = root / "blackwell_live.cu"
        cu_path.write_text(CUDA_SOURCE)
        cubin_path = root / "blackwell_live.cubin"
        cmd = ["nvcc", "--cubin", f"-arch={arch}"]
        if lineinfo:
            cmd.append("-lineinfo")
        cmd.extend([str(cu_path), "-o", str(cubin_path)])
        subprocess.run(cmd, check=True, timeout=60)

        raw_cubin = cubin_path.read_bytes()
        stripped_cubin = strip_debug(raw_cubin)

        n = 256
        in_bytes = struct.pack(f"<{n}f", *[float(i + 1) * 0.25 for i in range(n)])
        expected_bytes = _expected_live_kernel_outputs(n)

        module, function = C.c_void_p(), C.c_void_p()
        raw_buf = C.create_string_buffer(raw_cubin)
        cuda.call("cuModuleLoadData", C.byref(module), raw_buf)
        cuda.call("cuModuleGetFunction", C.byref(function), module, b"live_kernel")

        d_in, d_out = C.c_uint64(), C.c_uint64()
        cuda.call("cuMemAlloc_v2", C.byref(d_in), C.c_size_t(len(in_bytes)))
        cuda.call("cuMemAlloc_v2", C.byref(d_out), C.c_size_t(len(expected_bytes)))
        cuda.call("cuMemcpyHtoD_v2", d_in, C.create_string_buffer(in_bytes), C.c_size_t(len(in_bytes)))
        cuda.call("cuMemsetD8_v2", d_out, C.c_ubyte(0), C.c_size_t(len(expected_bytes)))

        count = C.c_int(n)
        arguments = (C.c_void_p * 3)(C.addressof(d_in), C.addressof(d_out), C.addressof(count))
        graph, node, executable = C.c_void_p(), C.c_void_p(), C.c_void_p()
        cuda.call("cuGraphCreate", C.byref(graph), C.c_uint(0))
        params = KernelParams(
            func=function.value,
            grid=(C.c_uint * 3)(1, 1, 1),
            block=(C.c_uint * 3)(n, 1, 1),
            shared=0,
            params=arguments,
        )
        cuda.call(
            "cuGraphAddKernelNode_v2",
            C.byref(node),
            graph,
            None,
            C.c_size_t(0),
            C.byref(params),
        )
        cuda.call("cuGraphInstantiateWithFlags", C.byref(executable), graph, C.c_uint64(0))
        graphs = {
            "live": SimpleNamespace(
                raw_cuda_graph=lambda g=graph: g.value,
                raw_cuda_graph_exec=lambda e=executable: e.value,
            )
        }
        core = RuntimeCore(
            allocations=[
                Allocation("input", d_in.value, len(in_bytes)),
                Allocation("output", d_out.value, len(expected_bytes), initialize="zero"),
            ],
            modules={"blackwell": cubin_path},
            kernels=[
                Kernel(
                    function.value,
                    "blackwell",
                    (
                        Argument(8, (Relocation(0, Reference("input")),)),
                        Argument(8, (Relocation(0, Reference("output")),)),
                        Argument(4),
                    ),
                )
            ],
        )
        core_path = root / "core"
        core.write(core_path, graphs, publisher=publisher(), server=server_config(root))

        expected_path = root / "expected.bin"
        expected_path.write_bytes(expected_bytes)
        pruned_dump_path = root / "pruned_exported.cubin"
        spec_path = root / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "core": str(core_path),
                    "output_allocation": "output",
                    "output_buffer": None,
                    "expected_output": str(expected_path),
                    "require_bounded_stack": True,
                    "require_mercury": True,
                    "require_pruned_mercury": True,
                    "max_single_module_bytes": len(stripped_cubin),
                    "forbidden_substring": "dead_kernel",
                    "dump_first_module": str(pruned_dump_path),
                }
            )
        )
        (root / "sizes.json").write_text(
            json.dumps(
                {
                    "arch": arch,
                    "lineinfo": lineinfo,
                    "raw_bytes": len(raw_cubin),
                    "stripped_bytes": len(stripped_cubin),
                }
            )
        )
    finally:
        cuda.call("cuCtxDestroy_v2", context)


def _direct_cu_module_load_and_execute(root: Path) -> None:
    from ignition.preparation.runtime_core import _Cuda

    pruned_cubin = (root / "pruned_exported.cubin").read_bytes()
    sizes = json.loads((root / "sizes.json").read_text())
    assert len(pruned_cubin) < sizes["stripped_bytes"]
    assert b".nv.capmerc.text.live_kernel" in pruned_cubin
    assert b".nv.merc.symtab" in pruned_cubin
    assert b"dead_kernel" not in pruned_cubin

    n = 256
    in_bytes = struct.pack(f"<{n}f", *[float(i + 1) * 0.25 for i in range(n)])
    expected_bytes = _expected_live_kernel_outputs(n)

    cuda = _Cuda()
    cuda.call("cuInit", C.c_uint(0))
    device, context = C.c_int(), C.c_void_p()
    cuda.call("cuDeviceGet", C.byref(device), C.c_int(0))
    cuda.call("cuCtxCreate_v2", C.byref(context), C.c_uint(0), device)
    try:
        module = C.c_void_p()
        pruned_buf = C.create_string_buffer(pruned_cubin)
        cuda.call("cuModuleLoadData", C.byref(module), pruned_buf)

        live_fn = C.c_void_p()
        cuda.call("cuModuleGetFunction", C.byref(live_fn), module, b"live_kernel")

        # Confirm dead_kernel was stripped from the loaded module (CUDA_ERROR_NOT_FOUND = 500).
        dead_fn = C.c_void_p()
        get_fn = cuda.lib.cuModuleGetFunction
        get_fn.restype = C.c_int
        status = get_fn(C.byref(dead_fn), module, b"dead_kernel")
        assert status == 500, f"expected CUDA_ERROR_NOT_FOUND (500) for dead_kernel, got {status}"

        d_in, d_out = C.c_uint64(), C.c_uint64()
        cuda.call("cuMemAlloc_v2", C.byref(d_in), C.c_size_t(len(in_bytes)))
        cuda.call("cuMemAlloc_v2", C.byref(d_out), C.c_size_t(len(expected_bytes)))
        cuda.call("cuMemcpyHtoD_v2", d_in, C.create_string_buffer(in_bytes), C.c_size_t(len(in_bytes)))
        cuda.call("cuMemsetD8_v2", d_out, C.c_ubyte(0), C.c_size_t(len(expected_bytes)))

        count = C.c_int(n)
        params = (C.c_void_p * 3)(C.addressof(d_in), C.addressof(d_out), C.addressof(count))
        cuda.call(
            "cuLaunchKernel",
            live_fn,
            C.c_uint(1),
            C.c_uint(1),
            C.c_uint(1),
            C.c_uint(n),
            C.c_uint(1),
            C.c_uint(1),
            C.c_uint(0),
            C.c_void_p(0),
            params,
            C.c_void_p(0),
        )
        cuda.call("cuCtxSynchronize")

        actual = C.create_string_buffer(len(expected_bytes))
        cuda.call("cuMemcpyDtoH_v2", actual, d_out, C.c_size_t(len(expected_bytes)))
        assert actual.raw == expected_bytes
        print(
            f"direct cuModuleLoadData + cuLaunchKernel OK ({sizes['arch']}, "
            f"lineinfo={sizes['lineinfo']}): raw={sizes['raw_bytes']} B -> "
            f"stripped={sizes['stripped_bytes']} B -> pruned={len(pruned_cubin)} B"
        )
    finally:
        cuda.call("cuCtxDestroy_v2", context)


@torch.no_grad()
def _prepare_cublaslt_core(root: Path) -> None:
    sys.path.insert(0, str(HELIOS_TESTS))
    from contextlib import nullcontext
    from fixture_frontend import server_config
    from signing import publisher
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import export_model

    torch.cuda.set_device(0)
    with ModuleImages() as images, CoreStorage() as storage:
        gen = torch.Generator(device="cpu").manual_seed(20261220)
        lhs = torch.randn((64, 128), generator=gen, dtype=torch.float16).cuda()
        rhs = torch.randn((128, 64), generator=gen, dtype=torch.float16).cuda()
        out = torch.zeros((64, 64), device="cuda", dtype=torch.float16)
        frame = torch.zeros(1, device="cuda", dtype=torch.int32)
        sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
        records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)

        def forward():
            torch.matmul(lhs, rhs, out=out)

        stream = torch.cuda.Stream()
        graphs, _ = capture_forwards(
            {"decode": forward},
            {"decode": GraphSignature("decode", 1, 1, ("lhs",))},
            session=SimpleNamespace(capture=nullcontext),
            device=0,
            stream=stream,
            pool=storage.graph_pool.id,
            warmup_storage=storage,
            retain_graphs=True,
            compile_decoder=False,
        )
        # Capture reference output from the exact same CUDA graph replay before export.
        out.zero_()
        graphs["decode"].replay()
        torch.cuda.synchronize()
        expected_bytes = out.detach().cpu().view(torch.uint8).numpy().tobytes()
        out.zero_()
        torch.cuda.synchronize()

        try:
            buffers = dict(
                lhs=lhs,
                rhs=rhs,
                out=out,
                frame_index=frame,
                submission_sequence=sequence,
                completion_records=records,
            )
            prepared = PreparedExecution(
                device=0,
                graphs=graphs,
                buffers=buffers,
                max_active=1,
                signatures={"decode": GraphSignature("decode", 1, 1, ("lhs",))},
                resources=(storage,),
            )
            prepared.server_config = server_config(root)
            prepared.core_data = None
            core_path = root / "core"
            export_model(prepared, images, storage, core_path, options={}, publisher=publisher())
        finally:
            graphs["decode"].reset()

        expected_path = root / "expected.bin"
        expected_path.write_bytes(expected_bytes)
        spec_path = root / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "core": str(core_path),
                    "output_allocation": None,
                    "output_buffer": "out",
                    "expected_output": str(expected_path),
                    "require_bounded_stack": False,
                    "require_mercury": True,
                    "require_pruned_mercury": True,
                    "max_single_module_bytes": None,
                    "forbidden_substring": None,
                    "dump_first_module": None,
                }
            )
        )


@pytest.mark.parametrize("lineinfo", [False, True], ids=["nodebug", "lineinfo"])
def test_pruned_blackwell_nvcc_mercury_cubin_loads_executes_and_replays_in_helios(
    tmp_path: Path, lineinfo: bool
) -> None:
    if _blackwell_sm_arch() is None:
        pytest.skip("requires a Blackwell (SM100+) CUDA GPU")
    _run_isolated("_prepare_and_verify_nvcc_case", tmp_path, "1" if lineinfo else "0")
    _run_helios_core_load_and_replay(tmp_path / "spec.json")
    _run_isolated("_direct_cu_module_load_and_execute", tmp_path)


def test_exported_blackwell_cublaslt_core_prunes_loads_and_replays_in_helios(
    tmp_path: Path,
) -> None:
    if _blackwell_sm_arch() is None:
        pytest.skip("requires a Blackwell (SM100+) CUDA GPU")
    _run_isolated("_prepare_cublaslt_core", tmp_path)
    _run_helios_core_load_and_replay(tmp_path / "spec.json")
