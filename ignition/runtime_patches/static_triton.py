# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preserve Triton's launch-attribute ABI and atomic cubin reloads in static Inductor launchers."""

from contextlib import contextmanager
from functools import cached_property
import os
from pathlib import Path
import sys
import tempfile
import threading

from . import _replace


def write_cubin_atomic(path, data: bytes) -> None:
    """Publish cubin bytes via a unique sibling temp file and os.replace."""
    if not isinstance(data, bytes):
        raise TypeError(f"expected bytes for cubin payload, got {type(data).__name__}")
    target = Path(path)
    try:
        if target.read_bytes() == data:
            return
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(data)
        try:
            os.replace(tmp_path, target)
        except PermissionError:
            if sys.platform == "win32":
                try:
                    if target.read_bytes() == data:
                        tmp_path.unlink(missing_ok=True)
                        return
                except OSError:
                    pass
            raise
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

COOPERATIVE_GRID_POLICIES = ("clamp_largest_axis", "fixed")
_CAPTURE_COOPERATIVE_POLICIES_LOCAL = threading.local()


def _validate_cooperative_policy_args(policy: str, min_compute_sms: int | None) -> None:
    if policy not in COOPERATIVE_GRID_POLICIES:
        raise ValueError(f"unsupported cooperative_grid_policy {policy!r}")
    if min_compute_sms is not None:
        if type(min_compute_sms) is not int or min_compute_sms < 0:
            raise ValueError(
                f"cooperative min_compute_sms must be a nonnegative integer, got {min_compute_sms!r}"
            )
        if policy == "fixed" and min_compute_sms == 0:
            raise ValueError(
                "fixed cooperative_grid_policy requires a positive min_compute_sms or None"
            )


def _check_cooperative_policy_conflict(entry: dict[int, str], function: int, policy: str) -> None:
    previous = entry.get(function)
    if previous is not None and previous != policy:
        raise ValueError(
            f"conflicting cooperative_grid_policy for function {function:#x}: "
            f"{previous!r} vs {policy!r}"
        )


def declare_cooperative_grid_policy(policy: str, *, min_compute_sms: int | None = None):
    """Declare cooperative grid-scaling metadata on a Triton kernel or autotuner.

    Clamp-safe cooperative Triton kernels that size their work distribution from
    ``tl.num_programs(0)`` should declare ``policy="clamp_largest_axis"`` and,
    when applicable, their true minimum SM floor in ``min_compute_sms`` rather
    than inheriting the fail-closed ``"fixed"`` full-grid default.
    """
    _validate_cooperative_policy_args(policy, min_compute_sms)

    def _apply(target):
        seen: set[int] = set()
        current = target
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            setattr(current, "_flare_cooperative_grid_policy", policy)
            setattr(current, "_flare_cooperative_min_compute_sms", min_compute_sms)
            current = getattr(current, "fn", None)
        return target

    return _apply


def _declared_cooperative_grid_policy(kernel) -> tuple[str, int | None]:
    candidates = [getattr(kernel, "metadata", None)]
    src = getattr(kernel, "src", None)
    fn = getattr(src, "fn", None) if src is not None else None
    seen: set[int] = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        candidates.append(fn)
        fn = getattr(fn, "fn", None)
    for obj in candidates:
        if obj is None:
            continue
        policy = getattr(obj, "_flare_cooperative_grid_policy", None)
        if policy is not None:
            min_sms = getattr(obj, "_flare_cooperative_min_compute_sms", None)
            _validate_cooperative_policy_args(policy, min_sms)
            return policy, min_sms
        policy = getattr(obj, "cooperative_grid_policy", None)
        if policy is not None:
            min_sms = getattr(obj, "cooperative_min_compute_sms", None)
            _validate_cooperative_policy_args(policy, min_sms)
            return policy, min_sms
    return "fixed", None


@contextmanager
def track_capture_cooperative_policies():
    """Track per-function cooperative grid policies launched during graph capture."""
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_COOPERATIVE_POLICIES_LOCAL.stack = stack
    entry: dict[int, str] = {}
    stack.append(entry)
    succeeded = False
    try:
        yield entry
        succeeded = True
    finally:
        stack.pop()
    if succeeded and stack:
        parent = stack[-1]
        for function, policy in entry.items():
            _check_cooperative_policy_conflict(parent, function, policy)
        parent.update(entry)


def record_cooperative_grid_policy(function: int, policy: str) -> None:
    """Record a cooperative grid-scaling policy on any active capture tracker."""
    if policy not in COOPERATIVE_GRID_POLICIES:
        raise ValueError(f"unsupported cooperative_grid_policy {policy!r}")
    if type(function) is not int or function <= 0:
        raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    if not stack:
        return
    entry = stack[-1]
    _check_cooperative_policy_conflict(entry, function, policy)
    entry[function] = policy


def _has_active_cooperative_policy_tracker() -> bool:
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    return bool(stack)


def _has_active_min_compute_sms_tracker() -> bool:
    device_mod = sys.modules.get("b12x._lib.utils.device")
    if device_mod is None:
        return False
    local = getattr(device_mod, "_CAPTURE_MIN_COMPUTE_SMS_LOCAL", None)
    return bool(getattr(local, "stack", None))


def _query_cooperative_blocks_per_sm(function: int, block_threads: int, shared_bytes: int) -> int:
    from cuda.bindings import driver as cuda

    err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        cuda.CUfunction(int(function)),
        int(block_threads),
        int(shared_bytes),
    )
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        raise RuntimeError(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor failed for cooperative Triton kernel "
            f"(status={err}, blocks_per_sm={blocks_per_sm}, threads={block_threads}, shared={shared_bytes})"
        )
    return int(blocks_per_sm)


def record_cooperative_kernel_capture(
    function: int,
    *,
    policy: str,
    min_compute_sms: int | None = None,
    total_ctas: int | None = None,
    block_threads: int | None = None,
    shared_bytes: int | None = None,
    blocks_per_sm: int | None = None,
) -> None:
    """Record cooperative grid policy and minimum SM floor on active capture trackers.

    Callers must declare ``policy`` explicitly (``"clamp_largest_axis"`` or
    ``"fixed"``). When ``policy == "clamp_largest_axis"``, ``min_compute_sms``
    records only the kernel's explicit minimum SM floor (when positive) and
    never pins the graph to the export GPU's full SM count. When
    ``policy == "fixed"``, ``min_compute_sms`` must be a positive integer or
    ``None`` (in which case the floor defaults to
    ``ceil(total_ctas / blocks_per_sm)``).
    """
    _validate_cooperative_policy_args(policy, min_compute_sms)
    if type(function) is not int or function <= 0:
        raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
    if total_ctas is not None and (type(total_ctas) is not int or total_ctas <= 0):
        raise ValueError(f"cooperative total_ctas must be a positive integer, got {total_ctas!r}")
    policy_active = _has_active_cooperative_policy_tracker()
    min_sms_active = _has_active_min_compute_sms_tracker()
    if not policy_active and not min_sms_active:
        return
    if policy_active:
        _check_cooperative_policy_conflict(
            _CAPTURE_COOPERATIVE_POLICIES_LOCAL.stack[-1], function, policy
        )
    required_sms: int | None = None
    if min_sms_active:
        if min_compute_sms is not None:
            if min_compute_sms > 0:
                required_sms = min_compute_sms
        elif policy == "fixed":
            if total_ctas is None:
                raise ValueError(
                    "fixed cooperative capture requires positive total_ctas or explicit min_compute_sms"
                )
            resolved_bps = blocks_per_sm
            if resolved_bps is None:
                if block_threads is None or type(block_threads) is not int or block_threads <= 0:
                    raise ValueError(
                        f"fixed cooperative capture occupancy query requires positive integer block_threads, got {block_threads!r}"
                    )
                if shared_bytes is None or type(shared_bytes) is not int or shared_bytes < 0:
                    raise ValueError(
                        f"fixed cooperative capture occupancy query requires nonnegative integer shared_bytes, got {shared_bytes!r}"
                    )
                resolved_bps = _query_cooperative_blocks_per_sm(
                    function,
                    block_threads,
                    shared_bytes,
                )
            elif type(resolved_bps) is not int or resolved_bps <= 0:
                raise RuntimeError(
                    f"cooperative kernel has invalid occupancy blocks_per_sm={resolved_bps!r}"
                )
            required_sms = (total_ctas + resolved_bps - 1) // resolved_bps
    if policy_active:
        record_cooperative_grid_policy(function, policy)
    if required_sms is not None:
        from b12x._lib.utils.device import record_min_compute_sms

        record_min_compute_sms(required_sms)


def _record_cooperative_capture(self, function, grid_x, grid_y, grid_z) -> None:
    total_ctas = int(grid_x) * int(grid_y) * int(grid_z)
    if total_ctas <= 0:
        return
    policy = getattr(self, "cooperative_grid_policy", "fixed")
    min_sms = getattr(self, "cooperative_min_compute_sms", None)
    record_cooperative_kernel_capture(
        int(function),
        policy=policy,
        min_compute_sms=min_sms,
        total_ctas=total_ctas,
        block_threads=int(self.num_warps) * 32,
        shared_bytes=int(self.shared),
    )


def _attributes_launcher(self):
    from triton.backends.driver import expand_signature
    from triton.backends.nvidia.driver import (
        annotate_arguments,
        make_kernel_signature,
        wrap_handle_tensordesc,
    )
    from triton.runtime import driver

    launch = driver.active.utils.launch
    signature = dict(enumerate(self.runtime_signature))
    expanded = expand_signature(signature.values(), self.tensordesc_meta, "nvTmaDesc")
    return (
        wrap_handle_tensordesc(launch, signature, self.tensordesc_meta),
        annotate_arguments(expanded),
        make_kernel_signature(expanded),
    )


def _run_launch_attributes(self, function, grid_x, grid_y, grid_z, stream, args, cooperative, pdl):
    if len(args) != len(self.runtime_signature):
        raise AssertionError(f"Expected {len(self.runtime_signature)} args, got {len(args)}")
    launch, annotations, signature = self._attributes_launcher
    # Triton's launcher appends both null scratch arguments. Positions six and
    # seven of its ABI carry the cooperative and programmatic-stream-serialization
    # launch attributes that the static C launcher cannot express.
    launch(
        grid_x, grid_y, grid_z, stream, function, cooperative, pdl,
        (self.num_warps, 1, self.shared), None, None, None, None, None,
        annotations, signature, args,
    )
    if cooperative:
        _record_cooperative_capture(self, function, grid_x, grid_y, grid_z)


def _cuda_getstate(self):
    from torch._inductor.runtime.static_triton_launcher import StaticallyLaunchedTritonKernel

    state = StaticallyLaunchedTritonKernel.__getstate__(self)
    state.pop("_attributes_launcher", None)
    return state


def replacements():
    from torch._inductor.runtime.static_triton_launcher import (
        StaticallyLaunchedCudaKernel,
        StaticallyLaunchedTritonKernel,
    )
    from torch._inductor.runtime.triton_heuristics import (
        CachingAutotuner,
        StaticTritonCompileResult,
    )

    initialize = _replace(StaticallyLaunchedTritonKernel.__init__, (
        (
            '    self.tensordesc_meta = getattr(kernel.metadata, "tensordesc_meta", None)\n'
            '    self._has_tensordesc = False\n',
            '    self.tensordesc_meta = getattr(kernel.metadata, "tensordesc_meta", None)\n'
            '    self.launch_cooperative_grid = getattr(kernel.metadata, "launch_cooperative_grid", False)\n'
            '    self.launch_pdl = getattr(kernel.metadata, "launch_pdl", False)\n'
            '    from ignition.runtime_patches.static_triton import _declared_cooperative_grid_policy\n'
            '    self.cooperative_grid_policy, self.cooperative_min_compute_sms = _declared_cooperative_grid_policy(kernel)\n'
            '    self._has_tensordesc = False\n',
        ),
    ), allow_applied=True)
    argument_types = _replace(StaticallyLaunchedTritonKernel.arg_ty_from_signature, (
        (
            '    self.full_constexprs = constants\n'
            '    # Despite requiring them to be passed in, the triton CUDA launcher\n',
            '    self.full_constexprs = constants\n'
            '    self.runtime_signature = tuple(\n'
            '        signature[i] for i in sorted(signature)\n'
            '        if signature[i] != "constexpr" and i not in constants\n'
            '    )\n'
            '    # Despite requiring them to be passed in, the triton CUDA launcher\n',
        ),
    ), allow_applied=True)
    run = _replace(StaticallyLaunchedTritonKernel.run, (
        (
            '    # Get rid of constants before passing to cubin launcher\n'
            '\n'
            '    if self._has_tensordesc:\n',
            '    # Get rid of constants before passing to cubin launcher\n'
            '\n'
            '    cooperative = getattr(self, "launch_cooperative_grid", False)\n'
            '    pdl = getattr(self, "launch_pdl", False)\n'
            '    if cooperative or pdl:\n'
            '        self._run_launch_attributes(function, grid_x, grid_y, grid_z, stream, args,\n'
            '                                    cooperative, pdl)\n'
            '        return\n'
            '\n'
            '    if self._has_tensordesc:\n',
        ),
    ), allow_applied=True)
    fast_launcher = _replace(CachingAutotuner._build_fast_launcher, (
        (
            '        kernel = runner.__self__\n'
            '        # compile-on-one-rank kernels keep their loaded handles per device, so\n',
            '        kernel = runner.__self__\n'
            '        # The fast launch ABI cannot retain cooperative or PDL launch attributes.\n'
            '        if getattr(kernel, "launch_cooperative_grid", False) or getattr(\n'
            '            kernel, "launch_pdl", False\n'
            '        ):\n'
            '            return None\n'
            '        # compile-on-one-rank kernels keep their loaded handles per device, so\n',
        ),
    ), allow_applied=True)
    can_launch = _replace(StaticTritonCompileResult.can_statically_launch, (
        ('@staticmethod\n', ''),
        (
            '        if getattr(kernel.metadata, "launch_pdl", False) or getattr(\n'
            '            kernel.metadata, "launch_cooperative_grid", False\n'
            '        ):\n'
            '            raise CannotStaticallyLaunchKernel(\n'
            '                "static launch does not support launch attributes"\n'
            '            )\n',
            '        if (getattr(kernel.metadata, "launch_cooperative_grid", False) or getattr(kernel.metadata, "launch_pdl", False)) and (\n'
            '            triton_meta.get("device_type") != "cuda" or torch.version.hip\n'
            '        ):\n'
            '            raise CannotStaticallyLaunchKernel(\n'
            '                "static launch attributes require CUDA"\n'
            '            )\n',
        ),
        (
            'f"{kernel.src.fn.__name__}{binary_ext}"',
            'f"{kernel.src.fn.__name__[:150]}{binary_ext}"',
        ),
    ), allow_applied=True)
    reload_path = _replace(StaticTritonCompileResult.reload_cubin_path, (
        (
            'f"{self.kernel.name}{binary_ext}"',
            'f"{self.kernel.name[:150]}{binary_ext}"',
        ),
    ), allow_applied=True)
    reload_from_raw = _replace(StaticallyLaunchedTritonKernel.reload_cubin_from_raw, (
        (
            '        os.makedirs(os.path.dirname(filepath), exist_ok=True)\n'
            '        with open(filepath, "wb") as f:\n'
            '            f.write(self.cubin_raw)\n'
            '            self.cubin_path = filepath  # pyre-ignore\n',
            '        from ignition.runtime_patches.static_triton import write_cubin_atomic\n'
            '\n'
            '        write_cubin_atomic(filepath, self.cubin_raw)\n'
            '        self.cubin_path = filepath  # pyre-ignore\n',
        ),
    ), allow_applied=True)
    agnostic_cubin_path = _replace(StaticallyLaunchedTritonKernel._agnostic_cubin_path, (
        (
            '    os.makedirs(os.path.dirname(self.cubin_path), exist_ok=True)\n'
            '    with open(self.cubin_path, "wb") as f:\n'
            '        f.write(self.cubin_raw)\n',
            '    from ignition.runtime_patches.static_triton import write_cubin_atomic\n'
            '\n'
            '    write_cubin_atomic(self.cubin_path, self.cubin_raw)\n',
        ),
    ), allow_applied=True)
    return [
        (StaticallyLaunchedTritonKernel, '__init__', initialize),
        (StaticallyLaunchedTritonKernel, 'arg_ty_from_signature', argument_types),
        (StaticallyLaunchedTritonKernel, 'run', run),
        (StaticallyLaunchedTritonKernel, 'reload_cubin_from_raw', reload_from_raw),
        (StaticallyLaunchedTritonKernel, '_agnostic_cubin_path', agnostic_cubin_path),
        (StaticallyLaunchedCudaKernel, '_attributes_launcher', cached_property(_attributes_launcher)),
        (StaticallyLaunchedCudaKernel, '_run_launch_attributes', _run_launch_attributes),
        (StaticallyLaunchedCudaKernel, '__getstate__', _cuda_getstate),
        (CachingAutotuner, '_build_fast_launcher', fast_launcher),
        (StaticTritonCompileResult, 'can_statically_launch', staticmethod(can_launch)),
        (StaticTritonCompileResult, 'reload_cubin_path', reload_path),
    ]
