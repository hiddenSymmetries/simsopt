"""Device resolution, float64 enforcement, safe host-to-device copies, and JIT wrapper."""

from __future__ import annotations

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np


def ensure_x64() -> None:
    """Enable 64-bit JAX floating-point precision without initializing XLA."""
    jax.config.update("jax_enable_x64", True)
    if not jax.config.values.get("jax_enable_x64"):
        raise RuntimeError(
            "JAX float64 precision (jax_enable_x64=True) could not be enabled."
        )


def _device_context(reference):
    """Keep constant-folded empty outputs on ``reference``'s concrete device."""
    if isinstance(reference, jax.Device):
        return jax.default_device(reference)
    if isinstance(reference, jax.Array) and not isinstance(reference, jax.core.Tracer):
        device = getattr(reference, "device", None)
        if isinstance(device, jax.Device):
            return jax.default_device(device)
        devices = reference.devices()
        if len(devices) == 1:
            return jax.default_device(next(iter(devices)))
    return contextlib.nullcontext()


def resolve_device(device=None) -> jax.Device | None:
    """Resolve ``None``, ``'cpu'``, ``'gpu'``, ``'cuda'``, or a ``jax.Device``.

    Args:
        device (str | jax.Device | None): Backend name (``'cpu'``, ``'gpu'``,
            ``'cuda'``), concrete ``jax.Device``, or ``None`` for JAX default.

    Returns:
        jax.Device | None: Resolved device handle, or ``None`` if unconstrained.
    """
    if device is None or isinstance(device, jax.Device):
        return device
    if isinstance(device, str):
        backend = device.lower()
        if backend not in ("cpu", "gpu", "cuda"):
            raise ValueError(
                f"Unknown device {device!r}; expected None, 'cpu', 'gpu', 'cuda', or jax.Device."
            )
        try:
            devices = jax.devices(backend)
        except RuntimeError as exc:
            raise RuntimeError(f"JAX backend {device!r} is unavailable.") from exc
        if not devices:
            raise RuntimeError(f"No JAX devices available for backend {device!r}.")
        return devices[0]
    raise ValueError(
        f"Invalid device {device!r}; expected None, 'cpu', 'gpu', 'cuda', or jax.Device."
    )


def _copy_numpy_leaves(arg):
    """Snapshot NumPy leaves before async dispatch, including registered PyTrees."""
    if type(arg) in (int, float, bool, str, bytes, type(None)) or isinstance(arg, jax.Array):
        return arg
    if isinstance(arg, np.ndarray):
        return np.array(arg, copy=True)
    leaves, treedef = jax.tree_util.tree_flatten(arg)
    if not any(isinstance(leaf, np.ndarray) for leaf in leaves):
        return arg
    return jax.tree_util.tree_unflatten(
        treedef,
        [np.array(leaf, copy=True) if isinstance(leaf, np.ndarray) else leaf for leaf in leaves],
    )


def to_device_f64(value, device=None) -> jax.Array:
    """Enable float64 and place ``value`` as a float64 ``jax.Array`` safely.

    Args:
        value (array-like): Input array, scalar, sequence, JAX array, or tracer.
        device (str | jax.Device | None): Optional target JAX placement.

    Returns:
        jax.Array: Float64 JAX array (or tracer) placed on ``device``.
    """
    ensure_x64()
    resolved = resolve_device(device)
    if isinstance(value, jax.core.Tracer):
        return value if value.dtype == jnp.float64 else jnp.asarray(value, dtype=jnp.float64)
    if isinstance(value, jax.Array):
        arr = jnp.asarray(value, dtype=jnp.float64)
        if resolved is not None and arr.device != resolved:
            arr = jax.device_put(arr, device=resolved)
        return arr
    if isinstance(value, (list, tuple)) and any(isinstance(x, jax.Array) for x in jax.tree.leaves(value)):
        arr = jnp.asarray(_copy_numpy_leaves(value), dtype=jnp.float64)
        if resolved is not None and not isinstance(arr, jax.core.Tracer) and arr.device != resolved:
            arr = jax.device_put(arr, device=resolved)
        return arr
    # Copy host buffers synchronously so later caller writes cannot race async JAX reads.
    copied = np.array(value, dtype=np.float64, copy=True)
    return jax.device_put(copied, device=resolved) if resolved is not None else jnp.asarray(copied, dtype=jnp.float64)


def jit(fun, **kwargs):
    """Wrap ``jax.jit``, snapshotting NumPy leaves before async dispatch.

    Kept local to ``simsopt.jax`` so standalone imports avoid ``simsopt.geo.jit``'s
    CPU platform lock while still exposing ``.lower`` for StableHLO inspection.

    Args:
        fun (Callable): Pure Python function to compile with ``jax.jit``.
        **kwargs: Keyword arguments forwarded to ``jax.jit``.

    Returns:
        Callable: Compiled callable copying NumPy leaves prior to execution.
    """
    compiled = jax.jit(fun, **kwargs)

    @functools.wraps(fun)
    def wrapped(*args, **kw):
        safe_args = tuple(_copy_numpy_leaves(a) for a in args)
        safe_kw = {k: _copy_numpy_leaves(v) for k, v in kw.items()} if kw else kw
        return compiled(*safe_args, **safe_kw)

    wrapped.lower = compiled.lower
    return wrapped
