"""JIT-compilable, float64 Biot-Savart magnetic field kernels."""

from __future__ import annotations

from functools import lru_cache

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from scipy import constants as _scipy_constants

from ._device import _device_context, ensure_x64, jit, to_device_f64

_MU0_OVER_4PI = _scipy_constants.mu_0 / (4.0 * np.pi)

# Default tiling sizes for coil chunks, quadrature blocks, and point chunks.
COIL_CHUNK_SIZE = 64
QUADRATURE_BLOCK_SIZE = 64
POINT_CHUNK_SIZE = 256


def _slice_block(array: jax.Array, axis: int, start, size: int) -> jax.Array:
    zero = jnp.asarray(0, dtype=jnp.int64)
    starts = (zero,) * axis + (jnp.asarray(start, dtype=jnp.int64),) + (zero,) * (array.ndim - axis - 1)
    sizes = array.shape[:axis] + (size,) + array.shape[axis + 1 :]
    return lax.dynamic_slice(array, starts, sizes)


def _pairwise_sum_axis1(array: jax.Array) -> jax.Array:
    """Sum ``array`` along axis 1 using a fixed binary tree without transposing."""
    n = array.shape[1]
    if n == 0:
        return jnp.sum(array, axis=1)
    if n == 1:
        return array[:, 0, ...]
    pow2 = 1 << (n - 1).bit_length()
    reduced = array
    if pow2 > n:
        pad = jnp.zeros((array.shape[0], pow2 - n) + array.shape[2:], dtype=array.dtype)
        reduced = jnp.concatenate((array, pad), axis=1)
    while reduced.shape[1] > 1:
        pair_shape = (reduced.shape[0], reduced.shape[1] // 2, 2) + reduced.shape[2:]
        reduced = jnp.sum(jnp.reshape(reduced, pair_shape), axis=2)
    return reduced[:, 0, ...]


def _tree_add(left, right):
    return jax.tree.map(lambda a, b: a + b, left, right)


def _block_sum(arrays, *, axis: int, block_size: int, zero, reduce_block):
    """Sum block reductions of ``arrays`` along ``axis``; nonpositive size disables tiling."""
    count = arrays[0].shape[axis]
    if block_size <= 0 or count <= block_size:
        return reduce_block(*arrays)
    if count <= 2 * block_size:
        first = tuple(_slice_block(a, axis, 0, block_size) for a in arrays)
        second = tuple(_slice_block(a, axis, block_size, count - block_size) for a in arrays)
        return _tree_add(reduce_block(*first), reduce_block(*second))

    full_blocks, tail_size = divmod(count, block_size)

    def body(block_idx, acc):
        start = block_idx * block_size
        return _tree_add(acc, reduce_block(*(_slice_block(a, axis, start, block_size) for a in arrays)))

    total = lax.fori_loop(0, full_blocks, body, zero)
    if tail_size:
        tail = (slice(None),) * axis + (slice(full_blocks * block_size, None),)
        total = _tree_add(total, reduce_block(*(a[tail] for a in arrays)))
    return total


def _quadrature_block_sum(x, gammas, gammadashs, currents, *, block_size: int, integrand):
    """Return current-weighted quadrature sums as component-major scalars."""

    def block_sum(block_gammas, block_gammadashs):
        # Contract each block's per-coil sum with currents before any stack, add,
        # or 1/Q scale so XLA does not fuse a length-3 axis into the Q reduction
        # (`openxla/xla#52437`).
        return tuple(
            jnp.einsum(
                "c,c->",
                currents,
                _pairwise_sum_axis1(component),
                precision=lax.Precision.HIGHEST,
            )
            for component in integrand(x, block_gammas, block_gammadashs)
        )

    return _block_sum(
        (gammas, gammadashs),
        axis=1,
        block_size=block_size,
        zero=(jnp.zeros((), dtype=jnp.float64),) * 3,
        reduce_block=block_sum,
    )


def _point_chunk_reduce_many(arrays: tuple[jax.Array, ...], chunk_kernel, chunk_size: int):
    """Evaluate ``chunk_kernel(*chunks)`` along axis 0, optionally tiled by ``chunk_size``."""
    point_count = arrays[0].shape[0]
    if point_count == 0 or chunk_size <= 0 or point_count <= chunk_size:
        return chunk_kernel(*arrays)

    def update_slice(acc_tree, chunk_tree, start_idx):
        return jax.tree.map(
            lambda acc, upd: lax.dynamic_update_slice(
                acc,
                upd,
                (jnp.asarray(start_idx, dtype=jnp.int64),)
                + (jnp.asarray(0, dtype=jnp.int64),) * (acc.ndim - 1),
            ),
            acc_tree,
            chunk_tree,
        )

    full_chunks, tail_size = divmod(point_count, chunk_size)
    remat_chunk = jax.checkpoint(chunk_kernel)
    first = remat_chunk(*(_slice_block(a, 0, 0, chunk_size) for a in arrays))
    result = update_slice(
        jax.tree.map(lambda leaf: jnp.zeros((point_count,) + leaf.shape[1:], dtype=leaf.dtype), first),
        first,
        0,
    )

    def body(chunk_idx, acc):
        start = chunk_idx * chunk_size
        return update_slice(
            acc,
            remat_chunk(*(_slice_block(a, 0, start, chunk_size) for a in arrays)),
            start,
        )

    result = lax.fori_loop(1, full_chunks, body, result)
    if tail_size:
        tail_start = full_chunks * chunk_size
        result = update_slice(result, remat_chunk(*(a[tail_start:] for a in arrays)), tail_start)
    return result


def _point_chunk_reduce(points: jax.Array, chunk_kernel, chunk_size: int):
    """Evaluate ``chunk_kernel`` over points, optionally tiled by ``chunk_size``."""
    return _point_chunk_reduce_many((points,), chunk_kernel, chunk_size)


# Component-major integrands keep separate (C, Qb) arrays with no trailing length-3
# axis so XLA does not assign a minor length-3 layout inside the Q reduction (`openxla/xla#52437`).
def _biot_savart_B_integrand(x, gammas, gammadashs):
    rx = x[0] - gammas[..., 0]
    ry = x[1] - gammas[..., 1]
    rz = x[2] - gammas[..., 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv3 = r_inv * (r_inv * r_inv)
    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]
    return (
        (ty * rz - tz * ry) * r_inv3,
        (tz * rx - tx * rz) * r_inv3,
        (tx * ry - ty * rx) * r_inv3,
    )


def _biot_savart_B_vjp_points_integrand(x, v, gammas, gammadashs):
    """Pullback integrand of ``v . B(x)`` w.r.t. ``x`` via translation invariance ``d_x = -d_gamma``."""
    rx = x[0] - gammas[..., 0]
    ry = x[1] - gammas[..., 1]
    rz = x[2] - gammas[..., 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv2 = r_inv * r_inv
    r_inv3 = r_inv2 * r_inv
    tx, ty, tz = gammadashs[..., 0], gammadashs[..., 1], gammadashs[..., 2]
    vx, vy, vz = v[0], v[1], v[2]
    tr_dot_v = (ty * rz - tz * ry) * vx + (tz * rx - tx * rz) * vy + (tx * ry - ty * rx) * vz
    s = jnp.asarray(-3.0, dtype=jnp.float64) * tr_dot_v * r_inv3 * r_inv2
    return (
        (tz * vy - ty * vz) * r_inv3 + rx * s,
        (tx * vz - tz * vx) * r_inv3 + ry * s,
        (ty * vx - tx * vy) * r_inv3 + rz * s,
    )


def _biot_savart_B_vjp_coils_block(p_pts, p_v, g_blk, gd_blk):
    """Component-major minor-axis-P analytical VJP block for ``B`` w.r.t. coil arrays."""
    rx = p_pts[None, None, :, 0] - g_blk[:, :, None, 0]
    ry = p_pts[None, None, :, 1] - g_blk[:, :, None, 1]
    rz = p_pts[None, None, :, 2] - g_blk[:, :, None, 2]
    r_inv = lax.rsqrt(rx * rx + ry * ry + rz * rz)
    r_inv2 = r_inv * r_inv
    r_inv3 = r_inv2 * r_inv
    r_inv5_3 = jnp.asarray(3.0, dtype=jnp.float64) * r_inv3 * r_inv2

    vx = p_v[None, None, :, 0]
    vy = p_v[None, None, :, 1]
    vz = p_v[None, None, :, 2]

    tx = gd_blk[:, :, None, 0]
    ty = gd_blk[:, :, None, 1]
    tz = gd_blk[:, :, None, 2]

    # u_t = sum_p (r x v) / r^3; scalar triple product (t x r) . v == t . (r x v).
    rxv_x = ry * vz - rz * vy
    rxv_y = rz * vx - rx * vz
    rxv_z = rx * vy - ry * vx
    utx = jnp.sum(rxv_x * r_inv3, axis=2)
    uty = jnp.sum(rxv_y * r_inv3, axis=2)
    utz = jnp.sum(rxv_z * r_inv3, axis=2)

    s = (tx * rxv_x + ty * rxv_y + tz * rxv_z) * r_inv5_3
    ugx = jnp.sum((ty * vz - tz * vy) * r_inv3 + rx * s, axis=2)
    ugy = jnp.sum((tz * vx - tx * vz) * r_inv3 + ry * s, axis=2)
    ugz = jnp.sum((tx * vy - ty * vx) * r_inv3 + rz * s, axis=2)
    return (utx, uty, utz, ugx, ugy, ugz)


def _tile_coil_quad_vjp(
    point_arrays: tuple[jax.Array, ...],
    gammas: jax.Array,
    gammadashs: jax.Array,
    currents: jax.Array,
    *,
    coil_cs: int,
    quad_bs: int,
    point_bs: int,
    reduce_p_block,
):
    """Tile an analytical coil/quadrature VJP over ``(C, Q, P)`` with bounded temp memory.

    ``reduce_p_block(*p_chunks, g_blk, gd_blk)`` returns 6 component-major
    ``(Cb, Qb)`` arrays ``(utx, uty, utz, ugx, ugy, ugz)``. Current derivatives
    use Euler homogeneity ``sum_q gammadash . u_t`` (valid at ``currents == 0``).
    """
    n_coils, n_quad, _ = gammas.shape
    n_points = point_arrays[0].shape[0]
    if n_coils == 0 or n_quad == 0 or n_points == 0:
        return (
            jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
            jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
            jnp.zeros((n_coils,), dtype=jnp.float64),
        )

    scale = jnp.asarray(_MU0_OVER_4PI / n_quad, dtype=jnp.float64)

    def eval_tile(g_blk, gd_blk):
        c_b, q_b, _ = g_blk.shape
        zero = (jnp.zeros((c_b, q_b), dtype=jnp.float64),) * 6
        return _block_sum(
            point_arrays,
            axis=0,
            block_size=point_bs,
            zero=zero,
            reduce_block=lambda *p_chunks: reduce_p_block(*p_chunks, g_blk, gd_blk),
        )

    def unpack_tile(raw, gd_blk, curr_blk):
        curr_bc = curr_blk[:, None, None]
        gdx, gdy, gdz = gd_blk[:, :, 0], gd_blk[:, :, 1], gd_blk[:, :, 2]
        utx, uty, utz, ugx, ugy, ugz = raw
        ut = scale * jnp.stack((utx, uty, utz), axis=-1)
        ug = scale * jnp.stack((ugx, ugy, ugz), axis=-1)
        dc_inc = scale * jnp.sum(gdx * utx + gdy * uty + gdz * utz, axis=1)
        return (curr_bc * ug, curr_bc * ut, dc_inc)

    if (coil_cs <= 0 or n_coils <= coil_cs) and (quad_bs <= 0 or n_quad <= quad_bs):
        return unpack_tile(eval_tile(gammas, gammadashs), gammadashs, currents)

    acc0 = (
        jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
        jnp.zeros((n_coils, n_quad, 3), dtype=jnp.float64),
        jnp.zeros((n_coils,), dtype=jnp.float64),
    )
    zero64 = jnp.asarray(0, dtype=jnp.int64)
    c_full, c_tail = divmod(n_coils, coil_cs) if coil_cs > 0 else (0, n_coils)

    def process_c_slice(c_start, c_size, acc):
        g_c = _slice_block(gammas, 0, c_start, c_size)
        gd_c = _slice_block(gammadashs, 0, c_start, c_size)
        curr_c = _slice_block(currents, 0, c_start, c_size)
        q_full, q_tail = divmod(n_quad, quad_bs) if quad_bs > 0 else (0, n_quad)
        c_start64 = jnp.asarray(c_start, dtype=jnp.int64)

        def process_q_slice(q_start, q_size, q_acc):
            g_b = _slice_block(g_c, 1, q_start, q_size)
            gd_b = _slice_block(gd_c, 1, q_start, q_size)
            dg_t, dgd_t, dc_inc = unpack_tile(eval_tile(g_b, gd_b), gd_b, curr_c)
            q_start64 = jnp.asarray(q_start, dtype=jnp.int64)
            dg_a, dgd_a, dc_a = q_acc
            dg_a = lax.dynamic_update_slice(dg_a, dg_t, (c_start64, q_start64, zero64))
            dgd_a = lax.dynamic_update_slice(dgd_a, dgd_t, (c_start64, q_start64, zero64))
            dc_cur = lax.dynamic_slice(dc_a, (c_start64,), (c_size,))
            dc_a = lax.dynamic_update_slice(dc_a, dc_cur + dc_inc, (c_start64,))
            return (dg_a, dgd_a, dc_a)

        cur = acc
        if q_full > 0:
            cur = lax.fori_loop(0, q_full, lambda qi, a: process_q_slice(qi * quad_bs, quad_bs, a), cur)
        if q_tail > 0:
            cur = process_q_slice(q_full * quad_bs, q_tail, cur)
        return cur

    if c_full > 0:
        acc0 = lax.fori_loop(0, c_full, lambda ci, a: process_c_slice(ci * coil_cs, coil_cs, a), acc0)
    if c_tail > 0:
        acc0 = process_c_slice(c_full * coil_cs, c_tail, acc0)
    return acc0


def _coil_chunk_quad_sum(x, gammas, gammadashs, currents, *, coil_cs: int, quad_bs: int, integrand):
    """Evaluate a 3-component Biot-Savart integrand for one point over coil and quadrature tiles."""
    zero = jnp.zeros((3,), dtype=jnp.float64)
    if currents.shape[0] == 0 or gammas.shape[1] == 0:
        return zero

    def reduce_chunk(cg, cgd, cc):
        weighted = _quadrature_block_sum(x, cg, cgd, cc, block_size=quad_bs, integrand=integrand)
        return jnp.asarray(_MU0_OVER_4PI / cg.shape[1], dtype=jnp.float64) * jnp.stack(weighted)

    return _block_sum((gammas, gammadashs, currents), axis=0, block_size=coil_cs, zero=zero, reduce_block=reduce_chunk)


@lru_cache(maxsize=64)
def _make_kernel(coil_cs: int, quad_bs: int, point_cs: int):
    """Build and JIT-compile the Biot-Savart magnetic-field kernel for the requested tiling."""

    def eval_forward(points, gammas, gammadashs, currents):
        return _point_chunk_reduce(
            points,
            lambda chunk: jax.vmap(
                lambda x: _coil_chunk_quad_sum(
                    x, gammas, gammadashs, currents, coil_cs=coil_cs, quad_bs=quad_bs, integrand=_biot_savart_B_integrand
                )
            )(chunk),
            point_cs,
        )

    def eval_points_vjp(points, cotangent, gammas, gammadashs, currents):
        return _point_chunk_reduce_many(
            (points, cotangent),
            lambda p_chunk, v_chunk: jax.vmap(
                lambda x, v: _coil_chunk_quad_sum(
                    x,
                    gammas,
                    gammadashs,
                    currents,
                    coil_cs=coil_cs,
                    quad_bs=quad_bs,
                    integrand=lambda xx, bg, bgd: _biot_savart_B_vjp_points_integrand(xx, v, bg, bgd),
                )
            )(p_chunk, v_chunk),
            point_cs,
        )

    @jax.custom_vjp
    def kernel(points, gammas, gammadashs, currents):
        return eval_forward(points, gammas, gammadashs, currents)

    def kernel_fwd(points, gammas, gammadashs, currents):
        return eval_forward(points, gammas, gammadashs, currents), (points, gammas, gammadashs, currents)

    def kernel_bwd(res, cotangent):
        points, gammas, gammadashs, currents = res
        d_g, d_gd, d_curr = _tile_coil_quad_vjp(
            (points, cotangent),
            gammas,
            gammadashs,
            currents,
            coil_cs=coil_cs,
            quad_bs=quad_bs,
            point_bs=point_cs,
            reduce_p_block=_biot_savart_B_vjp_coils_block,
        )
        # XLA dead-code-eliminates d_points whenever points is non-differentiated.
        d_pts = eval_points_vjp(points, cotangent, gammas, gammadashs, currents)
        return (d_pts, d_g, d_gd, d_curr)

    kernel.defvjp(kernel_fwd, kernel_bwd)
    kernel.__name__ = "biotsavart_B_value"
    return jit(kernel)


def _get_kernel():
    return _make_kernel(COIL_CHUNK_SIZE, QUADRATURE_BLOCK_SIZE, POINT_CHUNK_SIZE)


def biot_savart_B(points, gammas, gammadashs, currents) -> jax.Array:
    r"""Evaluate the Biot-Savart magnetic field for one rectangular coil group.

    Computes the discretized Biot-Savart law (Jackson, *Classical Electrodynamics*, §5.2)
    over ``Q`` uniform samples of :math:`\phi \in [0, 1)` using CODATA 2022
    :math:`\mu_0` from ``scipy.constants.mu_0``:

    .. math::

        \mathbf{B}(\mathbf{x}) = \frac{\mu_0}{4\pi} \sum_{c=1}^{C} I_c \frac{1}{Q}
        \sum_{q=1}^{Q} \frac{\boldsymbol{\gamma}'_{c,q} \times (\mathbf{x} - \boldsymbol{\gamma}_{c,q})}
        {|\mathbf{x} - \boldsymbol{\gamma}_{c,q}|^3}.

    Evaluation on a filament point is singular. Reverse-mode AD (``jax.grad``,
    ``jax.value_and_grad``, ``jax.vjp``) uses an analytical ``jax.custom_vjp``
    pullback with bounded temporary memory; ``jax.jit``, ``jax.vmap``, and
    reverse-over-reverse HVPs are supported, while direct ``jax.jvp`` / ``jax.jacfwd``
    is unsupported (use ``jax.jacrev``).

    Args:
        points (array-like): Evaluation points, shape ``(P, 3)`` [m].
        gammas (array-like): Coil centerlines, shape ``(C, Q, 3)`` [m].
        gammadashs (array-like): Coil derivatives wrt normalized parameter, shape ``(C, Q, 3)`` [m].
        currents (array-like): Coil currents, shape ``(C,)`` [A].

    Returns:
        jax.Array: Magnetic field :math:`\mathbf{B}`, shape ``(P, 3)`` [T].
    """
    pts, g, gd, curr = (to_device_f64(a) for a in (points, gammas, gammadashs, currents))
    with _device_context(pts):
        return _get_kernel()(pts, g, gd, curr)


def group_coil_data(gammas_list, gammadashs_list, currents_list):
    """Group coils by quadrature node count while preserving public coil indices.

    Args:
        gammas_list (Sequence[array-like]): Per-coil positions, shapes ``(Q_i, 3)`` [m].
        gammadashs_list (Sequence[array-like]): Per-coil derivatives, shapes ``(Q_i, 3)`` [m].
        currents_list (Sequence[scalar]): Per-coil scalar currents [A].

    Returns:
        list[tuple[jax.Array, jax.Array, jax.Array, list[int]]]: Grouped
            ``(gammas, gammadashs, currents, indices)`` tuples ordered by first coil index.
    """
    ensure_x64()
    if not (len(gammas_list) == len(gammadashs_list) == len(currents_list)):
        raise ValueError("gammas_list, gammadashs_list, and currents_list must have equal length.")
    gammas = [to_device_f64(g) for g in gammas_list]
    gammadashs = [to_device_f64(gd) for gd in gammadashs_list]
    currents = [to_device_f64(c) for c in currents_list]

    indices_by_nquad: dict[int, list[int]] = {}
    for idx, gamma in enumerate(gammas):
        indices_by_nquad.setdefault(gamma.shape[0], []).append(idx)

    return [
        (
            jnp.stack([gammas[i] for i in indices]),
            jnp.stack([gammadashs[i] for i in indices]),
            jnp.stack([currents[i] for i in indices]),
            indices,
        )
        for indices in sorted(indices_by_nquad.values(), key=lambda grp: grp[0])
    ]
