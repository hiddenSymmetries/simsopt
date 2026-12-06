"""Physics-first unittest suite for simsopt.jax.biotsavart kernels and device handling."""

from dataclasses import dataclass
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from scipy import constants as scipy_constants
import sympy as sp

from simsopt.field import BiotSavart, Coil, Current
from simsopt.geo import CurveXYZFourier, create_equally_spaced_curves
import simsopt.jax
from simsopt.jax import biot_savart_B, ensure_x64, group_coil_data, resolve_device
from simsopt.jax._device import (
    _copy_numpy_leaves,
    _device_context,
    jit,
    to_device_f64,
)


def _make_aligned_buffer(shape) -> np.ndarray:
    """Return a 64-byte aligned float64 array (read zero-copy by CPU JAX device_put)."""
    size = int(np.prod(shape))
    storage = np.empty(size + 8, dtype=np.float64)
    start = (-storage.ctypes.data % 64) // storage.itemsize
    return storage[start : start + size].reshape(shape)


@jax.tree_util.register_pytree_node_class
@dataclass
class _RegisteredParams:
    """Registered JAX PyTree dataclass wrapping a NumPy array."""

    values: np.ndarray
    label: str = "params"

    def tree_flatten(self):
        return (self.values,), self.label

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(children[0], aux_data)


@jax.tree_util.register_pytree_node_class
class _RegisteredFloatParams(float):
    """Registered JAX PyTree subclass of float holding a NumPy leaf."""

    def __new__(cls, value: float, buf: np.ndarray):
        obj = super().__new__(cls, value)
        obj.buf = buf
        return obj

    def tree_flatten(self):
        return (self.buf,), float(self)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(aux_data, children[0])


class _OpaqueParams:
    """Unregistered opaque object used to verify tree mapping leaves it untouched."""

    def __init__(self, values):
        self.values = values


class BiotSavartKernelTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.curves = create_equally_spaced_curves(
            2, 3, stellsym=True, R0=1.0, R1=0.4, order=2, numquadpoints=40
        )
        for curve in self.curves:
            curve.x = curve.x + 0.02 * rng.standard_normal(curve.x.size)
        self.points_cyl = np.column_stack(
            (rng.uniform(0.9, 1.1, 7), rng.uniform(-7.0, 7.0, 7), rng.uniform(-0.1, 0.1, 7))
        )
        r, phi, z = self.points_cyl.T
        self.points = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))

    def _assert_taylor_2nd_order(self, eval_at, slope, eps_values, *, final_rtol=None):
        """Assert O(eps^2) central-difference convergence to slope across decreasing step sizes."""
        err = np.inf
        for eps in eps_values:
            new_err = float(np.max(np.abs((eval_at(eps) - eval_at(-eps)) / (2.0 * eps) - slope)))
            self.assertLess(new_err, 0.3 * err)
            err = new_err
        if final_rtol is not None:
            self.assertLess(err, final_rtol * abs(float(slope)))

    def test_circular_loop_on_axis_analytic(self):
        """Circular loop on-axis B_z matches closed-form Biot-Savart and SymPy integral."""
        radius, current = 1.3, 2e5
        curve = CurveXYZFourier(64, 1)
        curve.set("xc(1)", radius)
        curve.set("ys(1)", radius)
        z_vals = np.array([-2.0, -0.4, 0.0, 0.25, 3.0])
        points = np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), z_vals))

        t_sym, z_sym = sp.symbols("t z", real=True)
        gamma_sym = sp.Matrix([radius * sp.cos(2 * sp.pi * t_sym), radius * sp.sin(2 * sp.pi * t_sym), 0])
        diff_sym = sp.Matrix([0, 0, z_sym]) - gamma_sym
        integrand_z = sp.simplify(gamma_sym.diff(t_sym).cross(diff_sym)[2] / diff_sym.norm() ** 3)
        mu0 = scipy_constants.mu_0
        expected_Bz = np.array([float((mu0 / (4.0 * np.pi)) * current * integrand_z.subs(z_sym, zv)) for zv in z_vals])
        analytic_Bz = mu0 * current * radius**2 / (2.0 * (radius**2 + z_vals**2) ** 1.5)
        np.testing.assert_allclose(expected_Bz, analytic_Bz, rtol=1e-14, atol=0)

        expected_cart = np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), analytic_Bz))
        B_pure = biot_savart_B(
            points, curve.gamma()[None, ...], curve.gammadash()[None, ...], np.array([current])
        )
        np.testing.assert_allclose(B_pure, expected_cart, rtol=1e-14, atol=1e-14 * analytic_Bz.max())

    def test_group_coil_data_mixed_nquad_and_tiling_matches_native(self):
        """group_coil_data batches mixed quadrature counts and chunked biot_savart_B matches native."""
        rng = np.random.default_rng(7)
        coils = []
        for idx, nq in enumerate((12, 32, 12, 70)):
            curve = CurveXYZFourier(nq, 2)
            for dof, val in (("xc(0)", 1.0 + 0.1 * idx), ("xc(1)", 0.3), ("ys(1)", 0.3), ("zs(2)", 0.05)):
                curve.set(dof, val)
            coils.append(Coil(curve, Current((-1) ** idx * (1e4 + 5e3 * idx))))

        groups = group_coil_data(
            [c.curve.gamma() for c in coils],
            [c.curve.gammadash() for c in coils],
            [c.current.get_value() for c in coils],
        )
        self.assertEqual([indices for _, _, _, indices in groups], [[0, 2], [1], [3]])
        self.assertEqual(group_coil_data([], [], []), [])
        with self.assertRaises(ValueError):
            group_coil_data([coils[0].curve.gamma()], [], [])

        pts = rng.uniform(-0.3, 0.3, size=(5, 3))
        B_jax = sum(np.asarray(biot_savart_B(pts, g, gd, c)) for g, gd, c, _ in groups)
        np.testing.assert_allclose(B_jax, BiotSavart(coils).set_points(pts).B(), rtol=1e-13, atol=1e-14)

        # Exercise multi-chunk paths (points, coils, quadrature blocks) against native.
        big_pts = rng.uniform(-0.2, 0.2, size=(1027, 3))
        with mock.patch.object(simsopt.jax.biotsavart, "COIL_CHUNK_SIZE", 1), mock.patch.object(
            simsopt.jax.biotsavart, "QUADRATURE_BLOCK_SIZE", 16
        ), mock.patch.object(simsopt.jax.biotsavart, "POINT_CHUNK_SIZE", 256):
            B_chunked = sum(np.asarray(biot_savart_B(big_pts, g, gd, c)) for g, gd, c, _ in groups)
        np.testing.assert_allclose(B_chunked, BiotSavart(coils).set_points(big_pts).B(), rtol=1e-13, atol=1e-14)

    def test_device_validation_and_typed_transfers(self):
        """Device validation, float64 transfers, and ensure_x64 guard behave as expected."""
        for bad in ("tpu", "invalid", 123):
            with self.subTest(bad_device=bad), self.assertRaises(ValueError):
                resolve_device(bad)

        self.assertEqual(to_device_f64([1.0, 2.0], device="cpu").dtype, jnp.float64)

        # Mixed [jax.Array, aligned NumPy] sequence snapshots the NumPy leaf before async stack.
        mixed_buf = _make_aligned_buffer((4096,))
        mixed_buf[:] = np.arange(4096.0)
        mixed_placed = to_device_f64([jnp.zeros(4096, dtype=jnp.float64), mixed_buf], device="cpu")
        mixed_buf[:] = -999.0
        np.testing.assert_array_equal(np.asarray(mixed_placed)[1], np.arange(4096.0))

        fake_config = mock.Mock(values={"jax_enable_x64": False})
        with mock.patch.object(simsopt.jax._device.jax, "config", fake_config):
            with self.assertRaises(RuntimeError):
                ensure_x64()

    def test_fresh_process_isolation_and_standalone_x64(self):
        """Importing core simsopt stays isolated; standalone simsopt.jax enables float64 without simsopt.geo or field."""
        env = {**os.environ, "JAX_PLATFORMS": "cpu"}

        iso_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys, simsopt, jax; "
                "print(json.dumps({'has_jax_pkg': 'simsopt.jax' in sys.modules, "
                "'has_geo': any(k.startswith('simsopt.geo') for k in sys.modules), "
                "'has_mpi': 'mpi4py.MPI' in sys.modules, "
                "'x64': bool(jax.config.values['jax_enable_x64'])}))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        iso = json.loads(iso_proc.stdout.strip().splitlines()[-1])
        self.assertEqual(iso, {"has_jax_pkg": False, "has_geo": False, "has_mpi": False, "x64": False})

        standalone_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys, numpy as np, simsopt.jax; "
                "theta = np.linspace(0.0, 2*np.pi, 64, endpoint=False); "
                "g = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))[None]; "
                "gd = 2*np.pi*np.column_stack((-np.sin(theta), np.cos(theta), np.zeros_like(theta)))[None]; "
                "b = simsopt.jax.biot_savart_B(np.array([[0.0, 0.0, 0.5]]), g, gd, np.array([1e5])); "
                "print(json.dumps({'has_geo': any(k.startswith('simsopt.geo') for k in sys.modules), "
                "'has_field': any(k.startswith('simsopt.field') for k in sys.modules), "
                "'has_mpi': 'mpi4py.MPI' in sys.modules, "
                "'dtype': str(b.dtype), 'bz': float(b[0, 2])}))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        standalone = json.loads(standalone_proc.stdout.strip().splitlines()[-1])
        for flag in ("has_geo", "has_field", "has_mpi"):
            self.assertFalse(standalone[flag], msg=flag)
        self.assertEqual(standalone["dtype"], "float64")
        np.testing.assert_allclose(standalone["bz"], scipy_constants.mu_0 * 1e5 / (2.0 * 1.25**1.5), rtol=1e-13)

        # Missing GPU backend raises RuntimeError explicitly on CPU-only JAX.
        gpu_err_proc = subprocess.run(
            [sys.executable, "-c", "from simsopt.jax import resolve_device; resolve_device('gpu')"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(gpu_err_proc.returncode, 0)
        self.assertIn("RuntimeError", gpu_err_proc.stderr)

    def test_imports_do_not_initialize_xla_with_invalid_platform(self):
        """Fresh simsopt.jax import preserves JAX platform settings without initializing XLA."""
        env = {k: v for k, v in os.environ.items() if k not in ("JAX_PLATFORMS", "JAX_PLATFORM_NAME")}
        env["JAX_PLATFORM_NAME"] = "tpu"
        script = (
            "import json, sys, jax; sys.modules['desc'] = None; import simsopt.jax; "
            "from jax._src import xla_bridge; "
            "fn = getattr(xla_bridge, 'backends_are_initialized', None); "
            "init = fn() if callable(fn) else bool(getattr(xla_bridge, '_backends', ())); "
            "print(json.dumps({'initialized': bool(init), 'platform': jax.config.values.get('jax_platform_name', '')}))"
        )
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertFalse(data["initialized"])
        self.assertEqual(data["platform"], "tpu")

    def test_on_device_kernels_do_not_transfer_host_data(self):
        """On-device kernels and transfers run under transfer_guard('disallow') without host-to-device copies."""
        device = resolve_device("cpu")
        gamma, gammadash, current = (
            self.curves[0].gamma()[None, ...],
            self.curves[0].gammadash()[None, ...],
            np.array([1e5]),
        )
        expected_b = biot_savart_B(self.points, gamma, gammadash, current)
        points, g, gd, curr = (jax.device_put(a, device) for a in (self.points, gamma, gammadash, current))
        grad_fn = jax.jit(
            jax.grad(lambda p, gg, ggd, cc: 0.5 * jnp.sum(biot_savart_B(p, gg, ggd, cc) ** 2), argnums=(1, 2, 3))
        )
        with jax.transfer_guard("disallow"):
            placed = to_device_f64(points, device=device)
            actual_b = biot_savart_B(points, g, gd, curr)
            actual_grad = grad_fn(points, g, gd, curr)
        np.testing.assert_array_equal(placed, self.points)
        np.testing.assert_allclose(actual_b, expected_b, rtol=1e-13, atol=1e-14)
        self.assertEqual([a.shape for a in actual_grad], [gamma.shape, gammadash.shape, current.shape])

    def test_jit_snapshots_numpy_pytree_leaves(self):
        """jit snapshots registered-PyTree NumPy leaves before dispatch while leaving opaque objects untouched."""
        aligned = _make_aligned_buffer((4096,))
        aligned[:] = np.arange(4096.0)
        params = _RegisteredParams(aligned)

        copied = _copy_numpy_leaves(params)
        self.assertIsInstance(copied, _RegisteredParams)
        self.assertIsNot(copied.values, aligned)
        aligned[:] = -1.0
        np.testing.assert_array_equal(copied.values, np.arange(4096.0))

        compiled = jit(lambda p: p.values * 2.0)
        aligned[:] = np.arange(4096.0)
        result = compiled(params)
        aligned[:] = -2.0
        np.testing.assert_array_equal(result, 2.0 * np.arange(4096.0))

        aligned[:] = np.arange(4096.0)
        static_result = jit(lambda p, scale: p.values * scale, static_argnums=1)(params, 3)
        np.testing.assert_array_equal(static_result, 3.0 * np.arange(4096.0))

        opaque = _OpaqueParams(np.ones(4))
        for passthrough in (opaque, None):
            self.assertIs(_copy_numpy_leaves(passthrough), passthrough)
        self.assertEqual(_copy_numpy_leaves(7), 7)

        sub_buf = _make_aligned_buffer((16,))
        sub_buf[:] = np.arange(16.0)
        sub_copied = _copy_numpy_leaves(_RegisteredFloatParams(1.5, sub_buf))
        self.assertIsNot(sub_copied.buf, sub_buf)
        sub_buf[:] = -5.0
        np.testing.assert_array_equal(sub_copied.buf, np.arange(16.0))

    def test_device_context_shared_and_device_aware(self):
        """_device_context places new outputs on the reference device even when jax_default_device differs."""
        device = resolve_device("cpu")
        self.assertIs(simsopt.jax.biotsavart._device_context, _device_context)
        for target in (device, jax.device_put(self.points, device)):
            with self.subTest(target=type(target).__name__):
                with _device_context(target):
                    self.assertEqual(jnp.zeros(1).device, device)
        for fallback in (None, object(), np.zeros(3)):
            with self.subTest(fallback=type(fallback).__name__):
                with _device_context(fallback):
                    self.assertIsInstance(jnp.zeros(1).device, jax.Device)

        two_dev_env = {**os.environ, "JAX_PLATFORMS": "cpu"}
        two_dev_env["XLA_FLAGS"] = (
            two_dev_env.get("XLA_FLAGS", "").strip() + " --xla_force_host_platform_device_count=2"
        ).strip()
        two_dev_script = (
            "import jax, jax.numpy as jnp, numpy as np\n"
            "from simsopt.jax._device import _device_context\n"
            "dev0, dev1 = jax.devices('cpu')[:2]\n"
            "jax.config.update('jax_default_device', dev0)\n"
            "for ref in (dev1, jax.device_put(np.zeros(1), dev1)):\n"
            "    with _device_context(ref):\n"
            "        out = jnp.zeros(1)\n"
            "    if out.device != dev1:\n"
            "        raise SystemExit(f'expected {dev1}, got {out.device}')\n"
        )
        proc = subprocess.run([sys.executable, "-c", two_dev_script], env=two_dev_env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_biot_savart_B_custom_vjp_grads_vmap_hvp_and_boundaries(self):
        """biot_savart_B analytical custom_vjp matches Taylor/FD across all args, I=0, empty shapes, vmap, and HVP."""
        rng = np.random.default_rng(19)
        g = np.stack([c.gamma() for c in self.curves])
        gd = np.stack([c.gammadash() for c in self.curves])
        curr = np.array([1.2e5, 0.0], dtype=np.float64)  # Exercise I=0 Euler homogeneity.
        pts = self.points
        v = rng.standard_normal(pts.shape)

        def scalar_obj(p, gg, ggd, cc):
            return jnp.sum(v * biot_savart_B(p, gg, ggd, cc))

        dp, dg, dgd, dc = jax.jit(jax.grad(scalar_obj, argnums=(0, 1, 2, 3)))(pts, g, gd, curr)
        hp, hg, hgd = (1e-2 * rng.standard_normal(a.shape) for a in (pts, g, gd))
        hc = np.array([1e3, 1e3], dtype=np.float64)
        slope = float(jnp.sum(dp * hp) + jnp.sum(dg * hg) + jnp.sum(dgd * hgd) + jnp.sum(dc * hc))
        self._assert_taylor_2nd_order(
            lambda eps: float(scalar_obj(pts + eps * hp, g + eps * hg, gd + eps * hgd, curr + eps * hc)),
            slope,
            0.5 ** np.arange(3, 10),
            final_rtol=1e-8,
        )

        # At I=0, d_gammas[1] and d_gammadashs[1] vanish while d_currents[1] stays non-zero.
        np.testing.assert_array_equal(np.asarray(dg[1]), np.zeros_like(g[1]))
        np.testing.assert_array_equal(np.asarray(dgd[1]), np.zeros_like(gd[1]))
        self.assertGreater(abs(float(dc[1])), 0.0)

        # Multi-chunk VJP matches unchunked VJP across coil, quadrature, and point tiles (including points pullback).
        big_pts = rng.uniform(-0.2, 0.2, size=(300, 3))
        big_v = rng.standard_normal(big_pts.shape)
        g3, gd3 = np.concatenate([g, g[:1] + 0.05]), np.concatenate([gd, gd[:1]])
        curr3 = np.array([1.2e5, 0.0, -7e4], dtype=np.float64)
        grad_all = jax.grad(lambda p_, gg, ggd, cc: jnp.sum(big_v * biot_savart_B(p_, gg, ggd, cc)), argnums=(0, 1, 2, 3))
        with mock.patch.object(simsopt.jax.biotsavart, "COIL_CHUNK_SIZE", 0), mock.patch.object(
            simsopt.jax.biotsavart, "QUADRATURE_BLOCK_SIZE", 0
        ), mock.patch.object(simsopt.jax.biotsavart, "POINT_CHUNK_SIZE", 0):
            ref_grads = grad_all(big_pts, g3, gd3, curr3)
        with mock.patch.object(simsopt.jax.biotsavart, "COIL_CHUNK_SIZE", 2), mock.patch.object(
            simsopt.jax.biotsavart, "QUADRATURE_BLOCK_SIZE", 16
        ), mock.patch.object(simsopt.jax.biotsavart, "POINT_CHUNK_SIZE", 64):
            chk_grads = grad_all(big_pts, g3, gd3, curr3)
        for chk, ref in zip(chk_grads, ref_grads):
            np.testing.assert_allclose(chk, ref, rtol=1e-13, atol=1e-14)

        # vmap over forward and reverse passes (coils and points), plus reverse-over-reverse HVP.
        g_bat, gd_bat = jnp.stack([g, g + 0.01]), jnp.stack([gd, gd * 1.02])
        c_bat = jnp.stack([curr, np.array([8e4, -3e4])])
        vmapped_b = jax.jit(jax.vmap(biot_savart_B, in_axes=(None, 0, 0, 0)))(pts, g_bat, gd_bat, c_bat)
        loss_coils = lambda gg, ggd, cc: 0.5 * jnp.sum(biot_savart_B(pts, gg, ggd, cc) ** 2)
        vmapped_g = jax.jit(jax.vmap(jax.grad(loss_coils, argnums=(0, 1, 2))))(g_bat, gd_bat, c_bat)
        pts_bat = jnp.stack([pts, pts + 0.02])
        loss_pts = lambda p_: 0.5 * jnp.sum(biot_savart_B(p_, g, gd, curr) ** 2)
        vmapped_gp = jax.jit(jax.vmap(jax.grad(loss_pts)))(pts_bat)
        for idx in range(2):
            np.testing.assert_allclose(vmapped_b[idx], biot_savart_B(pts, g_bat[idx], gd_bat[idx], c_bat[idx]), rtol=1e-14)
            single_g = jax.grad(loss_coils, argnums=(0, 1, 2))(g_bat[idx], gd_bat[idx], c_bat[idx])
            for a, b in zip(vmapped_g, single_g):
                np.testing.assert_allclose(a[idx], b, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(vmapped_gp[idx], jax.grad(loss_pts)(pts_bat[idx]), rtol=1e-13, atol=1e-14)

        def hvp_rev_rev(gg, ggd, cc):
            def inner(a, b, c):
                ga, gb, gc = jax.grad(loss_coils, argnums=(0, 1, 2))(a, b, c)
                return jnp.sum(ga * hg) + jnp.sum(gb * hgd) + jnp.sum(gc * hc)
            return jax.grad(inner, argnums=(0, 1, 2))(gg, ggd, cc)

        eps_h = 1e-6
        hvp_vals = jax.jit(hvp_rev_rev)(g, gd, curr)
        gp = jax.grad(loss_coils, argnums=(0, 1, 2))(g + eps_h * hg, gd + eps_h * hgd, curr + eps_h * hc)
        gm = jax.grad(loss_coils, argnums=(0, 1, 2))(g - eps_h * hg, gd - eps_h * hgd, curr - eps_h * hc)
        for actual_h, p_val, m_val in zip(hvp_vals, gp, gm):
            fd_h = (p_val - m_val) / (2.0 * eps_h)
            np.testing.assert_allclose(actual_h, fd_h, rtol=1e-6, atol=1e-8 * np.abs(fd_h).max(initial=1.0))

        # Degenerate empty shapes (P=0, C=0, Q=0) return zero arrays cleanly without division by zero.
        for empty_args in (
            (np.zeros((0, 3)), g, gd, curr),
            (pts, np.zeros((0, 40, 3)), np.zeros((0, 40, 3)), np.zeros((0,))),
            (pts, np.zeros((2, 0, 3)), np.zeros((2, 0, 3)), curr),
        ):
            out = biot_savart_B(*empty_args)
            self.assertEqual(out.shape, (empty_args[0].shape[0], 3))
            np.testing.assert_array_equal(np.asarray(out), np.zeros((empty_args[0].shape[0], 3)))
            eg = jax.grad(lambda *a: jnp.sum(biot_savart_B(*a)), argnums=(0, 1, 2, 3))(*empty_args)
            for arr, expected_arr in zip(eg, empty_args):
                self.assertEqual(arr.shape, expected_arr.shape)
                np.testing.assert_array_equal(np.asarray(arr), np.zeros_like(expected_arr))

        # Direct forward-mode jvp on biot_savart_B is documented as unsupported due to custom_vjp.
        with self.assertRaises(TypeError):
            jax.jvp(biot_savart_B, (pts, g, gd, curr), (hp, hg, hgd, hc))


if __name__ == "__main__":
    unittest.main()
