"""Regression tests for CUDA JAX solver ownership (#132)."""

import gc
import weakref

import numpy as np
import pytest

import moreau

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

pytestmark = [pytest.mark.cuda, pytest.mark.jax]


@pytest.fixture(params=["ffi", "fallback"])
def cuda_solver(request, monkeypatch):
    if not moreau.jax_available("cuda"):
        pytest.skip("Moreau CUDA JAX backend unavailable")

    try:
        device = jax.devices("cuda")[0]
    except RuntimeError:
        pytest.skip("JAX CUDA device unavailable")

    from moreau.jax import Solver
    from moreau_cuda.jax import _solver

    use_ffi = request.param == "ffi"
    if use_ffi:
        if not _solver.ffi_available():
            pytest.skip("Moreau CUDA FFI unavailable")
    else:
        monkeypatch.setattr(_solver, "_get_ffi_lib", lambda: None)
        monkeypatch.setattr(_solver, "ffi_available", lambda: False)

    def make_solver():
        # P = 2 I, A = -I and b = 0 give x = -q / 2 for negative q.
        solver = Solver(
            2,
            2,
            [0, 1, 2],
            [0, 1],
            [0, 1, 2],
            [0, 1],
            moreau.Cones(num_nonneg_cones=2),
            moreau.Settings(
                solver="ipm",
                device="cuda",
                ipm_settings=moreau.IPMSettings(direct_solve_method="cudss"),
            ),
        )
        assert solver.device == "cuda"
        assert isinstance(solver._impl, _solver.JaxSolverCuda)
        assert solver._impl._use_ffi is use_ffi
        return solver

    previous_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        with jax.default_device(device):
            yield make_solver
    finally:
        jax.config.update("jax_enable_x64", previous_x64)


@pytest.fixture
def qp_data(cuda_solver):
    return jnp.full(2, 2.0), jnp.full(2, -1.0), jnp.array([-1.0, -2.0]), jnp.zeros(2)


def test_unused_solver_is_collectible(cuda_solver):
    impl_ref = weakref.ref(cuda_solver()._impl)
    gc.collect()
    assert impl_ref() is None


def test_repeated_batched_solves_release_each_solver(cuda_solver, qp_data):
    p, a, q, b = qp_data
    costs = jnp.stack((q, 2 * q, 3 * q))

    def solve_and_drop():
        solver = cuda_solver()
        batch_solve = jax.jit(jax.vmap(lambda costs: solver.solve(p, a, costs, b).x))
        x = jax.block_until_ready(batch_solve(costs))
        gradient = jax.block_until_ready(jax.grad(lambda costs: batch_solve(costs).sum())(costs))
        np.testing.assert_allclose(x, -costs / 2, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(gradient, -0.5, atol=2e-4, rtol=2e-4)
        return weakref.ref(solver._impl)

    for _ in range(3):
        impl_ref = solve_and_drop()
        gc.collect()
        assert impl_ref() is None


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_detached_executable_preserves_callback_state(cuda_solver, qp_data, warm):
    p, a, q, b = qp_data

    def compile_solve():
        solver = cuda_solver()
        impl = solver._impl
        if warm:
            initial = jax.block_until_ready(solver.solve(p, a, q, b))
            solve = impl.solve_warm
            warm_args = (initial.x, initial.z, initial.s, initial.z_x)
        else:
            solve = impl.solve
            warm_args = ()
        executable = jax.jit(lambda c: solve(p, a, c, b, *warm_args)[0].x).lower(q).compile()
        return executable, weakref.ref(impl)

    executable, impl_ref = compile_solve()
    jax.clear_caches()
    gc.collect()
    x = jax.block_until_ready(executable(2 * q))
    np.testing.assert_allclose(x, -q, atol=2e-5, rtol=2e-5)
    del executable
    jax.clear_caches()
    gc.collect()
    assert impl_ref() is None


def test_delayed_pullback_survives_dropping_solvers(cuda_solver, qp_data):
    p, a, q, b = qp_data

    def forward():
        solver = cuda_solver()
        solve = solver._solve_raw
        loss, pullback = jax.vjp(lambda c: (solve(p, a, c, b)[0].x ** 2).sum(), q)
        jax.block_until_ready(loss)
        return pullback, weakref.ref(solver._impl)

    pullback, impl_ref = forward()

    # A second forward uses the same FFI cache key but different solution data.
    other = cuda_solver()
    other_ref = weakref.ref(other._impl)
    jax.block_until_ready(other.solve(p, a, 3 * q, b))
    del other
    jax.clear_caches()
    gc.collect()
    assert other_ref() is None

    (gradient,) = jax.block_until_ready(pullback(jnp.array(1.0)))
    np.testing.assert_allclose(gradient, q / 2, atol=2e-4, rtol=2e-4)
    del pullback
    jax.clear_caches()
    gc.collect()
    assert impl_ref() is None
