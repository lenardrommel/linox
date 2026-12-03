"""Low-rank operators must solve and take diagonals without densifying.

``lsolve`` on ``IsotropicScalingPlusSymmetricLowRank`` used to fall back to the generic dense
path (``_todense`` + dense solve): O(n^2) memory for an O(n r) operator. The diagonal tests
guard the existing structured ``LowRank`` rule.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import linox  # noqa: E402
from linox import config  # noqa: E402
from linox.operators.lowrank import (  # noqa: E402
    IsotropicScalingPlusSymmetricLowRank,
    LowRank,
    SymmetricLowRank,
)


@pytest.fixture
def no_densify():
    """Fail the test if any linox operation densifies an operator."""

    def hook(event):
        if "dense" in event.msg.lower():
            raise AssertionError(f"linox densified: {event.msg}")

    config.set_debug_hook(hook)
    yield
    config.set_debug_hook(None)


def _orthonormal(key, n, r):
    q, _ = jnp.linalg.qr(jax.random.normal(key, (n, r)))
    return q


@pytest.mark.parametrize("rhs_shape", [(40,), (40, 3)])
def test_isotropic_plus_lowrank_solve_is_structured(no_densify, rhs_shape):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    U = _orthonormal(k1, 40, 5)
    S = jnp.exp(jax.random.normal(k2, (5,)))
    sigma = 1e-3
    A = IsotropicScalingPlusSymmetricLowRank(sigma, U, S)
    b = jax.random.normal(k3, rhs_shape)
    dense = sigma * jnp.eye(40) + U @ jnp.diag(S) @ U.T
    np.testing.assert_allclose(linox.lsolve(A, b), jnp.linalg.solve(dense, b), rtol=1e-8)


@pytest.mark.parametrize("max_dense_n", [10_000, 10])
def test_api_solve_routes_to_structured_solver(no_densify, max_dense_n):
    """Above the dense cutoff, linox.lsolve must use the closed form, not iterative LSMR."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(4), 3)
    U = _orthonormal(k1, 40, 5)
    S = jnp.exp(jax.random.normal(k2, (5,)))
    A = IsotropicScalingPlusSymmetricLowRank(1e-3, U, S)
    b = jax.random.normal(k3, (40, 2))
    dense = 1e-3 * jnp.eye(40) + U @ jnp.diag(S) @ U.T
    old = config.get_max_dense_n()
    config.set_max_dense_n(max_dense_n)
    try:
        x = linox.lsolve(A, b)
        # Differentiable in the right-hand side (LSMR's while_loop is not, in reverse mode).
        g = jax.grad(lambda v: jnp.sum(linox.lsolve(A, v) ** 2))(b)
    finally:
        config.set_max_dense_n(old)
    np.testing.assert_allclose(x, jnp.linalg.solve(dense, b), rtol=1e-8)
    Ainv = jnp.linalg.inv(dense)
    np.testing.assert_allclose(g, 2 * Ainv.T @ (Ainv @ b), rtol=1e-6)


def test_inverse_sqrt_is_structured(no_densify):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(1), 3)
    U = _orthonormal(k1, 30, 4)
    S = jnp.exp(jax.random.normal(k2, (4,)))
    A = IsotropicScalingPlusSymmetricLowRank(0.1, U, S)
    W = linox.linverse(linox.lsqrt(A))
    X = jax.random.normal(k3, (30, 6))
    dense = 0.1 * jnp.eye(30) + U @ jnp.diag(S) @ U.T
    # W A W = I, applied to X without forming W.
    np.testing.assert_allclose(W @ (A @ (W @ X)), X, atol=1e-9)
    np.testing.assert_allclose((W @ (W @ X)), jnp.linalg.solve(dense, X), rtol=1e-8)


@pytest.mark.parametrize("cls", [LowRank, SymmetricLowRank])
def test_lowrank_diagonal_is_structured(no_densify, cls):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(2), 3)
    U = jax.random.normal(k1, (25, 3))
    S = jax.random.normal(k2, (3,))
    if cls is LowRank:
        V = jax.random.normal(k3, (25, 3))
        op, dense = LowRank(U, S, V), U @ jnp.diag(S) @ V.T
    else:
        op, dense = SymmetricLowRank(U, S), U @ jnp.diag(S) @ U.T
    np.testing.assert_allclose(linox.diagonal(op), jnp.diag(dense), rtol=1e-10)


def test_isotropic_plus_lowrank_diagonal_is_structured(no_densify):
    U = _orthonormal(jax.random.PRNGKey(3), 20, 2)
    S = jnp.array([2.0, 0.5])
    A = IsotropicScalingPlusSymmetricLowRank(0.3, U, S)
    np.testing.assert_allclose(
        linox.diagonal(A), jnp.diag(0.3 * jnp.eye(20) + U @ jnp.diag(S) @ U.T), rtol=1e-10
    )
