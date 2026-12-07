"""Gaussian likelihood with covariance ``s I + U diag(S) U^T`` (U not orthonormal).

This is the marginal likelihood of Bayesian linear regression / a GP with explicit features.
``slogdet`` used to densify the low-rank part for an ``n x n`` eigendecomposition, and
``lsolve`` rejected exact Woodbury solutions as "singular" for small ``s`` because the forward
residual check is dominated by rounding when ``||x|| ~ 1/s``.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import linox  # noqa: E402
from linox import config  # noqa: E402
from linox.linalg.solution import LinearSolveError  # noqa: E402
from linox.operators.isotropic import IsotropicAdditiveLinearOperator  # noqa: E402
from linox.operators.lowrank import SymmetricLowRank  # noqa: E402


@pytest.fixture
def no_densify():
    def hook(event):
        if "dense" in event.msg.lower():
            raise AssertionError(f"linox densified: {event.msg}")

    config.set_debug_hook(hook)
    yield
    config.set_debug_hook(None)


def _problem(n, k, seed=0):
    rng = np.random.default_rng(seed)
    # Not orthonormal, and ill-conditioned: column scales from 1 down to 1e-3.
    U = rng.normal(size=(n, k)) @ np.diag(np.logspace(0, -3, k))
    S = np.exp(rng.normal(size=k))
    y = rng.normal(size=n)
    return jnp.asarray(U), jnp.asarray(S), jnp.asarray(y)


def _reference(U, S, s, y):
    """NLL, K^{-1} y and logdet via an SVD of U sqrt(S) (stable for any s > 0)."""
    U, S, y = map(np.asarray, (U, S, y))
    Q, d, _ = np.linalg.svd(U * np.sqrt(S), full_matrices=False)
    n, k = Q.shape
    Qy = Q.T @ y
    x = (y - Q @ ((d**2 / (d**2 + s)) * Qy)) / s
    logdet = np.sum(np.log(d**2 + s)) + (n - k) * np.log(s)
    return 0.5 * (y @ x + logdet + n * np.log(2 * np.pi)), x, logdet


def _nll(U, S, s, y):
    K = IsotropicAdditiveLinearOperator(s, SymmetricLowRank(U, S))
    _, logdet = linox.slogdet(K)
    return 0.5 * (y @ linox.lsolve(K, y) + logdet + y.size * jnp.log(2 * jnp.pi))


@pytest.mark.parametrize("s", [1e-2, 1e-8])
def test_slogdet_and_solve_match_reference(no_densify, s):
    U, S, y = _problem(300, 20)
    K = IsotropicAdditiveLinearOperator(s, SymmetricLowRank(U, S))
    ref_nll, ref_x, ref_logdet = _reference(U, S, s, y)
    sign, logdet = linox.slogdet(K)
    assert float(sign) == 1.0
    np.testing.assert_allclose(logdet, ref_logdet, rtol=1e-12)
    np.testing.assert_allclose(linox.lsolve(K, y), ref_x, rtol=1e-9)
    np.testing.assert_allclose(_nll(U, S, s, y), ref_nll, rtol=1e-12)


def test_tiny_shift_large_n_is_not_flagged_singular(no_densify):
    """n = 3000, s = 1e-8: the Woodbury solution is exact but ||Ax - b|| / ||b|| ~ 1e-5."""
    U, S, y = _problem(3000, 60)
    s = 1e-8
    K = IsotropicAdditiveLinearOperator(s, SymmetricLowRank(U, S))
    _, ref_x, ref_logdet = _reference(U, S, s, y)
    np.testing.assert_allclose(linox.lsolve(K, y), ref_x, rtol=1e-9)
    np.testing.assert_allclose(linox.slogdet(K)[1], ref_logdet, rtol=1e-12)


def test_gradients_match_analytic(no_densify):
    """d NLL / d S_j = 0.5 [u_j^T K^-1 u_j - (u_j^T K^-1 y)^2]; d NLL / d s = 0.5 [tr K^-1 - |K^-1 y|^2]."""
    U, S, y = _problem(200, 15, seed=1)
    for s in (1e-2, 1e-8):
        gS, gs = jax.grad(_nll, argnums=(1, 2))(U, S, s, y)
        Un, Sn, yn = map(np.asarray, (U, S, y))
        Q, d, _ = np.linalg.svd(Un * np.sqrt(Sn), full_matrices=False)
        n = Q.shape[0]

        def kinv(v, Q=Q, d=d, s=s):
            Qv = Q.T @ v
            w = (d**2 / (d**2 + s)).reshape(-1, *([1] * (v.ndim - 1)))
            return (v - Q @ (w * Qv)) / s

        a = kinv(yn)
        gS_ref = 0.5 * (np.sum(Un * kinv(Un), axis=0) - (Un.T @ a) ** 2)
        tr_kinv = (n - Q.shape[1]) / s + np.sum(1.0 / (d**2 + s))
        gs_ref = 0.5 * (tr_kinv - a @ a)
        # Norm-wise: at s = 1e-8 each component is a difference of two O(1/s) terms, so the
        # small components lose digits to cancellation in the reference as well.
        rel = np.linalg.norm(np.asarray(gS) - gS_ref) / np.linalg.norm(gS_ref)
        assert rel < 1e-8, (s, rel)
        np.testing.assert_allclose(gs, gs_ref, rtol=1e-6)


def test_singular_system_is_still_detected():
    U, S, y = _problem(50, 5)
    K = IsotropicAdditiveLinearOperator(jnp.asarray(0.0), SymmetricLowRank(U, S))
    with pytest.raises(LinearSolveError):
        linox.lsolve(K, y)
