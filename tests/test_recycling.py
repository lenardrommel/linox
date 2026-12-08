"""Spectral recycling for sequences of SPD solves (issue #45)."""

import jax
import jax.numpy as jnp
import linox
import pytest
from linox import Diagonal, Matrix, SpectralState, recycling_solve
from linox.linalg.approx.cg import cg_solve
from linox.linalg.approx.recycling import (
    DeflationPreconditioner,
    ritz_pairs,
    spectral_preconditioner,
)

jax.config.update("jax_enable_x64", True)

F64 = jnp.float64
N = 200


def _basis(n=N, seed=0):
    Q, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(seed), (n, n), dtype=F64))
    return Q


def _eigs(n=N, num_small=10):
    """A few tiny outliers on top of a benign bulk -- CG's worst case."""
    return jnp.concatenate([jnp.logspace(-4, -1, num_small), jnp.linspace(1.0, 10.0, n - num_small)])


def _spd(Q, ev):
    return (Q * ev) @ Q.T


def _plain_itn(A, b, **kw):
    _, info = cg_solve(A, b, track_iterations=True, **kw)
    return int(info["itn"])


class TestSpectralState:
    def test_lazy_allocation(self) -> None:
        state = SpectralState(rank=4)
        assert not state.initialized
        A = Matrix(_spd(_basis(20), jnp.linspace(1.0, 2.0, 20)))
        _, state = recycling_solve(A, jnp.ones(20, dtype=F64), state)
        assert state.initialized
        assert state.basis.shape == (20, 4)

    def test_is_a_pytree(self) -> None:
        state = SpectralState.empty(10, 3)
        leaves, treedef = jax.tree_util.tree_flatten(state)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert rebuilt.rank == 3
        assert rebuilt.basis.shape == (10, 3)

    def test_rejects_bad_rank_and_dimension(self) -> None:
        with pytest.raises(ValueError, match="rank"):
            SpectralState(rank=0)
        with pytest.raises(ValueError, match="dimension"):
            recycling_solve(Matrix(jnp.eye(5, dtype=F64)), jnp.ones(5, dtype=F64), SpectralState.empty(6, 2))


class TestRitzPairs:
    def test_recovers_invariant_subspace_exactly(self) -> None:
        Q, ev = _basis(), _eigs()
        A = _spd(Q, ev)
        # Subspace spanned by the 5 smallest eigenvectors, scrambled, plus a
        # zero column and a duplicated column.
        W = Q[:, :5] @ jax.random.normal(jax.random.PRNGKey(1), (5, 5), dtype=F64)
        W = jnp.concatenate([W, jnp.zeros((N, 1), dtype=F64), W[:, :1]], axis=1)
        U, AU, theta, res, valid = ritz_pairs(W, A @ W, 6)

        assert valid.tolist() == [True] * 5 + [False]
        assert jnp.allclose(theta[:5], ev[:5], rtol=1e-8)
        assert jnp.max(res[:5]) < 1e-8
        assert jnp.allclose(U[:, :5].T @ U[:, :5], jnp.eye(5), atol=1e-10)
        assert jnp.allclose(AU, A @ U, atol=1e-10)


class TestPreconditioners:
    def test_spectral_preconditioner_maps_eigenvalues(self) -> None:
        Q, ev = _basis(), _eigs()
        A = _spd(Q, ev)
        M = spectral_preconditioner(Q[:, :10], ev[:10], sigma=1.0)
        mapped = jnp.linalg.eigvalsh(linox.todense(M) @ A)
        assert jnp.min(mapped) > 1.0 - 1e-8
        assert _plain_itn(Matrix(A), jnp.ones(N, dtype=F64), preconditioner=M, rtol=1e-8) < _plain_itn(
            Matrix(A), jnp.ones(N, dtype=F64), rtol=1e-8
        )

    def test_deflation_preconditioner_is_spd_with_empty_and_real_basis(self) -> None:
        Q, ev = _basis(), _eigs()
        A = Matrix(_spd(Q, ev))
        Z = jnp.concatenate([Q[:, :4], jnp.zeros((N, 2), dtype=F64)], axis=1)
        for basis in (jnp.zeros((N, 3), dtype=F64), Z):
            P = linox.todense(DeflationPreconditioner(A, basis, M0=Diagonal(jnp.full(N, 2.0, dtype=F64))))
            assert jnp.allclose(P, P.T, atol=1e-10)
            assert jnp.min(jnp.linalg.eigvalsh(P)) > 0


class TestRecyclingSolve:
    def test_first_solve_is_correct(self) -> None:
        Q, ev = _basis(), _eigs()
        A = _spd(Q, ev)
        b = jnp.ones(N, dtype=F64)
        x, state = recycling_solve(Matrix(A), b, SpectralState(rank=8), rtol=1e-10)
        assert bool(state.stats["converged"])
        assert jnp.linalg.norm(A @ x - b) / jnp.linalg.norm(b) < 1e-9

    def test_sequence_gets_cheaper_and_stays_accurate(self) -> None:
        Q, ev = _basis(), _eigs()
        state = SpectralState(rank=10)
        itns, plain = [], []
        for k in range(5):
            A = Matrix(_spd(Q, ev * (1 + 0.05 * k)))  # A slowly drifting operator.
            b = jax.random.normal(jax.random.PRNGKey(10 + k), (N,), dtype=F64)
            x, state = recycling_solve(A, b, state, rtol=1e-8)
            assert jnp.linalg.norm(A @ x - b) <= 1e-8 * jnp.linalg.norm(b) * (1 + 1e-6)
            itns.append(int(state.stats["itn"]))
            plain.append(_plain_itn(A, b, rtol=1e-8))

        assert itns[-1] < 0.5 * plain[-1]
        # Even counting the extra `rank` matvecs for A Z, the last solve wins.
        assert int(state.stats["num_matvecs"]) < plain[-1]

    def test_repeated_operator_with_reused_projection(self) -> None:
        Q, ev = _basis(), _eigs()
        A = Matrix(_spd(Q, ev))
        state = SpectralState(rank=10)
        for k in range(4):
            b = jax.random.normal(jax.random.PRNGKey(k), (N,), dtype=F64)
            x, state = recycling_solve(A, b, state, rtol=1e-8, reuse_projection=k > 0)
            assert bool(state.stats["converged"])
        assert jnp.allclose(state.A_basis, A @ state.basis, atol=1e-8)
        assert int(state.stats["itn"]) < 0.75 * _plain_itn(A, b, rtol=1e-8)

    def test_with_base_preconditioner(self) -> None:
        Q, ev = _basis(), _eigs()
        A = Matrix(_spd(Q, ev))
        M0 = Diagonal(1.0 / jnp.diag(A.todense()))
        state = SpectralState(rank=10)
        for k in range(3):
            b = jax.random.normal(jax.random.PRNGKey(k), (N,), dtype=F64)
            x, state = recycling_solve(A, b, state, preconditioner=M0, rtol=1e-8)
            assert bool(state.stats["converged"])

    def test_jit_single_trace(self) -> None:
        Q, ev = _basis(), _eigs()
        A = Matrix(_spd(Q, ev))
        traces = []

        @jax.jit
        def step(A, b, state):
            traces.append(1)
            return recycling_solve(A, b, state, rtol=1e-8)

        state = SpectralState.empty(N, 8)
        for k in range(3):
            b = jax.random.normal(jax.random.PRNGKey(k), (N,), dtype=F64)
            x, state = step(A, b, state)
            assert jnp.linalg.norm(A @ x - b) <= 1.01e-8 * jnp.linalg.norm(b)
        assert len(traces) == 1

    def test_zero_rhs(self) -> None:
        x, state = recycling_solve(Matrix(jnp.eye(5, dtype=F64)), jnp.zeros(5, dtype=F64), SpectralState(rank=2))
        assert jnp.all(x == 0)
        assert int(state.stats["itn"]) == 0
