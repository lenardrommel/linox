r"""Spectral recycling for sequences of symmetric positive-definite solves.

When a sequence of related systems ``A_k x_k = b_k`` is solved one after the
other, every CG run explores a Krylov subspace and then throws it away. The
eigenvectors belonging to the smallest eigenvalues are what slow CG down, and
they tend to be shared by neighbouring operators in the sequence (Newton
steps, Laplace/GP hyperparameter updates, ...). This module keeps an
approximation of that invariant subspace alive between solves and uses it to
deflate the next one.

The pieces:

* :class:`SpectralState` -- a JAX pytree holding the recycled basis ``Z``
  (orthonormal columns), ``A Z``, the Ritz values and their residuals.
* :func:`spectral_preconditioner` -- the classical low-rank spectral
  correction ``M = I + U (sigma Theta^{-1} - I) U^T`` built from approximate
  eigenpairs.
* :class:`DeflationPreconditioner` -- a *balancing* (BNN / A-DEF2 style)
  preconditioner
  ``P = Q + (I - Q A) M_0 (I - A Q)`` with ``Q = Z (Z^T A Z)^+ Z^T``. Unlike
  the spectral correction it does not trust old eigenvalues: the coarse
  operator ``Z^T A Z`` is always formed with the *current* operator, so it
  stays valid when ``A`` changes. It is SPD whenever ``A`` and ``M_0`` are.
* :func:`recycling_solve` -- deflated, preconditioned CG that records its
  search directions ``p_j`` and the products ``A p_j`` it computes anyway, then
  performs a Rayleigh--Ritz extraction on ``span[Z, p_1..p_m]`` to refresh the
  state. No matrix-vector products beyond those of CG itself are spent on the
  extraction.

Only SPD operators are supported for now.

All shapes are static: the basis always has ``rank`` columns, unfilled
columns are zero and flagged by ``SpectralState.valid``. Zero columns are
harmless because the coarse operator is inverted with a rank-revealing
pseudo-inverse. This keeps the whole loop ``jax.jit``-compatible with a single
trace.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from linox.operators.base import LinearOperator
from linox.operators.lowrank import IsotropicScalingPlusSymmetricLowRank
from linox.utils.array import LinearOperatorLike, as_linop

__all__ = [
    "DeflationPreconditioner",
    "SpectralState",
    "recycling_solve",
    "ritz_pairs",
    "spectral_preconditioner",
]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def _empty_stats(dtype: Any) -> dict[str, jax.Array]:
    # Same structure (and dtypes) as the stats `recycling_solve` produces, so a
    # jitted solve loop traces once.
    return {
        "itn": jnp.asarray(0),
        "normr": jnp.asarray(jnp.inf, dtype=dtype),
        "converged": jnp.asarray(False),
        "num_matvecs": jnp.asarray(0),
    }


@jax.tree_util.register_pytree_node_class
class SpectralState:
    """Spectral information carried from one solve to the next.

    Create an empty state with ``SpectralState(rank=32)``; the arrays are
    allocated on the first call to :func:`recycling_solve`, once the problem
    size is known. Alternatively :meth:`SpectralState.empty` allocates them
    eagerly, which avoids a re-trace when the loop itself is jitted.

    Attributes
    ----------
    rank:
        Number of recycled vectors (static).
    basis:
        ``(n, rank)`` approximate eigenvectors with orthonormal columns;
        invalid columns are zero.
    A_basis:
        ``A @ basis`` for the operator of the *last* solve.
    values:
        ``(rank,)`` Ritz values, ascending; zero where invalid.
    residuals:
        ``(rank,)`` relative Ritz residuals ``||A u - theta u|| / |theta|``
        measured against the operator of the last solve.
    valid:
        ``(rank,)`` boolean mask of meaningful columns.
    stats:
        Diagnostics of the last solve (``itn``, ``normr``, ``converged``,
        ``num_matvecs``), or an empty dict before the first solve.
    """

    def __init__(
        self,
        rank: int,
        basis: jax.Array | None = None,
        A_basis: jax.Array | None = None,
        values: jax.Array | None = None,
        residuals: jax.Array | None = None,
        valid: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        if int(rank) < 1:
            msg = f"SpectralState needs rank >= 1, got {rank}."
            raise ValueError(msg)
        self.rank = int(rank)
        self.basis = basis
        self.A_basis = A_basis
        self.values = values
        self.residuals = residuals
        self.valid = valid
        self.stats = {} if stats is None else stats

    @classmethod
    def empty(cls, n: int, rank: int, dtype: Any = jnp.float64) -> SpectralState:
        """A state with allocated (all-invalid) arrays for problems of size ``n``."""
        dtype = jnp.dtype(dtype)
        zeros_nk = jnp.zeros((n, rank), dtype=dtype)
        return cls(
            rank=rank,
            basis=zeros_nk,
            A_basis=zeros_nk,
            values=jnp.zeros((rank,), dtype=dtype),
            residuals=jnp.full((rank,), jnp.inf, dtype=dtype),
            valid=jnp.zeros((rank,), dtype=bool),
            stats=_empty_stats(dtype),
        )

    @property
    def initialized(self) -> bool:
        """Whether the arrays have been allocated."""
        return self.basis is not None

    @property
    def num_valid(self) -> jax.Array:
        """Number of meaningful recycled vectors."""
        if self.valid is None:
            return jnp.asarray(0)
        return jnp.sum(self.valid)

    def tree_flatten(self):  # noqa: D102
        children = (self.basis, self.A_basis, self.values, self.residuals, self.valid, self.stats)
        return children, self.rank

    @classmethod
    def tree_unflatten(cls, rank, children):  # noqa: D102
        basis, A_basis, values, residuals, valid, stats = children
        return cls(rank, basis, A_basis, values, residuals, valid, stats)

    def __repr__(self) -> str:
        n = None if self.basis is None else self.basis.shape[0]
        return f"SpectralState(rank={self.rank}, n={n}, initialized={self.initialized})"


# ---------------------------------------------------------------------------
# Preconditioners
# ---------------------------------------------------------------------------


def spectral_preconditioner(
    U: jax.Array,
    values: jax.Array,
    *,
    sigma: float | jax.Array | None = None,
    valid: jax.Array | None = None,
) -> IsotropicScalingPlusSymmetricLowRank:
    r"""Low-rank spectral preconditioner from approximate eigenpairs.

    Returns ``M = I + U diag(sigma / theta - 1) U^T``. If ``(theta_i, u_i)``
    are exact eigenpairs of ``A`` and ``U`` has orthonormal columns, then
    ``M A`` maps ``theta_i -> sigma`` and leaves the rest of the spectrum
    untouched, removing the captured eigenvalues from CG's condition number.

    The eigenvalues are trusted as given; when the operator has changed since
    they were computed, prefer :class:`DeflationPreconditioner`, which
    re-projects the current operator onto the basis.

    Parameters
    ----------
    U:
        ``(n, k)`` approximate eigenvectors with orthonormal columns.
    values:
        ``(k,)`` corresponding positive eigenvalue estimates.
    sigma:
        Target value for the captured eigenvalues. Defaults to the largest
        valid entry of ``values``, which is appropriate when ``U`` captures
        the low end of the spectrum.
    valid:
        Optional mask; invalid columns contribute nothing.
    """
    U = jnp.asarray(U)
    values = jnp.asarray(values, dtype=U.dtype)
    if valid is None:
        valid = values > 0
    if sigma is None:
        sigma = jnp.max(jnp.where(valid, values, 0.0))
    safe = jnp.where(valid, values, 1.0)
    S = jnp.where(valid, sigma / safe - 1.0, 0.0)
    return IsotropicScalingPlusSymmetricLowRank(jnp.asarray(1.0, dtype=U.dtype), U, S)


def _pinv_sym(E: jax.Array) -> jax.Array:
    """Rank-revealing pseudo-inverse of a small symmetric PSD matrix."""
    E = 0.5 * (E + E.T)
    w, V = jnp.linalg.eigh(E)
    k = E.shape[-1]
    cutoff = jnp.max(jnp.abs(w)) * max(k, 1) * 10 * jnp.finfo(E.dtype).eps
    inv_w = jnp.where(w > cutoff, 1.0 / jnp.where(w > cutoff, w, 1.0), 0.0)
    return (V * inv_w) @ V.T


class DeflationPreconditioner(LinearOperator):
    r"""Balancing deflation preconditioner for SPD systems.

    .. math::

        P = Q + (I - Q A)\, M_0\, (I - A Q), \qquad Q = Z (Z^T A Z)^{+} Z^T.

    On ``span(Z)`` the system is solved exactly by the coarse correction
    ``Q``; on the A-orthogonal complement ``M_0`` acts as usual. ``P`` is SPD
    whenever ``A`` and ``M_0`` are, so plain preconditioned CG applies.

    ``Z`` need not be orthonormal or exactly invariant -- any basis works, and
    zero columns are ignored. Forming the coarse operator costs ``k`` matvecs
    (``A @ Z``); pass ``AZ`` to reuse products that are already known.

    Parameters
    ----------
    A:
        SPD operator.
    Z:
        ``(n, k)`` deflation basis.
    AZ:
        Optional precomputed ``A @ Z``.
    M0:
        Optional SPD base preconditioner; identity when ``None``.
    """

    def __init__(
        self,
        A: LinearOperatorLike,
        Z: jax.Array,
        AZ: jax.Array | None = None,
        M0: LinearOperatorLike | None = None,
    ) -> None:
        self.A = as_linop(A)
        self.Z = jnp.asarray(Z)
        self.AZ = jnp.asarray(self.A @ self.Z) if AZ is None else jnp.asarray(AZ)
        self.M0 = None if M0 is None else as_linop(M0)
        self.E_pinv = _pinv_sym(self.Z.T @ self.AZ)
        super().__init__(shape=self.A.shape, dtype=jnp.result_type(self.A.dtype, self.Z.dtype))

    def coarse(self, r: jax.Array) -> jax.Array:
        """``Q r = Z (Z^T A Z)^+ Z^T r``."""
        return self.Z @ (self.E_pinv @ (self.Z.T @ r))

    def _apply_M0(self, r: jax.Array) -> jax.Array:
        return r if self.M0 is None else jnp.asarray(self.M0 @ r)

    def _matmul(self, other: jax.Array) -> jax.Array:
        r = other
        # (I - A Q) r
        y = r - self.AZ @ (self.E_pinv @ (self.Z.T @ r))
        y = self._apply_M0(y)
        # (I - Q A) y
        y = y - self.Z @ (self.E_pinv @ (self.AZ.T @ y))
        return y + self.coarse(r)

    def _todense(self) -> jax.Array:
        return self._matmul(jnp.eye(self.shape[-1], dtype=self.dtype))

    def transpose(self) -> DeflationPreconditioner:
        """Return ``self``: the preconditioner is symmetric."""
        return self

    def tree_flatten(self):  # noqa: D102
        return (self.A, self.Z, self.AZ, self.M0), {}

    @classmethod
    def tree_unflatten(cls, aux_data, children):  # noqa: D102
        del aux_data
        A, Z, AZ, M0 = children
        return cls(A, Z, AZ, M0)


jax.tree_util.register_pytree_node_class(DeflationPreconditioner)


# ---------------------------------------------------------------------------
# Rayleigh--Ritz
# ---------------------------------------------------------------------------


def ritz_pairs(
    W: jax.Array,
    AW: jax.Array,
    k: int,
    *,
    which: str = "smallest",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    r"""Rayleigh--Ritz extraction on ``span(W)`` given ``A W``.

    No matvecs are performed. ``W`` may contain zero or linearly dependent
    columns; they are removed through a rank-revealing SVD.

    Returns
    -------
    U, AU:
        ``(n, k)`` Ritz vectors (orthonormal) and ``A @ U``.
    theta:
        ``(k,)`` Ritz values (ascending for ``"smallest"``, descending for
        ``"largest"``), zero where invalid.
    residuals:
        ``(k,)`` relative residuals ``||A u - theta u|| / |theta|``; ``inf``
        where invalid.
    valid:
        ``(k,)`` mask; fewer than ``k`` pairs exist when ``span(W)`` has
        dimension below ``k``.
    """
    if which not in ("smallest", "largest"):
        msg = f"which must be 'smallest' or 'largest', got {which!r}."
        raise ValueError(msg)

    n, p = W.shape
    # Normalise columns first: CG search directions differ wildly in scale.
    norms = jnp.linalg.norm(W, axis=0)
    scale = jnp.where(norms > 0, 1.0 / jnp.where(norms > 0, norms, 1.0), 0.0)
    W = W * scale
    AW = AW * scale

    Uw, s, Vt = jnp.linalg.svd(W, full_matrices=False)
    keep = s > jnp.max(s) * max(n, p) * jnp.finfo(W.dtype).eps * 10
    inv_s = jnp.where(keep, 1.0 / jnp.where(keep, s, 1.0), 0.0)
    B = Vt.T * inv_s  # W @ B = Uw on kept directions, 0 otherwise.
    Q = Uw * keep
    AQ = AW @ B

    H = Q.T @ AQ
    H = 0.5 * (H + H.T)
    # Push discarded directions out of the selected end of the spectrum.
    big = jnp.max(jnp.sum(jnp.abs(H), axis=1)) + 1.0
    sign = 1.0 if which == "smallest" else -1.0
    H = H + jnp.diag(jnp.where(keep, 0.0, sign * big))
    theta, Y = jnp.linalg.eigh(H)
    if which == "largest":
        theta, Y = theta[::-1], Y[:, ::-1]

    num_kept = jnp.sum(keep)
    idx = jnp.arange(min(k, p))
    valid = idx < num_kept
    theta = jnp.where(valid, theta[: len(idx)], 0.0)
    Yk = Y[:, : len(idx)] * valid
    U = Q @ Yk
    AU = AQ @ Yk

    res = jnp.linalg.norm(AU - U * theta, axis=0)
    rel = jnp.where(valid, res / jnp.where(valid, jnp.abs(theta), 1.0), jnp.inf)

    if len(idx) < k:  # Fewer candidate directions than requested: pad.
        pad = k - len(idx)
        U = jnp.pad(U, ((0, 0), (0, pad)))
        AU = jnp.pad(AU, ((0, 0), (0, pad)))
        theta = jnp.pad(theta, (0, pad))
        rel = jnp.pad(rel, (0, pad), constant_values=jnp.inf)
        valid = jnp.pad(valid, (0, pad))

    return U, AU, theta, rel, valid


# ---------------------------------------------------------------------------
# Recycling CG
# ---------------------------------------------------------------------------


def recycling_solve(
    A: LinearOperatorLike,
    b: jax.Array,
    state: SpectralState | None = None,
    *,
    preconditioner: LinearOperatorLike | None = None,
    rtol: float = 1e-6,
    atol: float = 0.0,
    maxiter: int | None = None,
    x0: jax.Array | None = None,
    num_record: int | None = None,
    reuse_projection: bool = False,
    update: bool = True,
) -> tuple[jax.Array, SpectralState]:
    r"""Solve SPD ``A x = b`` with deflated CG, recycling spectral information.

    Each call

    1. forms the balancing preconditioner :class:`DeflationPreconditioner`
       from the recycled basis ``Z`` of ``state`` and the **current** ``A``
       (``rank`` matvecs for ``A Z``, skipped with ``reuse_projection=True``),
    2. runs preconditioned CG from the coarse-corrected initial guess
       ``x0 + Q (b - A x0)``, storing the first ``num_record`` search
       directions ``p_j`` together with ``A p_j``,
    3. refreshes the state by Rayleigh--Ritz on ``span[Z, p_1, ..., p_m]``,
       keeping the ``rank`` smallest Ritz pairs.

    Step 3 re-measures everything against the current operator, so stale
    eigenvalues from earlier operators are never reused blindly.

    Parameters
    ----------
    A:
        Symmetric positive-definite operator; only matvecs are used.
    b:
        Right-hand side of shape ``(n,)``.
    state:
        Spectral state from a previous call, ``SpectralState(rank=k)`` to
        start fresh, or ``None`` for ``rank=16``.
    preconditioner:
        Optional SPD base preconditioner ``M_0 \approx A^{-1}``.
    rtol, atol:
        Converged when ``||b - A x|| <= max(rtol ||b||, atol)``.
    maxiter:
        CG iteration cap, default ``10 n``.
    x0:
        Initial guess, default zeros.
    num_record:
        Number of search directions kept for the extraction, default
        ``2 * rank``. Memory is ``2 * n * num_record``.
    reuse_projection:
        Reuse the stored ``A Z`` instead of recomputing it. Valid only when
        ``A`` is the same operator as in the previous call.
    update:
        Whether to refresh the state after the solve.

    Returns
    -------
    x:
        The solution.
    state:
        Updated :class:`SpectralState`. ``state.stats`` holds ``itn``,
        ``normr``, ``converged`` and ``num_matvecs`` for this solve.

    Notes
    -----
    The CG loop is a ``lax.while_loop``: ``jax.jit`` and ``jax.vmap`` work,
    reverse-mode differentiation does not.

    With a base preconditioner the extraction still targets eigenpairs of
    ``A`` (not of ``M_0 A``), since applying ``M_0^{-1}`` is generally not
    possible.
    """
    A = as_linop(A)
    b = jnp.asarray(b)
    if b.ndim != 1:
        msg = f"recycling_solve expects a vector right-hand side, got shape {b.shape}."
        raise ValueError(msg)
    n = A.shape[-1]
    dtype = jnp.result_type(A.dtype, b.dtype)
    b = b.astype(dtype)

    if state is None:
        state = SpectralState(rank=16)
    if not state.initialized:
        state = SpectralState.empty(n, state.rank, dtype)
    assert state.basis is not None and state.A_basis is not None
    if state.basis.shape[0] != n:
        msg = f"SpectralState has dimension {state.basis.shape[0]} but the operator has {n}."
        raise ValueError(msg)

    rank = state.rank
    m = 2 * rank if num_record is None else int(num_record)
    maxiter = 10 * n if maxiter is None else int(maxiter)

    Z = state.basis.astype(dtype)
    if reuse_projection:
        AZ = state.A_basis.astype(dtype)
        num_mv = 0
    else:
        AZ = jnp.asarray(A @ Z)
        num_mv = rank

    P = DeflationPreconditioner(A, Z, AZ, preconditioner)

    x = jnp.zeros((n,), dtype=dtype) if x0 is None else jnp.asarray(x0, dtype=dtype)
    r = b - jnp.asarray(A @ x)
    x = x + P.coarse(r)
    r = b - jnp.asarray(A @ x)
    num_mv = num_mv + 2

    atol_eff = jnp.maximum(rtol * jnp.linalg.norm(b), atol)
    z = jnp.asarray(P @ r)
    rz = jnp.vdot(r, z)
    Pbuf = jnp.zeros((n, max(m, 1)), dtype=dtype)
    APbuf = jnp.zeros((n, max(m, 1)), dtype=dtype)

    def cond(carry):
        _x, r, _p, _rz, itn, bad, *_ = carry
        return (~bad) & (itn < maxiter) & (jnp.linalg.norm(r) > atol_eff)

    def body(carry):
        x, r, p, rz, itn, _bad, Pbuf, APbuf = carry
        Ap = A @ p
        pAp = jnp.vdot(p, Ap)
        bad = ~jnp.isfinite(pAp) | (pAp <= 0)
        alpha = rz / jnp.where(bad, 1.0, pAp)

        if m > 0:
            slot = jnp.minimum(itn, m - 1)
            rec = (itn < m) & ~bad
            Pbuf = Pbuf.at[:, slot].set(jnp.where(rec, p, Pbuf[:, slot]))
            APbuf = APbuf.at[:, slot].set(jnp.where(rec, Ap, APbuf[:, slot]))

        x_new = x + alpha * p
        r_new = r - alpha * Ap
        z_new = jnp.asarray(P @ r_new)
        rz_new = jnp.vdot(r_new, z_new)
        beta = rz_new / jnp.where(rz == 0, 1.0, rz)
        p_new = z_new + beta * p

        keep = ~bad
        return (
            jnp.where(keep, x_new, x),
            jnp.where(keep, r_new, r),
            jnp.where(keep, p_new, p),
            jnp.where(keep, rz_new, rz),
            itn + jnp.where(keep, 1, 0),
            bad,
            Pbuf,
            APbuf,
        )

    init = (x, r, z, rz, jnp.asarray(0), jnp.asarray(False), Pbuf, APbuf)
    x, _r, _p, _rz, itn, _broken, Pbuf, APbuf = jax.lax.while_loop(cond, body, init)

    normr = jnp.linalg.norm(b - A @ x)
    num_mv = num_mv + itn + 1
    stats = {
        "itn": jnp.asarray(itn),
        "normr": normr.astype(dtype),
        "converged": normr <= atol_eff,
        "num_matvecs": jnp.asarray(num_mv),
    }

    if not update:
        return x, SpectralState(rank, state.basis, AZ, state.values, state.residuals, state.valid, stats)

    W = jnp.concatenate([Z, Pbuf], axis=1) if m > 0 else Z
    AW = jnp.concatenate([AZ, APbuf], axis=1) if m > 0 else AZ
    U, AU, theta, rel, valid = ritz_pairs(W, AW, rank, which="smallest")
    return x, SpectralState(rank, U, AU, theta, rel, valid, stats)
