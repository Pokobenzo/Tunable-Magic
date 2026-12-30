"""Algorithm 1: exact Pauli nullity of an equal-modulus state.

For a support S in F_p^n and a phase phi on S, the state
|S|^{-1/2} sum_{s in S} omega^{phi(s)} |s> has

    nu_p = dim span(S - S) - dim T_phi,
    T_phi = { a in Per(S) : phi(s+a) - phi(s) is an affine function of s on S }.

Everything here is integer arithmetic mod p.  `stabilizer_order_bruteforce`
is an independent floating-point check that never uses the formula.
"""
from dataclasses import dataclass
import numpy as np
from .maps import support, phase_table


def rref(M, p):
    """Reduced row echelon form over F_p; returns (matrix, pivot columns)."""
    M = np.array(M, dtype=np.int64) % p
    piv, r = [], 0
    for c in range(M.shape[1]):
        if r == M.shape[0]:
            break
        nz = np.flatnonzero(M[r:, c])
        if nz.size == 0:
            continue
        k = r + nz[0]
        M[[r, k]] = M[[k, r]]
        M[r] = M[r] * pow(int(M[r, c]), p - 2, p) % p
        others = np.flatnonzero(M[:, c])
        others = others[others != r]
        M[others] = (M[others] - np.outer(M[others, c], M[r])) % p
        piv.append(c)
        r += 1
    return M[:r], piv


def rank(M, p):
    return len(rref(M, p)[1])


def nullspace(M, p):
    """Rows spanning { v : M v = 0 } over F_p."""
    R, piv = rref(M, p)
    n = np.shape(M)[1]
    free = [c for c in range(n) if c not in piv]
    N = np.zeros((len(free), n), dtype=np.int64)
    for i, c in enumerate(free):
        N[i, c] = 1
        for r, pc in enumerate(piv):
            N[i, pc] = -R[r, c] % p
    return N


def _log(n, p):
    k = 0
    while n > 1:
        assert n % p == 0, "a linear subspace must have p^k elements"
        n //= p
        k += 1
    return k


@dataclass(frozen=True)
class NullityReport:
    dim_span: int      # dim span(S - S)
    dim_period: int    # dim Per(S)
    dim_admitted: int  # dim T_phi

    @property
    def nullity(self):
        return self.dim_span - self.dim_admitted

    @property
    def support_part(self):
        return self.dim_span - self.dim_period

    @property
    def phase_part(self):
        return self.dim_period - self.dim_admitted


class PhaseDial:
    """Pre-computes the support data once, then evaluates many phases on it."""

    def __init__(self, S, p):
        S = np.asarray(S, dtype=np.int64) % p
        self.p, self.S = p, S
        N, n = S.shape
        w = p ** np.arange(n - 1, -1, -1)
        where = np.full(p ** n, -1, dtype=np.int64)
        where[S @ w] = np.arange(N)
        self.dim_span = rank(S - S[0], p)
        self.shifts, self.moved = [], []
        for a in (S - S[0]) % p:                 # a period maps S[0] into S
            j = where[(S + a) % p @ w]
            if (j >= 0).all():
                self.shifts.append(a)
                self.moved.append(j)
        self.moved = np.array(self.moved)
        self.dim_period = _log(len(self.shifts), p)
        # g is affine on S  <=>  checks @ g = 0
        self.checks = nullspace(np.hstack([np.ones((N, 1), dtype=np.int64), S]).T, p)

    def report(self, phi):
        phi = np.asarray(phi, dtype=np.int64)
        d = (phi[self.moved] - phi) % self.p               # one derivative per period
        ok = ~((d @ self.checks.T) % self.p).any(axis=1)
        return NullityReport(self.dim_span, self.dim_period, _log(int(ok.sum()), self.p))


def nullity(S, phi, p):
    """Nullity of |S|^{-1/2} sum_i omega^{phi[i]} |S[i]>."""
    return PhaseDial(S, p).report(phi)


def nullity_family(p, f, h, phi=None):
    """Nullity of the four-qudit state Psi_{f,h,phi}."""
    return nullity(support(p, f, h), phase_table(p, phi), p)


def support_nullity(p, f, h):
    return nullity_family(p, f, h).nullity


def stabilizer_order_bruteforce(S, phi, p, tol=1e-9):
    """Count all p^{2n} Pauli labels with |<psi|P|psi>| = 1, by FFT."""
    S = np.asarray(S)
    n = S.shape[1]
    psi = np.zeros((p,) * n, dtype=complex)
    psi[tuple(S.T)] = np.exp(2j * np.pi * (np.asarray(phi) % p) / p) / np.sqrt(len(S))
    count = 0
    for a in np.ndindex(*(p,) * n):
        overlap = np.conj(np.roll(psi, a, axis=tuple(range(n)))) * psi
        if np.abs(overlap).sum() < 1 - tol:       # Cauchy-Schwarz: no label b can reach 1
            continue
        count += int((np.abs(np.fft.fftn(overlap)) > 1 - tol).sum())
    return count
