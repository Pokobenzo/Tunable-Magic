"""Maps on F_p, the support words of Eq. (support-map), and phase tables.

A map q: F_p -> F_p is stored as an integer array with q[y] = q(y).
A phase phi: F_p^2 -> F_p is a callable phi(x, y) returning an integer.
"""
import itertools
import numpy as np


def legendre(a, p):
    a = int(a) % p
    return 0 if a == 0 else (1 if pow(a, (p - 1) // 2, p) == 1 else -1)


def identity(p):
    return np.arange(p)


def affine(p, c):
    return c * np.arange(p) % p


def inversion(p):
    """iota(y) = y^{-1} for y != 0 and iota(0) = 0."""
    return np.array([pow(y, p - 2, p) if y else 0 for y in range(p)])


def cyclotomic(p, alpha, beta):
    """f(y) = alpha*y on nonzero squares, beta*y on non-squares, f(0) = 0."""
    return np.array([0] + [(alpha if legendre(y, p) == 1 else beta) * y % p for y in range(1, p)])


def cyclotomic_pairs(p):
    """All ordered pairs alpha != beta for which `cyclotomic` is an orthomorphism."""
    L = lambda a: legendre(a, p)
    r = range(2, p)
    return [(a, b) for a in r for b in r
            if a != b and L(a) == L(b) and L(a - 1) == L(b - 1)]


def is_permutation(q, p):
    return len(set(int(v) % p for v in q)) == p


def permutations_fixing_zero(p):
    for q in itertools.permutations(range(1, p)):
        yield np.array((0,) + q)


def orthomorphisms(p):
    """All f with f(0) = 0 such that f and f - id are permutations (small p only)."""
    y = np.arange(p)
    return [f for f in permutations_fixing_zero(p) if is_permutation((f - y) % p, p)]


def support(p, f, h):
    """Words s(x,y) = (x, h(y), x+y, x+f(y)), ordered by p*x + y."""
    x, y = np.divmod(np.arange(p * p), p)
    return np.stack([x, h[y] % p, (x + y) % p, (x + f[y]) % p], axis=1)


def phase_table(p, phi):
    x, y = np.divmod(np.arange(p * p), p)
    if phi is None:
        return np.zeros(p * p, dtype=int)
    return np.array([int(phi(int(a), int(b))) % p for a, b in zip(x, y)])
