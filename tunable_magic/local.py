"""Local-unitary invariants of the four-qudit family.

For permutations s2, s3, s4 of the four copies,

    I = <psi^{x4}| 1 x pi_{s2} x pi_{s3} x pi_{s4} |psi^{x4}>

does not change under local unitaries.  For a stabilizer state |I| is 0 or p^{-j/2}.
For Psi_{f,h,phi} the map h drops out, and p^8 I is a sum over the solutions of a small
system of equations in y_0..y_3 (one x is free, the others follow).
"""
import itertools
import math
import numpy as np

K = 4


def contractions():
    """The 24 choices for which 1, s2, s3, s4 differ on every copy.

    If two of the four agree on a copy, the AME property removes that copy, so these are
    the only four-copy contractions that can tell AME(4,p) states apart.
    """
    P = list(itertools.permutations(range(K)))
    far = lambda a, b: all(i != j for i, j in zip(a, b))
    e = tuple(range(K))
    return [(a, b, c) for a in P for b in P for c in P
            if all(far(u, v) for u, v in itertools.combinations((e, a, b, c), 2))]


def lu_invariant(p, f, phi=None, s=((1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))):
    """p^8 * I for Psi_{f,h,phi}; phi is a vectorised integer function of (x, y)."""
    s2, s3, s4 = s
    f = np.asarray(f, dtype=np.int64)
    y = np.stack(np.unravel_index(np.arange(p ** K), (p,) * K)).astype(np.int64)
    edges = [(a, s3[a], y[s3[a]] - y[s2[a]]) for a in range(K)]          # x_a - x_b = value
    edges += [(a, s4[a], f[y[s4[a]]] - f[y[s2[a]]]) for a in range(K)]
    x, known = [None] * K, [0]
    x[0] = np.zeros(p ** K, dtype=np.int64)
    while len(known) < K:
        for a, b, v in edges:
            if x[a] is None and x[b] is not None:
                x[a] = x[b] + v; known.append(a)
            elif x[b] is None and x[a] is not None:
                x[b] = x[a] - v; known.append(b)
    ok = np.ones(p ** K, dtype=bool)
    for a, b, v in edges:
        ok &= (x[a] - x[b] - v) % p == 0
    y, x = y[:, ok], [t[ok] % p for t in x]
    if phi is None:
        return complex(p * ok.sum())
    total = 0
    for shift in range(p):
        e = sum(phi((x[a] + shift) % p, y[a]) - phi((x[a] + shift) % p, y[s2[a]]) for a in range(K))
        total += np.exp(2j * np.pi * (e % p) / p).sum()
    return complex(total)


def is_stabilizer_value(v, p, tol=1e-6):
    """True if |v| is 0 or an integer power of sqrt(p)."""
    m = abs(v)
    if m < tol:
        return True
    j = 2 * math.log(m) / math.log(p)
    return abs(j - round(j)) < tol


def constant_phase_solutions(p, f):
    """#{(u,v,A) : A = f(u)-f(v-A) = f(v)-f(u-A)}, so that lu_invariant = p * count (default s)."""
    f = np.asarray(f, dtype=np.int64)
    u, v, A = np.meshgrid(*(np.arange(p),) * 3, indexing="ij")
    return int((((f[u] - f[(v - A) % p] - A) % p == 0) & ((f[v] - f[(u - A) % p] - A) % p == 0)).sum())
