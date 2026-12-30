"""Algorithm S1: circuit for Psi_{f,h,phi}, plus a small state-vector simulator.

Gates are tuples:
  ("F", q)             Fourier gate
  ("SUM", c, t, a)     |u,v> -> |u, v + a u>
  ("P", q, table)      basis permutation |y> -> |table[y]>
  ("M", q, k)          cubic phase |z> -> omega^{k z^3} |z>
  ("Q", q, k)          quadratic phase omega^{k z^2} (Clifford)
  ("CZ", q1, q2, k)    omega^{k z1 z2} (Clifford)
"""
import numpy as np
from .maps import support, phase_table, is_permutation


def cube_terms(cubic, p):
    """Write a3 x^3 + b3 x^2 y + c3 x y^2 + d3 y^3 as a sum of k*(u x + v y)^3."""
    a, b, c, d = (int(t) % p for t in cubic)
    six = pow(6, p - 2, p)
    terms = {}

    def add(u, v, k):
        terms[(u % p, v % p)] = (terms.get((u % p, v % p), 0) + k) % p

    add(1, 0, a)
    add(0, 1, d)
    if b:  # x^2 y = ((x+y)^3 - (x-y)^3 - 2 y^3)/6
        add(1, 1, b * six); add(1, -1, -b * six); add(0, 1, -2 * b * six)
    if c:  # x y^2 = ((x+y)^3 + (x-y)^3 - 2 x^3)/6
        add(1, 1, c * six); add(1, -1, c * six); add(1, 0, -2 * c * six)
    return [(u, v, k) for (u, v), k in terms.items() if k]


def synthesize(p, f, h, cubic=(0, 0, 0, 0)):
    """Circuit preparing Psi_{f,h,phi} from |0000> for a homogeneous cubic phase."""
    y = np.arange(p)
    if p <= 3 or not all(is_permutation(q, p) for q in (h, f, (f - y) % p)):
        raise ValueError("need p > 3 and h, f, f - id permutations")
    c = [("F", 0), ("F", 1)]
    for u, v, k in cube_terms(cubic, p):
        if u == 0:
            c.append(("M", 1, k * v ** 3 % p))
        elif v == 0:
            c.append(("M", 0, k * u ** 3 % p))
        else:  # u x + v y = v (y + u v^{-1} x), computed in place on register 2
            w = u * pow(v, p - 2, p) % p
            c += [("SUM", 0, 1, w), ("M", 1, k * v ** 3 % p), ("SUM", 0, 1, -w % p)]
    c += [("SUM", 0, 2, 1), ("SUM", 1, 2, 1), ("SUM", 1, 3, 1)]
    c.append(("P", 3, np.asarray(f)))
    c.append(("SUM", 0, 3, 1))
    if not np.array_equal(h, y):
        c.append(("P", 1, np.asarray(h)))
    return c


def is_affine_map(q, p):
    q = np.asarray(q)
    return np.array_equal(q % p, (q[0] + (q[1] - q[0]) * np.arange(p)) % p)


def gate_counts(circuit, p):
    n = {"fourier": 0, "sum": 0, "cubic": 0, "nonaffine_permutations": 0}
    for g in circuit:
        if g[0] == "F":
            n["fourier"] += 1
        elif g[0] == "SUM":
            n["sum"] += 1
        elif g[0] == "M":
            n["cubic"] += 1
        elif g[0] == "P" and not is_affine_map(g[2], p):
            n["nonaffine_permutations"] += 1
    return n


def simulate(circuit, p, n=4):
    psi = np.zeros((p,) * n, dtype=complex)
    psi[(0,) * n] = 1
    idx = np.indices((p,) * n)
    w = np.exp(2j * np.pi / p)
    F = w ** (np.outer(np.arange(p), np.arange(p)) % p) / np.sqrt(p)
    for g in circuit:
        if g[0] == "F":
            psi = np.moveaxis(np.tensordot(F, psi, axes=(1, g[1])), 0, g[1])
        elif g[0] == "M":
            psi = psi * w ** (g[2] * idx[g[1]] ** 3 % p)
        elif g[0] == "Q":
            psi = psi * w ** (g[2] * idx[g[1]] ** 2 % p)
        elif g[0] == "CZ":
            psi = psi * w ** (g[3] * idx[g[1]] * idx[g[2]] % p)
        else:
            new = list(idx)
            if g[0] == "SUM":
                new[g[2]] = (idx[g[2]] + g[3] * idx[g[1]]) % p
            elif g[0] == "P":
                new[g[1]] = g[2][idx[g[1]]]
            out = np.zeros_like(psi)
            out[tuple(new)] = psi
            psi = out
    return psi


def target_state(p, f, h, phi=None):
    psi = np.zeros((p,) * 4, dtype=complex)
    psi[tuple(support(p, f, h).T)] = np.exp(2j * np.pi * phase_table(p, phi) / p) / p
    return psi
