"""Algorithm S2 (sparse midpoint evaluation of the Wigner one-norm) and the
closed forms used for larger primes.  Mana is log of the one-norm (natural log).
"""
import math
import numpy as np
from .maps import support, phase_table, legendre


def wigner_norm(S, phi, p):
    """sum_u |W(u)| of |S|^{-1/2} sum_i omega^{phi[i]} |S[i]>.

    Ordered pairs (u, v) of support words are grouped by midpoint q = (u+v)/2;
    a Fourier transform over the half-difference t = (u-v)/2 gives W(q, .).
    """
    S = np.asarray(S, dtype=np.int64)
    N, n = S.shape
    half = (p + 1) // 2
    w = p ** np.arange(n - 1, -1, -1)
    key = (S[:, None] + S[None]) * half % p @ w
    disp = (S[:, None] - S[None]) * half % p @ w
    amp = np.exp(2j * np.pi * ((phi[:, None] - phi[None]) % p) / p) / N
    key, disp, amp = key.ravel(), disp.ravel(), amp.ravel()
    order = np.argsort(key, kind="stable")
    key, disp, amp = key[order], disp[order], amp[order]
    cut = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
    total = 0.0
    for i, j in zip(cut[:-1], cut[1:]):
        g = np.zeros(p ** n, dtype=complex)
        g[disp[i:j]] = amp[i:j]                    # t determines the pair once q is fixed
        total += np.abs(np.fft.fftn(g.reshape((p,) * n))).sum()
    return total / p ** n


def mana(p, f, h, phi=None):
    return math.log(wigner_norm(support(p, f, h), phase_table(p, phi), p))


def cubic_state_mana(p, kappa=1):
    """Mana of p^{-1/2} sum_z omega^{kappa z^3} |z>."""
    z = np.arange(p)
    return math.log(wigner_norm(z[:, None], kappa * z ** 3 % p, p))


def wigner_norm_graph(p, *maps):
    """Norm of p^{-1/2} sum_y |y, q_1(y), q_2(y), ...>, for unphased supports."""
    y = np.arange(p)
    return wigner_norm(np.stack([y] + [np.asarray(q) for q in maps], axis=1), 0 * y, p)


def one_qudit_wigner_norm(psi):
    """Wigner one-norm of an arbitrary one-qudit state vector (odd prime length)."""
    p = len(psi)
    q, t = np.indices((p, p))
    c = psi[(q + t) % p] * np.conj(psi[(q - t) % p])
    return np.abs(np.fft.fft(c, axis=1)).sum() / p


# --- phase gamma x^2 y on an arbitrary AME support ---------------------------

def _pair_constant(p):
    """sum_A |omega^A + chi(-1) omega^-A|."""
    x = math.pi / (2 * p)
    return 2 / math.sin(x) if p % 4 == 1 else 2 / math.tan(x)


def mana_ceiling_quadratic(p):
    """Upper bound on mana(Psi_{f,h,gamma x^2 y}), the same for every f, h, gamma."""
    return math.log(1 + (p - 1) / (2 * math.sqrt(p)) * _pair_constant(p))


def wigner_norm_quadratic(p, f, h, gamma=1):
    """Exact Wigner one-norm of Psi_{f,h,gamma x^2 y}.

    For a midpoint y-value m the displacements tau split into classes with equal
    (h(m+tau)+h(m-tau), f(m+tau)+f(m-tau)).  A class {0} or {tau,-tau} is summed in
    closed form; larger classes are summed over all remaining phase-space labels.
    """
    f, h = np.asarray(f), np.asarray(h)
    half = (p + 1) // 2
    T = np.arange(p)
    total, generic = 0.0, True
    chi = np.array([legendre(2 * gamma * t, p) for t in T])
    inv8 = np.array([pow(8 * gamma * int(t), p - 2, p) if t else 0 for t in T])
    sq, mult = np.unique(T * T % p, return_counts=True)
    for m in range(p):
        a, b = (m + T) % p, (m - T) % p
        classes = {}
        for t in T:
            classes.setdefault(((h[a[t]] + h[b[t]]) % p, (f[a[t]] + f[b[t]]) % p), []).append(int(t))
        for cl in classes.values():
            if cl == [0]:
                total += p ** 5
            elif len(cl) == 2 and 0 not in cl:
                total += p ** 4 * math.sqrt(p) * _pair_constant(p)
            else:
                generic = False
                tau = np.array(cl)
                v = np.stack([(h[a[tau]] - h[b[tau]]) * half % p, tau,
                              (f[a[tau]] - f[b[tau]]) * half % p], axis=1)
                rho = np.stack(np.unravel_index(np.arange(p ** 3), (p,) * 3), axis=1)
                E = 2 * rho @ v.T % p                               # p^3 x |class|
                U = np.exp(-2j * np.pi * E / p)
                nz = tau != 0
                g1 = np.exp(2j * np.pi * (T * T % p) / p).sum()
                for q2, mq in zip(sq, mult):                        # q2 = q_1^2
                    for c2, mc in zip(sq, mult):                    # c2 = c^2
                        coef = np.where(nz, chi[tau] * g1 * np.exp(
                            2j * np.pi * ((2 * gamma * tau * q2 - c2 * inv8[tau]) % p) / p),
                            p if c2 == 0 else 0)
                        total += mq * mc * np.abs(U @ coef).sum()
    return total / p ** 6, generic


def negativity_by_position(S, phi, p):
    """Negativity N(q) = sum_r max(0, -W(q, r)) at every position q in F_p^n.

    Returns (N, occupied): N has shape (p,)*n and occupied marks the positions that
    are midpoints of two support words.  N.sum() equals (exp(mana) - 1)/2.
    """
    S = np.asarray(S, dtype=np.int64)
    n, half = S.shape[1], (p + 1) // 2
    w = p ** np.arange(n - 1, -1, -1)
    key = ((S[:, None] + S[None]) * half % p @ w).ravel()
    disp = ((S[:, None] - S[None]) * half % p @ w).ravel()
    amp = (np.exp(2j * np.pi * ((phi[:, None] - phi[None]) % p) / p) / len(S)).ravel()
    N, occ = np.zeros(p ** n), np.zeros(p ** n, dtype=bool)
    for q in np.unique(key):
        k = np.flatnonzero(key == q)
        g = np.zeros(p ** n, dtype=complex)
        g[disp[k]] = amp[k]
        W = np.fft.fftn(g.reshape((p,) * n)).real / p ** n
        W[np.abs(W) < 1e-14] = 0
        N[q], occ[q] = -W[W < 0].sum(), True
    return N.reshape((p,) * n), occ.reshape((p,) * n)
