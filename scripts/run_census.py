"""Produce every number and data file used in the paper (about three minutes on one core)."""
import csv, json, math, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tunable_magic as tm
from tunable_magic.mana import wigner_norm
from tunable_magic.nullity import rank

OUT = ROOT / "data"
CEIL = lambda p: 0.5 * math.log(p)              # largest mana any one-qudit state can have


def cubic_table(p, c):
    x, y = np.divmod(np.arange(p * p), p)
    return (c[0] * x ** 3 + c[1] * x * x * y + c[2] * x * y * y + c[3] * y ** 3) % p


def support_census(p=7):
    """Nullity of every normalized support, without phase and with x^2 y."""
    counts = {"unphased": {}, "x2y": {}}
    fs, hs = tm.orthomorphisms(p), list(tm.permutations_fixing_zero(p))
    q = cubic_table(p, (0, 1, 0, 0))
    for f in fs:
        for h in hs:
            dial = tm.PhaseDial(tm.support(p, f, h), p)
            for name, ph in (("unphased", 0 * q), ("x2y", q)):
                nu = dial.report(ph).nullity
                counts[name][nu] = counts[name].get(nu, 0) + 1
    return {"p": p, "orthomorphisms": len(fs), "supports": len(fs) * len(hs), **counts}


def cubic_family_census(p=7):
    """Exact count of all (f, h, homogeneous cubic) triples by (support part, phase part).

    On a non-affine support the only periods are a(t,0).  The phase derivative is
    linear in the four cubic coefficients, so the phases that keep the symmetry
    number p^(4 - rank).
    """
    out = {}
    mono = [cubic_table(p, c) for c in np.eye(4, dtype=int)]
    for f in tm.orthomorphisms(p):
        for h in tm.permutations_fixing_zero(p):
            d = tm.PhaseDial(tm.support(p, f, h), p)
            s = d.dim_span - d.dim_period
            if d.dim_period == 2:
                cells = {(s, 0): 1, (s, 1): p * p - 1, (s, 2): p ** 4 - p * p}
            else:
                k = next(i for i, a in enumerate(d.shifts) if a.any())
                M = [d.checks @ (m[d.moved[k]] - m) % p for m in mono]
                keep = p ** (4 - rank(np.array(M), p))
                cells = {(s, 0): keep, (s, 1): p ** 4 - keep}
            for key, v in cells.items():
                out[key] = out.get(key, 0) + v
    return {f"{a}+{b}": v for (a, b), v in sorted(out.items())}


def family_mana(p=7, n_random=4000, seed=7):
    """(nullity, mana, mechanism, f, h, cubic) over the family at p = 7."""
    rows = []
    word = lambda q: "".join(str(int(v)) for v in q)
    x, y = np.divmod(np.arange(p * p), p)
    XY = np.stack([x, y], axis=1)
    dial = tm.PhaseDial(tm.support(p, tm.affine(p, 2), tm.identity(p)), p)
    for c in np.ndindex(p, p, p, p):            # every homogeneous cubic, affine support
        ph = cubic_table(p, c)
        m = math.log(wigner_norm(XY, ph, p))    # affine registers carry no mana
        rows.append((dial.report(ph).nullity, m, "affine support, phase",
                     word(tm.affine(p, 2)), word(tm.identity(p)), word(c)))
    fs, hs = tm.orthomorphisms(p), list(tm.permutations_fixing_zero(p))
    for f in fs:                                # every non-affine support, no phase
        for h in hs:
            nu = tm.support_nullity(p, f, h)
            if nu:
                rows.append((nu, math.log(tm.wigner_norm_graph(p, h, f)), "nonlinear support, no phase",
                             word(f), word(h), "0000"))
    rng = np.random.default_rng(seed)
    k = 0
    while k < n_random:                         # random support and random cubic phase
        f, h = fs[rng.integers(len(fs))], hs[rng.integers(len(hs))]
        c = rng.integers(0, p, 4)
        ph = cubic_table(p, c)
        S = tm.support(p, f, h)
        rep = tm.nullity(S, ph, p)
        if rep.support_part == 0 or not ph.any():
            continue
        rows.append((rep.nullity, math.log(wigner_norm(S, ph, p)), "nonlinear support and phase",
                     word(f), word(h), word(c)))
        k += 1
    return rows


def bounds_vs_p(primes=(7, 11, 13, 17, 19, 23, 29, 31, 37)):
    rows = []
    for p in primes:
        t = time.time()
        a, b = tm.cyclotomic_pairs(p)[0]
        f = tm.cyclotomic(p, a, b)
        cub = tm.cubic_state_mana(p)
        n3, _ = tm.wigner_norm_quadratic(p, f, tm.identity(p))
        n4, gen = tm.wigner_norm_quadratic(p, f, tm.inversion(p))
        m = {"T1": cub, "T2": math.log(tm.wigner_norm_graph(p, f)), "T2phi": 2 * cub,
             "T3": math.log(n3), "T4": math.log(n4)}
        rows.append({"p": p, "alpha": a, "beta": b, **{"mana_" + k: v for k, v in m.items()},
                     "ceiling_x2y": tm.mana_ceiling_quadratic(p), "T4_equals_ceiling": gen,
                     **{"certified_" + k: v / CEIL(p) for k, v in m.items()}})
        print(p, a, b, {k: round(v, 6) for k, v in m.items()}, gen, round(time.time() - t, 1), "s", flush=True)
    return rows


def best_one_qudit(p, starts=24, seed=0):
    """Largest one-qudit mana found by direct search (a lower bound on the true maximum)."""
    from scipy.optimize import minimize
    q, t = np.indices((p, p))
    plus, minus = (q + t) % p, (q - t) % p

    def cost(v):                                # Wigner one-norm and its gradient
        n = np.linalg.norm(v)
        z = (v[:p] + 1j * v[p:]) / n
        F = np.fft.fft(z[plus] * np.conj(z[minus]), axis=1).real
        B = np.fft.fft(np.sign(F), axis=1)      # sum_r sign W(q, r) omega^{-rt}
        g = np.zeros(p, complex)                # d/d conj(z) of sum |W|
        np.add.at(g, minus, B * z[plus])
        g = 2 * g / p
        g = np.r_[g.real, g.imag]
        val = np.abs(F).sum() / p
        x = v / n
        return -val, -(g - x * (g @ x)) / n

    rng, z = np.random.default_rng(seed), np.arange(p)
    x0 = [rng.normal(size=2 * p) for _ in range(starts)]
    for k in range(1, p):                       # every cubic state, slightly perturbed
        w = np.exp(2j * np.pi * (k * z ** 3 % p) / p)
        x0.append(np.r_[w.real, w.imag] + 1e-3 * rng.normal(size=2 * p))
    best = min((minimize(cost, x, jac=True, method="L-BFGS-B", options={"maxiter": 2000}) for x in x0),
               key=lambda r: r.fun).x
    s = best[:p] + 1j * best[p:]
    return math.log(tm.one_qudit_wigner_norm(s / np.linalg.norm(s)))


def local_unitary_data():
    """Four-copy invariants: which states can be equivalent to a stabilizer state."""
    sq = lambda x, y: x * x * y
    y = np.arange(7)
    out = {"n_f at p=7": {"".join(map(str, f)): tm.constant_phase_solutions(7, f) for f in tm.orthomorphisms(7)}}
    for p in (7, 11, 13, 17, 19, 23, 29, 31, 37):
        f = tm.cyclotomic(p, *tm.cyclotomic_pairs(p)[0])
        a = np.array([tm.lu_invariant(p, f, None, s) for s in tm.contractions()])
        b = np.array([tm.lu_invariant(p, f, sq, s) for s in tm.contractions()])
        out[p] = {"no phase": sorted({round(v.real) for v in a}),
                  "excluded without phase": any(not tm.is_stabilizer_value(v, p) for v in a),
                  "excluded with x2y": any(not tm.is_stabilizer_value(v, p) for v in b),
                  "phase changes an invariant": bool(np.abs(a - b).max() > 1e-6)}
        print(p, out[p], flush=True)
    return out


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    c = support_census(); print(c, flush=True)
    fam = cubic_family_census(); print(fam, sum(fam.values()), flush=True)
    rows = family_mana()
    write_csv("family_p7.csv", ["nullity", "mana", "mechanism", "f(0..6)", "h(0..6)", "cubic_abcd"],
              [(r[0], f"{r[1] + 0.0:.9f}", *r[2:]) for r in rows])
    print("family", len(rows), flush=True)
    b = bounds_vs_p()
    write_csv("bounds_vs_p.csv", list(b[0]), [list(r.values()) for r in b])
    one = {r["p"]: best_one_qudit(r["p"]) for r in b}
    print("one-qudit", one, flush=True)
    print("mana(Psi4) / largest one-qudit mana found:", {r["p"]: round(r["mana_T4"] / one[r["p"]], 3) for r in b}, flush=True)
    lu = local_unitary_data()
    json.dump({"support_census": c, "cubic_family_census": fam, "best_one_qudit_mana": one,
               "local_unitary_invariants": lu}, open(OUT / "summary.json", "w"), indent=1)
