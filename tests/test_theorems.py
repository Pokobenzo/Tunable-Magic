"""One test per statement in the paper.  Run with:  python -m pytest -q"""
import itertools, math
from collections import Counter
import numpy as np
import pytest
import tunable_magic as tm
from tunable_magic.nullity import rank

SQ = lambda g: (lambda x, y: g * x * x * y)


def tiers(p):
    a, b = tm.cyclotomic_pairs(p)[0]
    f, c, i, iota = tm.cyclotomic(p, a, b), tm.affine(p, 2), tm.identity(p), tm.inversion(p)
    return [(c, i, None), (c, i, lambda x, y: y ** 3), (f, i, None), (f, i, SQ(1)), (f, iota, SQ(1))]


def is_coset(S, p):
    have = set(map(tuple, S))
    return all(tuple((u + v - S[0]) % p) in have for u in S for v in S)


def marginals_uniform(S, p):
    """Every two-qudit marginal of an equal-modulus state on S is I/p^2, for any phase."""
    return all(len(Counter(map(tuple, S[:, list(I)]))) == p * p for I in itertools.combinations(range(4), 2))


def test_sse_counterexample_p5():
    S = np.array([(x, x ** 3 % 5) for x in range(5)])
    assert len(set(S[:, 1])) == 5 and not is_coset(S, 5)
    c = abs(np.exp(2j * np.pi * (S.sum(1) % 5) / 5).sum())
    assert c == pytest.approx((5 - math.sqrt(5)) / 2)            # neither 0 nor |S| = 5


def test_permutations_affine_at_2_and_3():
    for p in (2, 3):
        assert math.factorial(p) == p * (p - 1)


def test_sse_four_qudit_supports():
    f = tm.cyclotomic(7, 3, 5)
    S = tm.support(7, f, tm.identity(7))
    assert marginals_uniform(S, 7) and not is_coset(S, 7)


@pytest.mark.parametrize("p", [5, 7])
def test_ame_criterion_both_directions(p):
    y = np.arange(p)
    rng = np.random.default_rng(1)
    for _ in range(400):
        f, h = rng.integers(0, p, p), rng.integers(0, p, p)
        if rng.random() < .7: f = rng.permutation(p)
        if rng.random() < .7: h = rng.permutation(p)
        want = all(tm.is_permutation(q, p) for q in (f, h, (f - y) % p))
        assert marginals_uniform(tm.support(p, f, h), p) == want


def test_cyclotomic_criterion_and_count():
    for p in [q for q in range(5, 102) if all(q % d for d in range(2, q))]:
        assert len(tm.cyclotomic_pairs(p)) == (p - 3) * (p - 5) // 4
    for p in (7, 11, 13):
        y, ok = np.arange(p), set(tm.cyclotomic_pairs(p))
        for a in range(2, p):
            for b in range(2, p):
                f = tm.cyclotomic(p, a, b)
                orth = tm.is_permutation(f, p) and tm.is_permutation((f - y) % p, p)
                assert orth == (a == b or (a, b) in ok)


@pytest.mark.parametrize("p", [7, 11, 13, 17, 19])
def test_ladder_all_tiers(p):
    assert [tm.nullity_family(p, *t).nullity for t in tiers(p)] == [0, 1, 2, 3, 4]


def test_formula_against_bruteforce():
    p = 7
    for nu, t in enumerate(tiers(p)):
        S, ph = tm.support(p, *t[:2]), tm.phase_table(p, t[2])
        assert tm.stabilizer_order_bruteforce(S, ph, p) == p ** (4 - nu)
    rng, p = np.random.default_rng(3), 5
    for _ in range(25):                                          # random supports, three qudits
        N = rng.integers(1, 30)
        S = np.array([np.unravel_index(k, (p,) * 3) for k in rng.choice(p ** 3, N, replace=False)])
        ph = rng.integers(0, p, N)
        assert tm.stabilizer_order_bruteforce(S, ph, p) == p ** (3 - tm.nullity(S, ph, p).nullity)
    for _ in range(25):                                          # random cosets, quadratic/cubic phase
        k = rng.integers(1, 4)
        G = rng.integers(0, p, (k, 3))
        S = np.unique(np.array([np.array(c) @ G % p for c in np.ndindex(*(p,) * k)]), axis=0)
        A = rng.integers(0, p, (3, 3)); c = rng.integers(0, p, 3) * rng.integers(0, 2)
        ph = (np.einsum("ni,ij,nj->n", S, A, S) + S ** 3 @ c) % p
        assert tm.stabilizer_order_bruteforce(S, ph, p) == p ** (3 - tm.nullity(S, ph, p).nullity)


@pytest.mark.parametrize("p", [5, 7])
def test_zero_nullity_iff_coset(p):
    for f in tm.orthomorphisms(p):
        for h in itertools.islice(tm.permutations_fixing_zero(p), 0, None, 7 if p == 7 else 1):
            S = tm.support(p, f, h)
            nu = tm.support_nullity(p, f, h)
            assert nu in (0, 2, 3) and (nu == 0) == is_coset(S, p)


@pytest.mark.parametrize("p", [5, 7])
def test_cubic_classification(p):
    x, y = np.divmod(np.arange(p * p), p)
    dial = tm.PhaseDial(tm.support(p, tm.affine(p, 2), tm.identity(p)), p)
    n = Counter()
    for a, b, c, d in itertools.product(range(p), repeat=4):
        nu = dial.report((a * x ** 3 + b * x * x * y + c * x * y * y + d * y ** 3) % p).nullity
        assert nu == rank([[3 * a, b], [2 * b, 2 * c], [c, 3 * d]], p)
        n[nu] += 1
    assert n == {0: 1, 1: p * p - 1, 2: p ** 4 - p * p}


def test_small_prime_p5():
    fs = tm.orthomorphisms(5)
    assert sorted(map(tuple, fs)) == sorted(tuple(tm.affine(5, a)) for a in (2, 3, 4))
    f, h = tm.affine(5, 2), np.arange(5) ** 3 % 5
    assert tm.nullity_family(5, f, h).nullity == 2
    assert tm.nullity_family(5, f, h, SQ(1)).nullity == 3


def test_circuit_prepares_state():
    p = 7
    x3 = {0: (0, 0, 0, 0), 1: (0, 0, 0, 1), 2: (0, 0, 0, 0), 3: (0, 1, 0, 0), 4: (0, 1, 0, 0)}
    cubic_gates = [0, 1, 0, 3, 3]
    for k, t in enumerate(tiers(p)):
        circ = tm.synthesize(p, t[0], t[1], x3[k])
        assert np.allclose(tm.simulate(circ, p), tm.target_state(p, *t))
        assert tm.gate_counts(circ, p)["cubic"] == cubic_gates[k]
    rng = np.random.default_rng(0)
    for _ in range(10):
        a, b, c, d = map(int, rng.integers(0, p, 4))
        phi = lambda x, y: a * x ** 3 + b * x * x * y + c * x * y * y + d * y ** 3
        assert np.allclose(tm.simulate(tm.synthesize(p, *tiers(p)[4][:2], (a, b, c, d)), p),
                           tm.target_state(p, *tiers(p)[4][:2], phi))


def test_mana_values_p7():
    got = [tm.mana(7, *t) for t in tiers(7)]
    assert got == pytest.approx([0, .814835, 1.421707, 2.354255, 2.392044], abs=1e-6)
    both = tm.mana(7, tm.affine(7, 2), tm.identity(7), lambda x, y: x ** 3 + y ** 3)
    assert both == pytest.approx(2 * tm.cubic_state_mana(7))


def test_negativity_map_sums_to_mana():
    for t in tiers(5 + 2):
        S, ph = tm.support(7, *t[:2]), tm.phase_table(7, t[2])
        N, occ = tm.negativity_by_position(S, ph, 7)
        assert N.sum() == pytest.approx((math.exp(tm.mana(7, *t)) - 1) / 2)
        assert not N[~occ].any()


def test_x2y_adds_one_on_every_nonaffine_support():
    rng = np.random.default_rng(5)
    for p, fs in ((5, tm.orthomorphisms(5)), (7, tm.orthomorphisms(7))):
        for _ in range(300):
            f, h = fs[rng.integers(len(fs))], np.r_[0, 1 + rng.permutation(p - 1)]
            r = tm.nullity(tm.support(p, f, h), tm.phase_table(p, SQ(int(rng.integers(1, p)))), p)
            assert r.phase_part == (2 if r.support_part == 0 else 1)


def test_two_measures_disagree():
    """Same family, p = 7: a nullity-two state with more mana than a nullity-four state."""
    import csv, pathlib
    path = pathlib.Path(__file__).parents[1] / "data" / "family_p7.csv"
    rows = list(csv.DictReader(open(path)))
    pick = lambda nu, fn: fn((r for r in rows if r["nullity"] == nu), key=lambda r: float(r["mana"]))
    hi, lo = pick("2", max), pick("4", min)
    out = []
    for r in (hi, lo):
        f, h = (np.array([int(c) for c in r[k]]) for k in ("f(0..6)", "h(0..6)"))
        a, b, c, d = (int(v) for v in r["cubic_abcd"])
        phi = lambda x, y: a * x ** 3 + b * x * x * y + c * x * y * y + d * y ** 3
        assert tm.nullity_family(7, f, h, phi).nullity == int(r["nullity"])
        out.append(tm.mana(7, f, h, phi))
        assert out[-1] == pytest.approx(float(r["mana"]))
    assert out[0] > out[1] + 0.2


@pytest.mark.parametrize("p", [5, 7, 11])
def test_quadratic_phase_reduction_and_ceiling(p):
    rng, y = np.random.default_rng(p), np.arange(p)
    fs = tm.orthomorphisms(p) if p <= 7 else [tm.cyclotomic(p, *q) for q in tm.cyclotomic_pairs(p)]
    for _ in range(3 if p == 11 else 12):
        f, h = fs[rng.integers(len(fs))], np.r_[0, 1 + rng.permutation(p - 1)]
        g = int(rng.integers(1, p))
        fast, generic = tm.wigner_norm_quadratic(p, f, h, g)
        assert math.log(fast) == pytest.approx(tm.mana(p, f, h, SQ(g)), abs=1e-9)
        assert math.log(fast) <= tm.mana_ceiling_quadratic(p) + 1e-9
        if generic:
            assert math.log(fast) == pytest.approx(tm.mana_ceiling_quadratic(p))
        assert tm.mana_ceiling_quadratic(p) < 1.5 * math.log(p)


def test_one_qudit_ceiling():
    rng = np.random.default_rng(2)
    for p in (3, 5, 7, 11, 13):
        for _ in range(200):
            v = rng.normal(size=p) + 1j * rng.normal(size=p)
            assert tm.one_qudit_wigner_norm(v / np.linalg.norm(v)) <= math.sqrt(p) + 1e-9


def test_noise_formulas():
    p = 5
    psi = tm.target_state(p, tm.affine(p, 2), np.arange(p) ** 3 % p, SQ(2))
    S = tm.support(p, tm.affine(p, 2), np.arange(p) ** 3 % p)
    d = (S[:, None] != S[None]).sum(-1)
    assert Counter(d.ravel().tolist()) == {0: p * p, 3: 4 * p * p * (p - 1), 4: p * p * (p - 1) * (p - 3)}
    eta = .37
    assert (eta ** d).sum() / p ** 4 == pytest.approx((1 + 4 * (p - 1) * eta ** 3 + (p - 1) * (p - 3) * eta ** 4) / p ** 2)
    pur = 0
    e = .23
    for s in range(5):
        for A in itertools.combinations(range(4), s):
            B = [i for i in range(4) if i not in A]
            m = np.transpose(psi, B + list(A)).reshape(p ** len(B), -1)
            pur += (1 - e) ** (4 - s) * e ** s / p ** s * np.linalg.norm(m @ m.conj().T) ** 2
    F = (1 - e) ** 4 + 4 * (1 - e) ** 3 * e / p ** 2 + (6 * (1 - e) ** 2 * e ** 2 + 4 * (1 - e) * e ** 3 + e ** 4) / p ** 4
    assert pur == pytest.approx(F)


# --- local unitary equivalence -------------------------------------------------

def test_cubic_phases_on_linear_support_are_local():
    """x^3, y^3, (x+y)^3, (x+cy)^3 span all binary cubics; same for the squares."""
    for p in (5, 7, 11):
        for c in range(2, p):
            L = [(1, 0), (0, 1), (1, 1), (1, c)]
            assert rank([[u ** 3, 3 * u * u * v, 3 * u * v * v, v ** 3] for u, v in L], p) == 4
            assert rank([[u * u, 2 * u * v, v * v] for u, v in L], p) == 3


def test_invariant_is_local_unitary_invariant():
    """Contract four copies directly, before and after random local unitaries (p = 3)."""
    p, rng = 3, np.random.default_rng(4)
    psi = tm.target_state(p, tm.affine(p, 2), tm.identity(p), lambda x, y: x * y * y + x * x)

    def direct(v, s):
        L = "abcdefghijklmnop"
        s = (tuple(range(4)),) + s
        ket = ["".join(L[4 * r + a] for r in range(4)) for a in range(4)]
        bra = ["".join(L[4 * r + s[r][a]] for r in range(4)) for a in range(4)]
        return np.einsum(",".join(ket + bra), *[v] * 4, *[v.conj()] * 4, optimize="greedy")

    haar = lambda: np.linalg.qr(rng.normal(size=(p, p)) + 1j * rng.normal(size=(p, p)))[0]
    phi2 = np.einsum("abcd,ea,fb,gc,hd->efgh", psi, haar(), haar(), haar(), haar())
    for s in tm.contractions()[:6]:
        a = direct(psi, s)
        assert direct(phi2, s) == pytest.approx(a, abs=1e-10)
        val = tm.lu_invariant(p, tm.affine(p, 2), lambda x, y: x * y * y + x * x, s) / p ** 8
        assert min(abs(a - val), abs(a - np.conj(val))) < 1e-10


def test_phase_independent_invariant():
    rng = np.random.default_rng(8)
    for p in (5, 7, 11):
        for f in ([tm.affine(p, c) for c in range(2, p)] + [tm.cyclotomic(p, *q) for q in tm.cyclotomic_pairs(p)][:4]):
            n = tm.constant_phase_solutions(p, f)
            table = rng.integers(0, p, (p, p))                    # an arbitrary phase
            assert tm.lu_invariant(p, f, lambda x, y: table[x, y]) == pytest.approx(p * n)
            if tm.synthesis.is_affine_map(f, p):
                assert n == p


def test_no_nonlinear_f_at_p7_is_locally_stabilizer():
    fs = tm.orthomorphisms(7)
    n = [tm.constant_phase_solutions(7, f) for f in fs]
    lin = [tm.synthesis.is_affine_map(f, 7) for f in fs]
    assert lin.count(True) == 5 and all(v == (7 if a else 31) for v, a in zip(n, lin))


def test_monotonicity_under_measurement():
    """Prop. (monotonicity), n = 2, p = 5: measure random Paulis on random states of the class."""
    p, rng = 5, np.random.default_rng(6)
    w = np.exp(2j * np.pi / p)

    def order(psi):
        return sum(int((np.abs(np.fft.fftn(np.conj(np.roll(psi, a, axis=(0, 1))) * psi)) > 1 - 1e-8).sum())
                   for a in np.ndindex(p, p))

    q, r = np.indices((p, p))
    for _ in range(30):
        c = rng.integers(0, p, 5)
        psi = w ** ((c[0] * q ** 3 + c[1] * r ** 3 + c[2] * q * r + c[3] * q * q * r) % p) / p
        if rng.random() < .5:
            psi = psi * (r == (c[4] * q) % p); psi = psi / np.linalg.norm(psi)
        a, b = rng.integers(0, p, 2), rng.integers(0, p, 2)
        P = lambda v: np.roll(w ** ((b[0] * q + b[1] * r) % p) * v, tuple(a), axis=(0, 1))
        k, out, v = rng.integers(p), psi.copy(), psi
        lam = w ** int(k)
        for j in range(1, p):                                      # projector on one eigenspace of P
            v = P(v) / lam; out = out + v
        phase = 1.0                                                # P^p = 1 for p odd
        nrm = np.linalg.norm(out)
        if nrm < 1e-9:
            continue
        assert order(out / nrm) >= order(psi)


def test_mana_never_exceeds_half_nullity_log_p():
    import csv, pathlib
    for r in csv.DictReader(open(pathlib.Path(__file__).parents[1] / "data" / "family_p7.csv")):
        assert float(r["mana"]) <= int(r["nullity"]) * math.log(7) / 2 + 1e-9


def test_abundance_bound():
    p, n = 7, 0
    for q in tm.cyclotomic_pairs(p):
        f = tm.cyclotomic(p, *q)
        for h in itertools.islice(tm.permutations_fixing_zero(p), None):
            y = np.arange(p)
            n += rank([h, y, f], p) == 3
    assert (p - 1) * n >= (p - 1) * len(tm.cyclotomic_pairs(p)) * (math.factorial(p - 1) - p * p + 1)


def test_permutation_gate_clifford_iff_affine():
    p = 5
    for q in tm.permutations_fixing_zero(p):
        inv = np.argsort(q)                                        # P_q Z P_q^dagger has exponent q^{-1}
        assert tm.synthesis.is_affine_map(inv, p) == tm.synthesis.is_affine_map(q, p)


def test_quartic_phase_on_linear_support_is_not_local():
    v = tm.lu_invariant(7, tm.affine(7, 2), lambda x, y: x * x * y * y, ((1, 2, 3, 0), (3, 0, 1, 2), (2, 3, 0, 1)))
    assert abs(v) == pytest.approx(3 * 7 ** 3) and not tm.is_stabilizer_value(v, 7)
