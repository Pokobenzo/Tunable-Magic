# Tunable-Magic

Code and data for *Tunable magic in finite-field perfect tensors: A complete Pauli-nullity hierarchy*.

The paper studies four-qudit absolutely maximally entangled (AME) states over a prime field F_p,

    |Psi_{f,h,phi}> = (1/p) sum_{x,y} omega^{phi(x,y)} |x> |h(y)> |x+y> |x+f(y)>,

where `f` and `h` are maps on F_p and `phi` is a phase function. The entanglement depends on `f` and `h` only through three permutation conditions. The magic (non-stabilizerness) can be tuned: the Pauli nullity takes every value 0, 1, 2, 3, 4 for each prime p >= 7. At p = 7, no state with a nonlinear `f` is equivalent under local unitaries to a stabilizer state, whatever `h` and `phi` are.

## Layout

| Path | Contents |
|---|---|
| `tunable_magic/nullity.py` | Algorithm 1: exact Pauli nullity, split into a support part and a phase part, plus an independent brute-force count |
| `tunable_magic/synthesis.py` | Algorithm S1: circuit for a cubic phase, gate counts, and a state-vector simulator |
| `tunable_magic/mana.py` | Algorithm S2: mana from midpoints, the closed forms for the phase x²y, and the negativity at each position |
| `tunable_magic/local.py` | Four-copy invariants that decide which states cannot be turned into stabilizer states by local unitaries |
| `tunable_magic/maps.py` | Cyclotomic orthomorphisms, inversion, supports, and phase tables |
| `tests/` | Numerical checks of the statements in the paper |
| `scripts/run_census.py` | Writes every number behind the figures and tables to `data/` (about three minutes) |
| `scripts/make_figures.py` | Draws the figures into `figures/` |

## Use

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/run_census.py
python scripts/make_figures.py
```

```python
import tunable_magic as tm

p = 7
f = tm.cyclotomic(p, 3, 5)      # nonlinear orthomorphism
h = tm.inversion(p)             # y -> 1/y, with 0 -> 0
phase = lambda x, y: x * x * y

r = tm.nullity_family(p, f, h, phase)
print(r.support_part, r.phase_part, r.nullity)   # 3 1 4
print(tm.mana(p, f, h, phase))                   # 2.392044...

circuit = tm.synthesize(p, f, h, cubic=(0, 1, 0, 0))   # a x^3 + b x^2 y + c x y^2 + d y^3
print(tm.gate_counts(circuit, p))
```

## Data

| File | Contents |
|---|---|
| `data/family_p7.csv` | Nullity and mana of 20,051 members of the family at p = 7, with the maps and phase of each. `f(0..6)` and `h(0..6)` list the values at 0, ..., 6; `cubic_abcd` lists the coefficients of x³, x²y, xy², y³ |
| `data/bounds_vs_p.csv` | Mana of the states of each nullity for primes from 7 to 37, and the lower bounds on magic states that follow |
| `data/summary.json` | Census of all supports and of all 32,845,680 (support, cubic phase) pairs at p = 7, the largest one-qudit mana found numerically, and the local-unitary invariants |

## Figures

![Nullity from support and phase](figures/phase_dial.png)

![Wigner negativity by position](figures/negativity_maps.png)
