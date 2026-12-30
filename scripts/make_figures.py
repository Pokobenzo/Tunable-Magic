"""Draw the paper's four data figures from data/ (run run_census.py first)."""
import csv, json, math, pathlib, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tunable_magic as tm

INK, GREY = "#111111", "#666666"
LEVEL = ["#EDEDED", "#CFCFCF", "#ABABAB", "#5E5E5E", "#1E1E1E"]     # nullity 0..4, light to dark

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.dpi": 400, "axes.titlelocation": "left"})


def letter(ax, s, dx=-0.02, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="right", va="bottom")


def centred(p):
    return np.roll(np.arange(p), p // 2), [str(v) for v in range(-(p // 2), p // 2 + 1)]


def phase_dial(p=7):
    """(a) nullity of every cubic phase on the affine support; (b) census of the family."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.35), gridspec_kw={"wspace": 0.5})
    order, names = centred(p)
    x, y = np.divmod(np.arange(p * p), p)
    dial = tm.PhaseDial(tm.support(p, tm.affine(p, 2), tm.identity(p)), p)
    img = np.empty((p * p, p * p), int)
    for i, (d, c) in enumerate((d, c) for d in order for c in order):
        for j, (a, b) in enumerate((a, b) for a in order for b in order):
            img[i, j] = dial.report((a * x ** 3 + b * x * x * y + c * x * y * y + d * y ** 3) % p).nullity
    cmap = ListedColormap(["#000000", "#7A7A7A", "#EAEAEA"])
    ax.imshow(img, cmap=cmap, vmin=-.5, vmax=2.5, origin="lower", interpolation="nearest")
    for k in range(1, p):
        ax.axhline(k * p - .5, color="white", lw=0.9); ax.axvline(k * p - .5, color="white", lw=0.9)
    mid = np.arange(p) * p + p // 2
    ax.set_xticks(mid, names); ax.set_yticks(mid, names)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xlabel(r"$a$, coefficient of $x^3$  (inside a block: $b$)")
    ax.set_ylabel(r"$d$, coefficient of $y^3$  (inside a block: $c'$)")
    for col, lab, xx in (("#000000", r"$\nu_p=0$  (1)", 0.0), ("#7A7A7A", r"$\nu_p=1$  (48)", 0.30), ("#EAEAEA", r"$\nu_p=2$  (2352)", 0.64)):
        ax.add_patch(plt.Rectangle((xx, 1.03), .035, .035, transform=ax.transAxes, color=col, clip_on=False))
        ax.text(xx + .05, 1.047, lab, transform=ax.transAxes, fontsize=7, va="center")
    letter(ax, "(a)", dx=-.05, dy=1.02)

    cen = json.load(open(ROOT / "data/summary.json"))["cubic_family_census"]
    rows, cols = [0, 2, 3], [0, 1, 2]
    what = {0: "both maps\nlinear", 2: "one linear\nrelation", 3: "no linear\nrelation"}
    for i, s in enumerate(rows):
        for j, q in enumerate(cols):
            v = cen.get(f"{s}+{q}")
            box = dict(xy=(j + .03, i + .04), width=.94, height=.92)
            if v is None:
                bx.add_patch(plt.Rectangle(**box, fc="white", ec="#BBBBBB", lw=.7, ls=(0, (3, 2))))
                bx.text(j + .5, i + .5, "impossible", ha="center", va="center", fontsize=7, color=GREY)
                continue
            nu = s + q
            bx.add_patch(plt.Rectangle(**box, fc=LEVEL[nu], ec="none"))
            tc = "white" if nu >= 3 else INK
            bx.text(j + .5, i + .62, rf"$\nu_p={nu}$", ha="center", va="center", fontsize=11, color=tc)
            bx.text(j + .5, i + .29, f"{v:,}\nstates".replace(",", "\u2009"), ha="center", va="center", fontsize=7, color=tc)
    bx.set_xlim(0, 3); bx.set_ylim(0, 3); bx.set_aspect("equal")
    bx.set_xticks([.5, 1.5, 2.5], ["0", "1", "2"])
    bx.set_yticks([.5, 1.5, 2.5], [f"{s}: {what[s]}" for s in rows])
    bx.tick_params(length=0); [s.set_visible(False) for s in bx.spines.values()]
    bx.set_xlabel("nullity added by the phase"); bx.set_ylabel("nullity of the support alone")
    letter(bx, "(b)", dx=-.05, dy=1.02)
    return fig


def tiers(p=7):
    f, c, i, iota = tm.cyclotomic(p, 3, 5), tm.affine(p, 2), tm.identity(p), tm.inversion(p)
    return [(r"$\nu_p=0$: affine, no phase", c, i, None),
            (r"$\nu_p=1$: affine, $y^3$", c, i, lambda x, y: y ** 3),
            (r"$\nu_p=2$: affine, $x^3+y^3$", c, i, lambda x, y: x ** 3 + y ** 3),
            (r"$\nu_p=2$: nonlinear $f$, no phase", f, i, None),
            (r"$\nu_p=3$: nonlinear $f$, $x^2y$", f, i, lambda x, y: x * x * y),
            (r"$\nu_p=4$: nonlinear $f,h$, $x^2y$", f, iota, lambda x, y: x * x * y)]


def negativity_maps(p=7):
    """Negativity at each of the p^4 positions; rows (q1,q3), columns (q2,q4)."""
    data = [(lab, *tm.negativity_by_position(tm.support(p, f, h), tm.phase_table(p, ph), p))
            for lab, f, h, ph in tiers(p)]
    top = max(N.max() for _, N, _ in data)
    cmap = LinearSegmentedColormap.from_list("neg", ["#C4C4C4", "#7A7A7A", "#000000"])
    cmap.set_bad(alpha=0)
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 5.0), gridspec_kw={"wspace": .1, "hspace": .3})
    for k, (ax, (lab, N, occ)) in enumerate(zip(axs.flat, data)):
        to2d = lambda A: A.transpose(0, 2, 1, 3).reshape(p * p, p * p)
        n2, o2 = to2d(N), to2d(occ)
        r, c = np.nonzero(o2 & (n2 < 1e-12))           # occupied, no negativity: open cells
        ax.scatter(c, r, s=5.2, marker="s", facecolor="white", edgecolor="black", lw=.45, zorder=3)
        im = ax.imshow(np.where(n2 >= 1e-12, n2, np.nan), cmap=cmap, vmin=0, vmax=top, interpolation="nearest", origin="lower")
        for j in range(1, p):
            ax.axhline(j * p - .5, color="#DDDDDD", lw=.4); ax.axvline(j * p - .5, color="#DDDDDD", lw=.4)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#999999")
        ax.set_xlabel(f"{int(occ.sum())} positions, negativity {N.sum():.2f}", fontsize=7, labelpad=3)
        if k % 3 == 0:
            ax.set_ylabel(r"position $(q_1,q_3)$")
        ax.set_title(f"({'abcdef'[k]}) " + lab, pad=4)
    cb = fig.colorbar(im, ax=axs, fraction=.022, pad=.015, aspect=34)
    cb.set_label("negativity at that position"); cb.outline.set_visible(False)
    fig.text(.45, .025, r"position $(q_2,q_4)$", ha="center", fontsize=8)
    return fig


KIND = [("affine support, phase", "white", "o", "phase only"),
        ("nonlinear support, no phase", "#9A9A9A", "s", "support only"),
        ("nonlinear support and phase", "#222222", "D", "both")]


def family_scatter(p=7):
    g = defaultdict(list)
    for r in csv.DictReader(open(ROOT / "data/family_p7.csv")):
        g[int(r["nullity"]), r["mechanism"]].append(float(r["mana"]))
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    rng = np.random.default_rng(0)
    unit = .5 * math.log(p)
    for k in range(1, 5):
        if k * unit < 3.05:
            ax.axhline(k * unit, color="#BBBBBB", lw=.7, ls=(0, (4, 3)), zorder=0)
            ax.text(4.52, k * unit + .03, f"{k}" + r"$\times\frac{1}{2}\log 7$", fontsize=7, color=GREY, ha="right", va="bottom")
    ax.scatter([0], [0], s=26, color=INK, marker="*", zorder=3, lw=0)
    ax.annotate("stabilizer\nstate", (0, 0), (0.0, .16), fontsize=7, ha="center", color=GREY)
    place = {(1, 0): 0, (2, 0): -.26, (2, 1): 0, (2, 2): .26, (3, 1): -.17, (3, 2): .15, (4, 2): 0}
    for j, (kind, col, mk, lab) in enumerate(KIND):
        for nu in range(5):
            v = np.array(g.get((nu, kind), []))
            if not len(v) or nu == 0:
                continue
            u = np.unique(np.round(v, 6))
            xx = nu + place[nu, j] + rng.uniform(-.085, .085, len(u)) * (len(u) > 12)
            ax.scatter(xx, u, s=10 if len(u) > 12 else 17, marker=mk, facecolor=col, edgecolor="white" if col == "#222222" else INK,
                       lw=.25 if col == "#222222" else .6, zorder=3)
        ax.scatter([], [], s=17, marker=mk, facecolor=col, label=lab, edgecolor="white" if col == "#222222" else INK,
                   lw=.25 if col == "#222222" else .6)
    hi = max(v for (nu, _), vs in g.items() if nu == 2 for v in vs)
    lo = min(v for (nu, _), vs in g.items() if nu == 4 for v in vs)
    ax.annotate("", (3.9, lo), (1.83, hi), arrowprops=dict(arrowstyle="-", color=INK, lw=.8, ls=":"), zorder=1)
    ax.text(4.5, 1.42, "more nullity, less mana", fontsize=7, color=INK, ha="right", va="top")
    ax.set_xlim(-.45, 4.55); ax.set_ylim(-.12, 3.12)
    ax.set_xticks(range(5)); ax.set_xlabel(r"Pauli nullity $\nu_p$"); ax.set_ylabel(r"mana $\mathcal{M}$")
    ax.legend(loc="lower right", handletextpad=.2, borderaxespad=0.1)
    return fig


def certified_counts():
    rows = [{k: (v if k == "T4_equals_ceiling" else float(v)) for k, v in r.items()}
            for r in csv.DictReader(open(ROOT / "data/bounds_vs_p.csv"))]
    P = [r["p"] for r in rows]
    big = [q for q in range(7, 114) if all(q % d for d in range(2, int(q ** .5) + 1))]
    unit = lambda q: .5 * math.log(q)
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    style = {"T4": (4, INK, "D"), "T3": (3, INK, "s"), "T2phi": (2, INK, "o"), "T1": (1, INK, "^")}
    for k, (nu, col, mk) in style.items():
        ax.axhline(nu, color=col, lw=1.3, solid_capstyle="butt")
        if k in ("T1", "T2phi"):
            xs = big; ys = [nu * tm.cubic_state_mana(q) / unit(q) for q in big]
        else:
            xs = P; ys = [r["certified_" + k] for r in rows]
        ax.plot(xs, ys, ls="none", marker=mk, ms=3.4, mfc="#BBBBBB" if k == "T4" else "white", mec=col, mew=.8)
        ax.text(119, nu, rf"$\nu_p={nu}$", color=col, fontsize=8, va="center")
    q = np.array(big)
    ax.plot(q, [tm.mana_ceiling_quadratic(int(v)) / unit(v) for v in q], color=GREY, lw=.8, ls=(0, (4, 2)))
    ax.text(113, 2.66, r"ceiling, any support with $x^2y$", fontsize=7, color=GREY, ha="right", va="top")
    ax.plot([], [], color=INK, lw=1.6, label="certified by nullity")
    ax.plot([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=INK, mew=.9, label="certified by mana")
    ax.set_xlim(3, 116); ax.set_ylim(0, 4.75)
    ax.set_yticks(range(5)); ax.set_xticks([7, 20, 40, 60, 80, 100])
    ax.set_xlabel(r"local dimension $p$ (primes)"); ax.set_ylabel("lower bound on magic states")
    ax.legend(loc="upper left", ncols=2, handlelength=1.4, columnspacing=1.2, borderaxespad=0)
    return fig


FIGS = {"phase_dial": phase_dial, "negativity_maps": negativity_maps,
        "family_scatter": family_scatter, "certified_counts": certified_counts}

if __name__ == "__main__":
    ext = sys.argv[1:] or ["pdf", "png"]
    (ROOT / "figures").mkdir(exist_ok=True)
    for name, draw in FIGS.items():
        fig = draw()
        for e in ext:
            fig.savefig(ROOT / "figures" / f"{name}.{e}", bbox_inches="tight", pad_inches=.03)
        plt.close(fig)
