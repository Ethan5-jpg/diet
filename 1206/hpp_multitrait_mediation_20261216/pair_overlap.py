"""Test the paired contrast where both DXA and CGM have observed calendar support."""
import time

import numpy as np
import pandas as pd

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined
from pair_coverage import M, ROLES, X, Y, basis, calibrate, solve_pair
from paths import design

SCHEMES = ("quarter", "year_days")
MODES = ("unweighted", "direct", "tilted")


def strata(d, scheme):
    label = d["first"].dt.to_period("Q").astype(str)
    if scheme == "year_days":
        duration = np.searchsorted([7, 10], d.days, side="right")
        label = d["first"].dt.year.astype(str)+"_"+pd.Series(duration, index=d.index).astype(str)
    return label+"-"+d.device.astype(str)


def restrict(d, scheme):
    d = d.dropna(subset=[X, M, "device", "meanCGM"]).copy()
    d["cell"] = strata(d, scheme)
    k = d.fatmass.notna().groupby(d.cell)
    total, paired = k.transform("size"), k.transform("sum")
    keep = total.ge(30) & paired.ge(15) & (paired/total).ge(.25)
    t = d.loc[keep].copy()
    return t, dict(available=len(d), measured=int(d.fatmass.count()), empty=int(paired.eq(0).sum()),
                   thin=int((paired/total < .25).sum()), target=len(t), selected=int(t.fatmass.count()),
                   cells=int(t.cell.nunique()), measured_families=int(t.loc[t.fatmass.notna(), FAM].nunique()))


def weights(counts, cell, measured, z, init=None):
    want = np.bincount(cell, weights=counts)
    got = np.bincount(cell[measured], weights=counts[measured], minlength=len(want))
    if np.any((got == 0) & (want != 0)):
        return None
    base = counts[measured]
    c = cell[measured]
    d = base*want[c]/np.maximum(got[c], 1.)
    check(np.allclose(np.bincount(c, weights=d, minlength=len(want)), want), "calendar totals")
    centre = (counts@z)/counts.sum()
    tilted, theta = calibrate(z[measured]-centre, d, .05, init)
    return (base/base.sum(), d/d.sum(), tilted), theta


def analyse(d, scheme, draws, seed):
    t, r = restrict(d, scheme)
    if r["measured_families"] < 100:
        return dict(**r, status="low support")
    cell = pd.factorize(t.cell)[0]
    g = pd.factorize(t[FAM])[0]
    groups = int(g.max()+1)
    a = t.fatmass.notna().to_numpy()
    u, q, v, _, _ = design(t, X, M, Y, device=True)
    check(u.index.equals(t.index[a]), "same pairs")
    z = basis(t, "glucose")
    fit = solve_pair(q, v)
    w, theta = weights(np.ones(len(t)), cell, a, z)
    rng = np.random.default_rng(seed)
    j, skipped = 0, 0
    b = np.empty((draws, 3, 2))
    while j < draws:
        mult = np.bincount(rng.integers(0, groups, groups), minlength=groups)[g].astype(float)
        values = weights(mult, cell, a, z, theta)
        if values is None:
            skipped += 1
            check(skipped < draws//5+5, "many empty cells")
            continue
        for i, ww in enumerate(values[0]):
            b[j, i] = fit(ww)
        j += 1
    results = {}
    tail = .025/(len(MODES)*len(SCHEMES))
    for i, mode in enumerate(MODES):
        y = fit(w[i])
        p, q = b[:, i].T
        gap = np.quantile(abs(p)-abs(q), [tail, 1-tail])
        sub = np.quantile(p-q, [tail/2, 1-tail/2])
        add = np.quantile(p+q, [tail/2, 1-tail/2])
        results[mode] = dict(fat=float(y[0]), mean=float(y[1]), gap=float(abs(y[0])-abs(y[1])),
                             ci=gap.tolist(), minus=sub.tolist(), plus=add.tolist(),
                             larger=bool(max(sub[1], add[1]) < 0 or min(sub[0], add[0]) > 0),
                             maximum=float(w[i].max()*len(u)), effective=float(1./(w[i]@w[i])),
                             imbalance=float(np.max(np.abs(w[i]@z[a]))))
    return dict(**r, seed=seed, draws=draws, skipped=skipped, results=results)


def main():
    dest = EXTRA/"overlap.json"
    check(not dest.exists(), "calendar overlap already present")
    start = time.monotonic()
    d = joined()
    out = {}
    for i, role in enumerate(ROLES):
        for j, scheme in enumerate(SCHEMES):
            r = out[role+"_"+scheme] = analyse(d.loc[d.role.eq(role)], scheme, 2499, 290327+10*i+j)
            print(role, scheme, {k: v for k, v in r.items() if k != "results"}, flush=True)
            for k, row in r.get("results", {}).items():
                print(" %s ESS %.1f w %.2f SMD %.3f ab %+.5f %+.5f gap %.5f [%.5f,%.5f]" %
                      (k, row["effective"], row["maximum"], row["imbalance"], row["fat"], row["mean"],
                       row["gap"], *row["ci"]), row["larger"], flush=True)
    write(dest, dict(results=out, code=sha(STUDY/"pair_overlap.py"), elapsed=time.monotonic()-start))
    print("PAIR OVERLAP COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
