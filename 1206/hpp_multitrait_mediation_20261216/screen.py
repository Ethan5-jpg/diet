"""Discovery-wide joint tests, multiplicity correction and a bounded shortlist."""
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from breadth import group
from inventory import FAM, PID, STUDY, WORK, check, sha, write
from paths import adjusted, clipped, many, orthogonal, zscore
from phenotypes import PANEL, panel
from scores import X_NAMES, confounders


def hypotheses():
    for x in X_NAMES:
        for m in ["gut_" + x, "oral_" + x, "gut_shannon", "oral_shannon", "panel3"]:
            yield x, m


def matrices(d, y):
    """Batch outcomes with matching missingness. No pooled complete-case requirement."""
    groups = defaultdict(list)
    for name in y:
        ok = np.isfinite(y[name].to_numpy(float))
        groups[group(name) == "cgm", np.packbits(ok).tobytes()].append(name)
    for (device, _), names in groups.items():
        rows = np.isfinite(y[names[0]].to_numpy(float))
        if device:
            rows &= d.device.notna().to_numpy()
        yield device, rows, names


def signs(c, exposures, mediators, ys, folds, target):
    """Within-fold sign stability for a screen, using the common discovery clipping."""
    agree = np.zeros(len(target), dtype=int)
    for fold in range(5):
        sample = folds == fold
        if sample.sum() < 30:
            continue
        q = orthogonal(c[sample])
        if sample.sum() - q.shape[1] < 10:
            continue
        a = np.column_stack([exposures[sample], mediators[sample], ys[sample]])
        z = a-q@(q.T@a)
        xx = z[:, 0] @ z[:, 0]
        if xx < 1.e-8:
            continue
        u = (z[:, 0] @ z[:, 1])/xx
        e = z[:, 1] - u*z[:, 0]
        if e@e < 1.e-8:
            continue
        agree += ((u * (e @ z[:, 2:])) * target > 0).astype(int)
    return agree


def screen(d, y):
    check(d.index.equals(y.index), "screen alignment")
    fam = d[FAM].to_numpy()
    folds = d.cv_fold.to_numpy(int)
    rows = []
    for i, (device, base, names) in enumerate(matrices(d, y)):
        if i % 100 == 0:
            print("mask", i, "tested", len(rows), flush=True)
        covs = {}
        block = y[names].to_numpy(float)
        for x, m in hypotheses():
            vx = d[x].to_numpy(float)
            vm = d[m].to_numpy(float)
            use = base & np.isfinite(vx) & np.isfinite(vm)
            key = np.packbits(use).tobytes()
            if key not in covs:
                g, unique = pd.factorize(fam[use])
                if len(unique) < 200:
                    covs[key] = None
                else:
                    c = confounders(d.loc[use], np.ones(use.sum(), dtype=bool), device)
                    z = clipped(block[use])
                    ok = (z.std(0) > 1.e-11) & (pd.DataFrame(block[use]).nunique().to_numpy() >= 10)
                    if ok.any():
                        covs[key] = c, orthogonal(c), g, zscore(z[:, ok]), np.asarray(names)[ok], len(unique)
                    else:
                        covs[key] = None
            if covs[key] is None:
                continue
            c, q, g, z, labs, families = covs[key]
            f = zscore(clipped(vx[use]))
            s = zscore(clipped(vm[use]))
            r = many(q, f, s, z, g)
            test = r["joint"] < .01
            agree = np.zeros(len(labs), dtype=int)
            if test.any():
                agree[test] = signs(c, f, s, z[:, test], folds[use], r["ab"][test])
            for j, name in enumerate(labs):
                record = {k: float(v if np.ndim(v) == 0 else v[j]) for k, v in r.items()}
                rows.append(dict(x=x, m=m, y=name, source=group(name), n=len(g), families=families,
                                 stable_folds=int(agree[j]) if test[j] else -1, **record))
    tests = pd.DataFrame(rows)
    check(not tests.duplicated(["x", "m", "y"]).any() and tests.joint.notna().all(), "invalid paths")
    tests["q"] = adjusted(tests.joint, "bh")
    tests["fixed"] = tests.x.eq("fiber") & tests.m.eq("gut_fiber") & tests.y.isin(PANEL)
    return tests.sort_values(["joint", "y", "x", "m"], kind="stable").reset_index(drop=True)


def select(tests):
    candidates = tests.loc[~tests.fixed & tests.joint.lt(.01) & tests.stable_folds.ge(4)]
    # Pre-diary blood values are retained in the full search denominator only as reverse-time controls.
    candidates = candidates.loc[candidates.source.ne("blood_prior")]
    return candidates.drop_duplicates("y").drop_duplicates("source").head(8)


def main():
    start = time.monotonic()
    root = WORK / "discovery"
    check(not (root / "selection.json").exists(), "selection already sealed")
    path = root / "traits.parquet"
    check(json.loads((root / "breadth.json").read_bytes())["sha256"] == sha(path), "phenotype matrix")
    y = pd.read_parquet(path).set_index(PID)
    d = panel("discovery")
    r = screen(d, y)
    fixed = json.loads((root / "fixed.json").read_bytes())
    x = r[r.fixed].set_index("y")
    check(len(x) == 8, "fixed coverage")
    for k in PANEL:
        for term in ["a", "b", "ab", "joint", "total"]:
            check(np.isclose(fixed["visit"][k][term], x.loc[k, term], atol=1.e-9), "fixed replay")
    dest = root / "screen.parquet"
    r.to_parquet(dest, index=False)
    chosen = select(r)
    out = dict(tests=len(r), endpoints=int(r.y.nunique()), bh=int((r.q < .05).sum()),
               bh_endpoints=int(r.loc[r.q < .05, "y"].nunique()),
               selected=chosen.to_dict("records"), sha256=sha(dest), seconds=time.monotonic()-start,
               code={key: sha(STUDY / key) for key in [
                   "screen.py", "breadth.py", "paths.py", "scores.py", "integrity.py",
                   "features.py", "phenotypes.py", "fixed.py", "inventory.py"]})
    write(root / "selection.json", out)
    print("SCREEN", out["endpoints"], len(r), out["bh"], out["bh_endpoints"])
    print(chosen[["x", "m", "y", "source", "families", "a", "b", "ab", "q", "stable_folds"]].to_string(index=False))
    print("LOCK", sha(root / "selection.json"))
    print("SCREEN COMPLETE", int(time.monotonic()-start))


if __name__ == "__main__":
    main()
