"""Stress-test adiposity vs glucose in a common population and on common covariates."""
import time

import numpy as np

from inventory import FAM, STUDY, check, sha, write
from layers import BEHAV, EXTRA, MED, joined, subset
from paths import adjusted, bootstrap, design, many

BODY = ("fatmass", "ratio")
CGM = ("meanCGM", "daySD", "dayCV", "mag")
Y = [*BODY, *CGM]
ENRICH = ["ln_height", "upf", "carb", "protein", "sodium", "events"]
SIZE = ["bmi", "waist"]
TIERS = {"main": [], "expanded": ENRICH, "size": ENRICH+SIZE}
ROLES = ["reserved", "outside", "holdouts"]


def common(t):
    ok = (t[["height", "weight", "lean", "fatmass"]].gt(0).all(1)
          & t.base_fatmass_date.eq(t.base_lean_date)
          & np.isclose(t.fatmass, t.base_fatmass, rtol=1.e-5))
    d = t.loc[ok].copy()
    d["ratio"] = np.log(d.fatmass/d.lean)
    d["ln_height"] = np.log(d.height)
    return d.dropna(subset=["fiber", "gut_fiber", *Y, "device", *ENRICH, *SIZE, *BEHAV, *MED])


def simulate(d, more, draws, seed):
    cube = []
    estimates = {}
    for k, cols in TIERS.items():
        raw = None if k == "main" else d[BEHAV+MED].to_numpy(float)
        u, q, v, g, _ = design(d, "fiber", "gut_fiber", Y, device=True, extra=more+cols, c_more=raw)
        check(d.index.equals(u.index), "sample changed")
        result = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
        b = bootstrap(q, v, g, draws, seed)["ab"]
        cube.append(np.vstack([result["ab"], b]))
        for j, name in enumerate(Y):
            estimates[k+"_"+name] = dict(a=float(result["a"]), b=float(result["b"][j]),
                                          ab=float(result["ab"][j]), joint=float(result["joint"][j]),
                                          ci=np.quantile(b[:, j], [.025, .975]).tolist())
    q = adjusted([x["joint"] for x in estimates.values()])
    for row, h in zip(estimates.values(), q, strict=True):
        row["holm"] = float(h)
    return np.stack(cube, 1), estimates


def contrast(cube):
    check(cube.shape[1:] == (len(TIERS), len(Y)) and np.isfinite(cube).all(), "endpoint cube")
    first, second = cube[:, :, :2, None], cube[:, :, None, 2:]
    gap = np.abs(first)-np.abs(second)
    signed = np.stack([first-second, first+second], axis=-1)
    b, t = signed[1:], signed[0]
    se = b.std(0, ddof=1)
    crit = np.quantile(np.max(np.abs(b-t)/np.maximum(se, 1.e-9), axis=(1, 2, 3, 4)), .95)
    lower, upper = t-crit*se, t+crit*se
    out = {}
    for i, key in enumerate(TIERS):
        for j, target in enumerate(BODY):
            for k, ref in enumerate(CGM):
                a, z = lower[i, j, k], upper[i, j, k]
                v = gap[:, i, j, k]
                out[key+"_"+target+"_"+ref] = dict(
                    gap=float(v[0]), ci=np.quantile(v[1:], [.025, .975]).tolist(),
                    minus=[float(a[0]), float(z[0])], plus=[float(a[1]), float(z[1])],
                    larger=bool(v[0] > 0 and (a.min() > 0 or z.max() < 0)))
    return out, float(crit)


def run(d, role, draws, seed):
    u, more = subset(d, role)
    g = int(u[FAM].nunique())
    check(g >= 100, "paired support")
    cube, estimates = simulate(u, more, draws, seed)
    pairs, crit = contrast(cube)
    print(role, "n", len(u), "families", g, "critical", round(crit, 4), flush=True)
    for key in TIERS:
        pts = [round(estimates[key+"_"+name]["ab"], 5) for name in Y]
        print(key, Y, pts)
        for name in BODY:
            prefix = key+"_"+name+"_"
            r = pairs[prefix+"meanCGM"]
            win = [k for k in CGM if pairs[prefix+k]["larger"]]
            print("  %-8s gap%+.5f [%+.5f,%+.5f] minus[%+.5f,%+.5f] plus[%+.5f,%+.5f]" % (
                name, r["gap"], *r["ci"], *r["minus"], *r["plus"]), "supported", win, flush=True)
    return dict(n=len(u), families=g, estimates=estimates, contrasts=pairs, critical=crit,
                tests=2*len(pairs), seed=seed, draws=draws)


def main():
    start = time.monotonic()
    dest = EXTRA/"paired_adjustment.json"
    check(not dest.exists(), "paired comparison already present")
    d = common(joined())
    results = {role: run(d, role, 9999, 871202+i) for i, role in enumerate(ROLES)}
    across = [k for k, row in results["reserved"]["contrasts"].items()
              if row["larger"] and results["outside"]["contrasts"][k]["larger"]]
    print("SUPPORTED IN BOTH", across)
    write(dest, dict(results=results, supported=across, code=sha(STUDY/"paired_adjustment.py"),
                     elapsed=time.monotonic()-start))
    print("PAIRED ADJUSTMENT COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
