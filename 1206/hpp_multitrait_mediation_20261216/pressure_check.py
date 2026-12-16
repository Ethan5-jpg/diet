"""Do lying and seated diastolic measurements share the same signal?"""
import time

import numpy as np

from inventory import FAM, STUDY, check, sha, write
from layers import BEHAV, EXTRA, MED, joined, subset
from paths import adjusted, bootstrap, design, many, path

NAMES = ["lying", "seated", "average", "difference"]
DIET = ["upf", "carb", "protein", "sodium", "events"]
BODY = ["bmi", "waist", "height"]
FULL = [*DIET, *BODY, *BEHAV, *MED]


def observations(d, visit):
    h = d.copy()
    key = visit+"_"
    a, b = h[key+"lyingDBP"], h[key+"dbp"]
    day = h[key+"dbp_date"]
    ok = a.gt(0) & b.gt(0) & day.eq(h[key+"lyingDBP_date"]) & day.eq(h[key+"lyingDBP_end"])
    h[key+"day"] = day.where(ok)
    for name, values in zip(NAMES, (a, b, (a+b)/2., a-b), strict=True):
        h[key+name] = values.where(ok)
    return h


def correction(rows, size):
    q = adjusted([v["joint"] for v in rows.values()], size=size)
    for v, p in zip(rows.values(), q, strict=True):
        v["holm"] = float(p)


def check_identity(t, m, more):
    # Raw-unit additivity requires untruncated outcomes.
    ys = ["base_"+n for n in NAMES]
    u, q, v, g, s = design(t, "fiber", m, ys, extra=more, winsor=False)
    z = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
    b = z["ab"]*s[2:]
    check(np.allclose([b[0]-b[1], (b[0]+b[1])/2], [b[3], b[2]], atol=1.e-8), "raw-unit identities")
    return b.tolist()


def visit(d, role, seed, draws=2499):
    t, more = subset(d, role)
    scores = ["gut_fiber"] + ([] if role == "outside" else ["oral_fiber"])
    t = t.dropna(subset=["base_day", "fiber", *scores])
    u = t.dropna(subset=FULL)
    by = {}
    raw = {}
    for m in scores:
        for mode, h, extra, matrix in [
                ("main", t, more, None), ("same", u, more, None),
                ("plus", u, [*more, *DIET], u[BEHAV+MED].to_numpy(float)),
                ("size", u, [*more, *DIET, *BODY], u[BEHAV+MED].to_numpy(float))]:
            if h[FAM].nunique() < 100:
                continue
            if mode == "main":
                raw[m] = check_identity(h, m, more)
            o, q, v, g, _ = design(h, "fiber", m, ["base_"+n for n in NAMES], extra=extra, c_more=matrix)
            check(h.index.equals(o.index), "same matched DBP rows")
            r = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
            b = bootstrap(q, v, g, draws, seed)["ab"]
            for i, name in enumerate(NAMES):
                by[m+"_"+mode+"_"+name] = dict(n=len(o), families=int(g.max()+1), a=float(r["a"]),
                                              b=float(r["b"][i]), ab=float(r["ab"][i]), joint=float(r["joint"][i]),
                                              ci=np.quantile(b[:, i], [.025, .975]).tolist())
    correction(by, 32)
    return dict(estimates=by, raw=raw, seed=seed, draws=draws)


def future(d, role, seed, draws=4999):
    t, more = subset(d, role)
    lag = (t.wave2_day-t.gut_date).dt.days
    t = t.loc[t["last"].lt(t.gut_date) & t.base_day.lt(t.gut_date) & lag.between(90, 1095)
              & (t["first"]-t.base_day).dt.days.le(730)].dropna(subset=["fiber", "gut_fiber"]).copy()
    if t[FAM].nunique() < 100:
        return {"status": "low support"}
    rows = {}
    for name in NAMES:
        x, y = "base_"+name, "wave2_"+name
        t["change"] = t[y]-t[x]
        for k, v, cov in [("level", y, more), ("adjusted", y, [*more, x]), ("change", "change", more)]:
            r = path(t, "fiber", "gut_fiber", v, extra=cov, draws=draws, seed=seed)
            check(r["n"] == len(t), "repeat DBP people")
            rows[name+"_"+k] = r
    correction(rows, 12)
    return dict(n=len(t), families=int(t[FAM].nunique()), estimates=rows, seed=seed, draws=draws)


def main():
    dest = EXTRA/"pressure_check.json"
    check(not dest.exists(), "DBP check already present")
    start = time.monotonic()
    d = observations(observations(joined(), "base"), "wave2")
    vis = {k: visit(d, k, 845681+j) for j, k in enumerate(["reserved", "outside", "discovery"])}
    common = {}
    for k, r in vis["reserved"]["estimates"].items():
        s = vis["outside"]["estimates"].get(k)
        valid = s and all(s[z]*r[z] > 0 for z in ("a", "b"))
        common[k] = dict(joint=max(r["joint"], s["joint"]) if valid else 1.)
    correction(common, 32)
    print(NAMES, "joint Holm", [k for k, r in common.items() if r["holm"] < .05])
    for role, out in vis.items():
        for key in out["estimates"]:
            if key.endswith("_lying"):
                stem = key.removesuffix("lying")
                z = [out["estimates"][stem+n] for n in NAMES]
                print(role, stem, z[0]["n"], np.round([r["ab"] for r in z], 5), flush=True)
    fut = {}
    for j, role in enumerate(["holdouts", "all"]):
        r = fut[role] = future(d, role, 845811+j)
        if "estimates" in r:
            print(role, r["n"], "level adjusted change")
            for name in NAMES:
                z = [r["estimates"][name+"_"+x] for x in ["level", "adjusted", "change"]]
                print(name, np.round([v["ab"] for v in z], 5), np.round([v["holm"] for v in z], 4))
    write(dest, dict(visit=vis, future=fut, common=common, code=sha(STUDY/"pressure_check.py"),
                     elapsed=time.monotonic()-start))
    print("PRESSURE COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
