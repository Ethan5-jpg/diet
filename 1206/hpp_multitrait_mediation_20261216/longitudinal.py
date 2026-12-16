"""Post-screen time checks. Separate subsequent levels from changes on the same rows."""
import time

import numpy as np
import pandas as pd

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, SUBSET, joined, subset
from paths import adjusted, bootstrap, design, family_test, path

AXES = {
    "fatmass": ("fiber", "gut_fiber"), "vat": ("fiber", "gut_fiber"),
    "bmi": ("fiber", "gut_fiber"), "waist": ("fiber", "gut_fiber"),
    "sos": ("fiber", "gut_fiber"), "weight": ("fiber", "gut_fiber"),
    "sbp": ("fiber", "gut_fiber"), "sleepHR": ("upf", "gut_upf"),
    "lyingDBP": ("fiber", "oral_fiber"), "pulse": ("upf", "gut_upf"),
}
XMAP = {"fiber": "gut_fiber", "upf": "gut_upf"}
SHIFT = ["dkcal", "ddays", "r_gap", "season1", "season2"]
DRAWS = {"all": 2499, "holdouts": 2499, "reserved": 1999, "outside": 999, "discovery": 999}


def support(d):
    return dict(n=len(d), families=int(d[FAM].nunique()))


def term(d, x, y, more, draws, seed):
    """Single conditional coefficient with CR1 cluster test."""
    d = d.dropna(subset=[x, y, *more])
    z = support(d)
    if z["families"] < 100:
        return z
    _, q, v, g, _ = design(d, x, y, [], extra=more)
    u, r = (v - q @ (q.T @ v)).T
    check(u@u > 1.e-8 and r@r > 1.e-8, "single-parameter variation")
    b = (u@r)/(u@u)
    e = r - b*u
    p, se, _ = family_test(b, (e*u/(u@u))[:, None], g, z["families"], q.shape[1]+1)
    z.update(beta=float(b), p=float(p[0]), se=float(se[0]), partial=float((u@r)/np.sqrt((u@u)*(r@r))))
    if draws:
        samples = bootstrap(q, v, g, draws, seed)["a"][:, 0]
        z["ci"] = np.quantile(samples, [.025, .975]).tolist()
    return z


def estimate(d, x, m, y, more, draws, seed):
    s = d.dropna(subset=[x, m, y, *more])
    if s[FAM].nunique() < 100:
        return support(s)
    return path(s, x, m, y, extra=more, draws=draws, seed=seed)


def ordered_frame(d, y, site="gut"):
    """Align each outcome's visit index, with intervals for multi-night data."""
    t = d.copy()
    a, b = "base_"+y, "wave2_"+y
    t["y0"], t["y2"] = t[a], t[b]
    t["y0_end"] = t.get(a+"_end", t[a+"_date"])
    t["y2_end"] = t.get(b+"_end", t[b+"_date"])
    m = t[site+"_date"]
    t["lag"] = (t[b+"_date"]-m).dt.days
    t["level"] = (t["last"].lt(m) & t.lag.between(90, 1095)
                  & (t.y2_end-m).dt.days.le(1095) & t.y2.notna())
    t["start"] = t.y0.notna() & t.y0_end.lt(m) & (t["first"] - t[a+"_date"]).dt.days.le(730)
    t["early"] = t["start"] & t.y0_end.lt(t["first"])
    t["dy"] = t.y2 - t.y0
    return t


def prospects(d, role, more, y, draws, seed):
    x, m = AXES[y]
    t = ordered_frame(d, y, site=m.split("_")[0])
    t = t.loc[t.level & t[m].notna()]
    paired = t.loc[t.start]
    strict = paired.loc[paired.early]
    r = {}
    for label, frame, target, adj in [
        ("level", t, "y2", []), ("complete", paired, "y2", []),
        ("baseline", paired, "y0", []), ("adjusted", paired, "y2", ["y0"]),
        ("change", paired, "dy", []),
        ("early", strict, "y2", []), ("early_adjusted", strict, "y2", ["y0"]),
    ]:
        r[label] = estimate(frame, x, m, target, [*more, *adj], draws if label not in ["early", "baseline"] else 0, seed)
    check(len({r[k]["n"] for k in ("complete", "baseline", "adjusted", "change")}) == 1, "unpaired")
    if r["complete"]["families"] >= 100:
        r["timing"] = dict(pre=int(len(strict)), median_lag=float(paired.lag.median()),
                           y0_y2=float(paired.y0.corr(paired.y2, method="spearman")))
    if y in ["fatmass", "vat", "sos", "sleepHR"]:
        body = t.loc[t.base_bmi_date.le(t["first"]) & t.base_waist_date.le(t["first"])].dropna(
            subset=["base_bmi", "base_waist"])
        r["sameBody"] = estimate(body, x, m, "y2", more, draws, seed)
        r["body"] = estimate(body, x, m, "y2", [*more, "base_bmi", "base_waist"], draws, seed)
    print(role, y, "level", r["level"]["n"], "complete", r["complete"]["n"],
          *[k+" %.4f" % r[k]["ab"] for k in ["complete", "adjusted", "change", "sameBody", "body"]
            if "ab" in r.get(k, {})], flush=True)
    return r


def differences(t):
    r = t.loc[t.r_ordered].copy()
    r["dkcal"] = np.log(r.r_kcal / r.kcal)
    r["ddays"] = np.log(r.r_days / r.days)
    angle = 2*np.pi * (r.r_first - pd.Timestamp("2019-01-01")).dt.days/365.25
    r["season1"], r["season2"] = np.sin(angle), np.cos(angle)
    for k in [*XMAP, *XMAP.values()]:
        r["d_"+k] = r["r_"+k] - r[k]
    return r


def exposure_tracking(d, more, draws, seed):
    r = differences(d)
    z = {}
    for x, m in XMAP.items():
        terms = {"link0": (x, m, []), "link2": ("r_"+x, "r_"+m, SHIFT),
                 "trackX": (x, "r_"+x, SHIFT), "trackM": (m, "r_"+m, SHIFT),
                 "x_to_m2": (x, "r_"+m, [m, *SHIFT]), "m_to_x2": (m, "r_"+x, [x, *SHIFT]),
                 "delta": ("d_"+x, "d_"+m, SHIFT),
                 "delta_adj": ("d_"+x, "d_"+m, [x, m, *SHIFT])}
        z[x] = {key: term(r, a, b, [*more, *extras], draws if key in ["delta", "delta_adj"] else 0, seed)
                for key, (a, b, extras) in terms.items()}
    return z


def repeat_models(d, more, y, draws, seed):
    x, m = AXES[y]
    if not m.startswith("gut_"):
        return {}
    t = ordered_frame(d, y)
    # Fully dated measurements at visit 2 precede the second stool here.
    z = t.loc[t.level & t.start & t.r_gap.ge(365) & t.y2_end.lt(t.r_gut_date)]
    z = z.dropna(subset=[x, m, "r_"+m])
    r = differences(z)
    clock = [*more, "r_gap"]
    dx, dm = "d_"+x, "d_"+m
    return {
        "forward": term(z, m, "y2", [*clock, x, "y0"], draws, seed),
        "backward": term(z, "y0", "r_"+m, [*clock, x, m], draws, seed),
        "delta": estimate(r, dx, dm, "dy", [*more, *SHIFT], draws, seed),
        "delta_adj": estimate(r, dx, dm, "dy", [*more, *SHIFT, x, m, "y0"], draws, seed),
        "pooled_level": estimate(r, x, m, "y0", [*more, *SHIFT], draws, seed),
    }


def correct(rows):
    for k in {label for r in rows.values() for label in r if label != "timing"}:
        tests = [r[k] for r in rows.values() if k in r]
        p = adjusted([v.get("joint", v.get("p", 1.)) for v in tests])
        for r, v in zip(tests, p, strict=True):
            r["holm"] = float(v)


def main():
    start = time.monotonic()
    dest = EXTRA/"longitudinal.json"
    check(not dest.exists(), "existing time checks")
    data = joined()
    results = {}
    for j, role in enumerate(SUBSET):
        t, more = subset(data, role)
        seed, draws = 20262511 + 1000*j, DRAWS[role]
        future, repeat = {}, {}
        links = exposure_tracking(t, more, draws, seed)
        print(role, "ordered diet changes",
              [(x, v["delta"]["n"], round(v["delta"].get("beta", 0), 4), v["delta"].get("ci")) for x, v in links.items()])
        for i, y in enumerate(AXES):
            future[y] = prospects(t, role, more, y, draws, seed+10+i)
            repeat[y] = repeat_models(t, more, y, draws, seed+50+i)
        for rows in (future, repeat, links):
            correct(rows)
        results[role] = dict(future=future, repeat=repeat, links=links, seed=seed, draws=draws)
    write(dest, dict(results=results, elapsed=time.monotonic()-start, code=sha(STUDY/"longitudinal.py")))
    print("LONGITUDINAL COMPLETE", round(time.monotonic()-start, 2), sha(dest))


if __name__ == "__main__":
    main()
