"""Separate body size, body composition and regional distribution on the same participants."""
import time

import numpy as np

from inventory import FAM, STUDY, check, sha, write
from layers import BEHAV, EXTRA, MED, joined, subset
from paths import adjusted, bootstrap, design, many

AXES = ["fiber", "upf"]
SHAPE = ["fatmass", "lean", "trunk", "vat", "waist", "weight", "height"]
ADDITIONAL = ["carb", "protein", "sodium", "events"]
CATEGORIES = {"size": (["fat", "leanMass", "ratio"], []), "weight": (["atWeight"], ["ln_weight"]),
              "distribution": (["central", "visceral", "girth"], ["ln_fatmass"])}
ROLES = ["reserved", "outside", "holdouts"]


def same_people(d):
    cols = [*SHAPE, "base_fatmass", "base_vat", "gut_fiber", "gut_upf", *AXES, *ADDITIONAL, *BEHAV, *MED]
    use = d[cols].notna().all(1) & d[SHAPE].gt(0).all(1) & d.trunk.lt(d.fatmass)
    use &= np.isclose(d.fatmass, d.base_fatmass, rtol=1.e-5) & np.isclose(d.vat, d.base_vat, rtol=1.e-5)
    t = d.loc[use].copy()
    for name in SHAPE:
        t["ln_"+name] = np.log(t[name])
    t["fat"] = t["atWeight"] = t.ln_fatmass
    t["leanMass"] = t.ln_lean
    t["ratio"] = t.fat - t.leanMass
    t["central"] = t.ln_trunk - np.log(t.fatmass-t.trunk)
    t["visceral"], t["girth"] = t.ln_vat, t.ln_waist
    return t


def compare(t, extra, x, tier, draws, seed):
    more = ["ln_height", *extra]
    raw = None
    if tier == "expanded":
        raw = t[BEHAV+MED].to_numpy(float)
        more.extend([*ADDITIONAL, next(k for k in AXES if k != x)])
    out = {}
    for category, (names, adjust) in CATEGORIES.items():
        rows, q, v, g, _ = design(t, x, "gut_"+x, names, extra=[*more, *adjust], c_more=raw)
        check(t.index.equals(rows.index), "complete-case alignment")
        r = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
        b = bootstrap(q, v, g, draws, seed)["ab"]
        for i, name in enumerate(names):
            out[name] = dict(n=len(t), families=int(g.max()+1), a=float(r["a"]), b=float(r["b"][i]),
                             ab=float(r["ab"][i]), joint=float(r["joint"][i]), total=float(r["total"][i]),
                             ci=np.quantile(b[:, i], [.025, .975]).tolist())
        if category == "size":
            diff = b[:, 0]-b[:, 1]
            gap = dict(point=float(r["ab"][0]-r["ab"][1]), ci=np.quantile(diff, [.025, .975]).tolist(),
                       simultaneous=np.quantile(diff, [.025/4, 1.-.025/4]).tolist())
    return out, gap


def correct(results):
    keys = list(results["reserved"])
    check(len(keys) == 28 and all(set(v) == set(keys) for v in results.values()), "test family")
    for row in results.values():
        for k, p in zip(keys, adjusted([row[k]["joint"] for k in keys]), strict=True):
            row[k]["holm"] = float(p)
    both = []
    for k in keys:
        a, b = [results[role][k] for role in ROLES[:2]]
        ok = all(a[n]*b[n] > 0 for n in ("a", "b"))
        both.append(max(a["joint"], b["joint"]) if ok else 1.)
    return dict(zip(keys, adjusted(both).tolist(), strict=True))


def main():
    start = time.monotonic()
    dest = EXTRA/"shape.json"
    check(not dest.exists(), "body analyses already present")
    data = same_people(joined())
    results, gaps = {}, {}
    draws = 4999
    for i, role in enumerate(ROLES):
        t, more = subset(data, role)
        check(t[FAM].nunique() >= 100, "body composition support")
        print(role, "n", len(t), "families", t[FAM].nunique(), flush=True)
        rows, paired = {}, {}
        for x in AXES:
            for tier in ["main", "expanded"]:
                z, difference = compare(t, more, x, tier, draws, 725605+i)
                key = x+"_"+tier
                paired[key] = difference
                rows.update({key+"_"+k: v for k, v in z.items()})
                print("%-9s %-16s fat vs lean %+.4f [%+.4f,%+.4f]" % (
                    role, key, difference["point"], *difference["simultaneous"]), flush=True)
        results[role], gaps[role] = rows, paired
    common = correct(results)
    for key, p in common.items():
        r, o, h = [results[role][key] for role in ROLES]
        print("%-26s R %+.5f H%.3g O %+.5f H%.3g common %.3g pooled %+.5f [%+.5f,%+.5f] H%.3g" % (
            key, r["ab"], r["holm"], o["ab"], o["holm"], p, h["ab"], *h["ci"], h["holm"]))
    write(dest, dict(results=results, gaps=gaps, common=common, draws=draws, code=sha(STUDY/"shape.py"),
                     seconds=time.monotonic()-start))
    print("SHAPE COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
