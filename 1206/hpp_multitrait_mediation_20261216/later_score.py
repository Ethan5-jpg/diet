"""Temporal diagnostic using the same score measured before and after the outcome."""
import time

import numpy as np

from attrition import composition
from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined, subset
from longitudinal import AXES, ordered_frame
from paths import adjusted, bootstrap, design, many

TARGETS = ["fatmass", "ratio", "vat", "bmi", "waist", "sos", "sleepHR"]
ROLES = ["all", "holdouts"]


def paired_data(d, name):
    x, m = AXES.get(name, ("fiber", "gut_fiber"))
    t = ordered_frame(d, name)
    keep = (t.level & t.start & t.r_gap.ge(365) & t.y2_end.lt(t.r_gut_date))
    t = t.loc[keep].dropna(subset=[x, m, "r_"+m])
    check(t["last"].lt(t.gut_date).all() and t.y0_end.lt(t.gut_date).all() and t.lag.ge(90).all() and
          t.y2_end.lt(t.r_gut_date).all() and t.r_gap.ge(365).all(), "timing")
    return t, x, m


def compare(t, x, m, extra, draws, seed):
    n = int(t[FAM].nunique())
    if n < 100:
        return dict(status="low support")
    stages = {}
    summary = dict(n=len(t), families=n, corr=float(t[m].corr(t["r_"+m])),
                   lag1=float(t.lag.median()), lag2=float((t.r_gut_date-t.y2_end).dt.days.median()),
                   draws=draws, seed=seed)
    dist = {}
    for label, score in [("before", m), ("after", "r_"+m)]:
        z = stages[label] = {}
        bt = dist[label] = {}
        for names, targets, additional in [
                (["baseline", "level", "change"], ["y0", "y2", "dy"], []),
                (["adjusted"], ["y2"], ["y0"])]:
            u, q, v, g, _ = design(t, x, score, targets, extra=[*extra, "r_gap", *additional])
            check(u.index.equals(t.index), "same people")
            r = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
            b = bootstrap(q, v, g, draws, seed)["ab"]
            for j, k in enumerate(names):
                z[k] = dict(a=float(r["a"]), b=float(r["b"][j]), ab=float(r["ab"][j]),
                            joint=float(r["joint"][j]), ci=np.quantile(b[:, j], [.025, .975]).tolist())
                bt[k] = b[:, j]
    differences = {}
    tail = .025/(len(TARGETS)*4)
    for key in stages["before"]:
        b = dist["before"][key]-dist["after"][key]
        differences[key] = dict(value=stages["before"][key]["ab"]-stages["after"][key]["ab"],
                                ci=np.quantile(b, [.025, .975]).tolist(),
                                simultaneous=np.quantile(b, [tail, 1-tail]).tolist())
    return dict(**summary, stages=stages, differences=differences)


def process(d, extra, role, seed):
    out = {}
    for j, name in enumerate(TARGETS):
        t, x, m = paired_data(d, name)
        out[name] = compare(t, x, m, extra, 4999, seed+j)
    entries = [s for t in out.values() for a in t.get("stages", {}).values() for s in a.values()]
    q = adjusted([x["joint"] for x in entries], size=56)
    for entry, p in zip(entries, q, strict=True):
        entry["holm"] = float(p)
    for name, z in out.items():
        if "status" in z:
            print(role, name, z["status"])
            continue
        print("%s %s n%d lag%.0f/%.0f r%.2f" % (role, name, z["n"], z["lag1"], z["lag2"], z["corr"]), end=" ")
        for key in ("level", "adjusted", "change"):
            a, b = [z["stages"][k][key] for k in ["before", "after"]]
            print("%s %+.4f/%+.4f" % (key[:3], a["ab"], b["ab"]), end=" ")
        shift = z["differences"]["adjusted"]
        print("adjDiff%+.4f [%+.4f,%+.4f]" % (shift["value"], *shift["simultaneous"]), flush=True)
    return out


def main():
    dest = EXTRA/"later_score.json"
    check(not dest.exists(), "time check already present")
    start = time.monotonic()
    d = composition(joined())
    results = {k: process(*subset(d, k), k, 640304+j*100) for j, k in enumerate(ROLES)}
    write(dest, dict(results=results, code=sha(STUDY/"later_score.py"), elapsed=time.monotonic()-start))
    print("LATER SCORE COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
