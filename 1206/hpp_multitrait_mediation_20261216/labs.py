"""Use repeated routine blood tests as temporal comparators to visit lipidomics."""
import time

import numpy as np
import pandas as pd

from inventory import FAM, PID, STUDY, check, sha, write
from layers import EXTRA, MED, joined, subset
from paths import adjusted, path
from phenotypes import distinct, read_clinical

LABS = ("tg", "hdl", "ldl", "tc", "glu", "hba1c")
DIETS = ("upf", "fiber")
ROLES = ["reserved", "outside", "holdouts", "all"]
STAGES = ["prior", "later", "conditional", "change", "nearest", "clinical"]


def aggregate(d, daily, name):
    """Only uniquely resolved dates. One equal-weight summary per person and window."""
    t = daily.loc[daily[name].gt(0), [PID, "date", name]].copy()
    t["value"] = np.log(t[name])
    pre = (t[PID].map(d["first"])-t.date).dt.days.between(1, 730)
    post = (t.date-t[PID].map(d.gut_date)).dt.days.between(90, 1095)
    rows = pd.DataFrame(index=d.index)
    for heading, use in [("pre", pre), ("post", post)]:
        a = t.loc[use].sort_values("date", ascending=heading == "post")
        check(not a.duplicated([PID, "date"]).any(), "duplicate daily record")
        by = a.groupby(PID).value
        rows[heading] = by.mean()
        rows[heading+"_nearest"] = by.first()
        rows[heading+"_count"] = by.count()
        rows[heading+"_day"] = a.groupby(PID).date.first()
    rows["diff"] = rows.post-rows.pre
    return rows


def cases(data, t, name):
    v = aggregate(data, t, name)
    s = data.join(v)
    use = (s["last"].lt(s.gut_date) & s.pre_day.lt(s["first"]) &
           (s.post_day-s.gut_date).dt.days.between(90, 1095))
    s = s.loc[use].dropna(subset=[*DIETS, "gut_upf", "gut_fiber", "pre", "post"])
    for prefix, stage in [("prior_", "pre"), ("late_", "post")]:
        target = s[prefix+name]
        comparable = target > 0
        check(np.allclose(np.log(target[comparable]), s.loc[comparable, stage+"_nearest"]),
              "nearest replay "+prefix+name)
    return s


def analyse(d, x, more, seed, draws):
    m = "gut_"+x
    out = {"n": len(d), "families": int(d[FAM].nunique())}
    if out["families"] < 100:
        return out
    info = {"pre_count": d.pre_count, "post_count": d.post_count, "before": (d["first"]-d.pre_day).dt.days,
            "after": (d.post_day-d.gut_date).dt.days}
    out["timing"] = {k: v.quantile([.1, .5, .9]).tolist() for k, v in info.items()}
    out["timing"]["rank_corr"] = float(d.pre.corr(d.post, method="spearman"))
    settings = {"prior": ("pre", []), "later": ("post", []), "conditional": ("post", ["pre"]),
                "change": ("diff", []), "nearest": ("post_nearest", ["pre_nearest"]),
                "clinical": ("post", ["pre", "bmi"])}
    for k, (y, adjust) in settings.items():
        sub = d.dropna(subset=adjust)
        if sub[FAM].nunique() < 100 or sub[y].nunique() < 10:
            continue
        drugs = sub[MED].to_numpy(float) if k == "clinical" else None
        out[k] = path(sub, x, m, y, extra=[*more, *adjust], c_more=drugs, seed=seed,
                      draws=draws if k in ["prior", "later", "conditional", "change"] else 0)
        check(k == "clinical" or out[k]["n"] == len(d), "different lab subsets")
    return out


def family(rows):
    targets = [(z, k) for z in rows.values() for k in STAGES]
    check(len(targets) == 72, "lab multiplicity")
    p = [z.get(k, {}).get("joint", 1.) for z, k in targets]
    for (z, k), q in zip(targets, adjusted(p), strict=True):
        if k in z:
            z[k]["holm"] = float(q)
    for k in STAGES:
        each = [z for z in rows.values()]
        for z, q in zip(each, adjusted([z.get(k, {}).get("joint", 1.) for z in each]), strict=True):
            if k in z:
                z[k]["stage_holm"] = float(q)


def main():
    start = time.monotonic()
    dest = EXTRA/"labs.json"
    check(not dest.exists(), "laboratory results present")
    d = joined()
    t, fields = read_clinical(d, "blood")
    check(set(LABS) <= set(fields), "missing clinical test")
    daily = distinct(t.dropna(subset=["date"]), [PID, "date"], list(LABS)).reset_index()
    data = {name: cases(d, daily, name) for name in LABS}
    results = {}
    for j, role in enumerate(ROLES):
        r = results[role] = {}
        for i, name in enumerate(LABS):
            caseset, more = subset(data[name], role)
            for x in DIETS:
                r[x+"_"+name] = analyse(caseset, x, more, 411900+j*100+i, 1999 if j >= 2 else 999)
        family(r)
        for key, row in r.items():
            if "conditional" in row:
                print("%-9s %-13s n%4d" % (role, key, row["n"]), *[
                    "%s%+.4f H%.3g" % (k, row[k]["ab"], row[k]["holm"]) for k in STAGES if k in row], flush=True)
            else:
                print(role, key, "low support", flush=True)
    write(dest, dict(results=results, seconds=time.monotonic()-start, code=sha(STUDY/"labs.py")))
    print("LABS COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
