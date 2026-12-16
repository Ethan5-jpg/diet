"""Participant flow and untransformed descriptive statistics on the exact analysis frames."""
import json
import time

import numpy as np
import pandas as pd

from features import load
from inventory import FAM, PID, ROLE, STUDY, WORK, check, sha, write
from layers import EXTRA, joined
from longitudinal import ordered_frame
from phenotypes import ROLE_NAME

# W11/W12 07_build_covariates.py maps sex_code 0 to female and 1 to male.
COLUMNS = ["age_calendar_years", "days", "kcal", "fiber", "upf", "bmi", "fat_kg", "meanCGM",
           "gut_lag", "gut_shannon", "height", "waist", "vat", "sos"]


def describe(t):
    if t[FAM].nunique() < 100:
        return {"status": "insufficient families"}
    check(t[PID].is_unique and t.sex_code.isin([0, 1]).all(), "participants or sex coding")
    cols = {}
    s = t.assign(fat_kg=t.fatmass/1000.)
    for k in COLUMNS:
        x = pd.to_numeric(s[k], errors="raise").dropna().astype(float)
        check(np.isfinite(x).all(), "finite "+k)
        if s.loc[x.index, FAM].nunique() >= 100:
            cols[k] = dict(n=len(x), mean=float(x.mean()), sd=float(x.std()),
                           quartiles=x.quantile([.25, .5, .75]).tolist())
    return dict(n=len(t), families=int(t[FAM].nunique()), female=int(t.sex_code.eq(0).sum()), columns=cols)


def frames(d):
    available = d.dropna(subset=["fiber", "gut_fiber"])
    fat = available.dropna(subset=["fatmass"])
    glucose = available.dropna(subset=["meanCGM", "device"])
    both = fat.dropna(subset=["meanCGM", "device"])
    ordered = ordered_frame(available, "fatmass")
    paired = ordered.loc[ordered.level & ordered.start]
    return dict(eligible=d, available=available, fat=fat, glucose=glucose, paired=both,
                unpaired=d.loc[~d.index.isin(both.index)], longitudinal=paired)


def table(d, roster, role):
    r = roster.loc[roster[ROLE].eq(ROLE_NAME[role])]
    use = d.loc[d.role.eq(role)]
    check(set(use[PID]) == set(r.loc[r.eligible, PID]), "eligibility differs")
    q = r.loc[r.days.ge(3) & r.span.le(90) & r.kcal.gt(0)]
    check(set(use[PID]) <= set(q[PID]), "diary flow")
    stages = frames(use)
    n = {k: len(v) for k, v in stages.items()}
    n.update(roster=len(r), diary=len(q), oral=int(use.oral_fiber.notna().sum()),
             repeats=int(use.r_ordered.sum()))
    results = {k: describe(t) for k, t in stages.items()}
    effect = {}
    if all("status" not in results[k] for k in ("paired", "unpaired")):
        a, b = results["paired"], results["unpaired"]
        for k in sorted(a["columns"].keys() & b["columns"].keys()):
            x, y = a["columns"][k], b["columns"][k]
            scale = np.sqrt((x["sd"]**2 + y["sd"]**2)/2)
            if scale > 0:
                effect[k] = float((x["mean"]-y["mean"])/scale)
        x, y = a["female"]/a["n"], b["female"]/b["n"]
        sd = np.sqrt((x*(1-x)+y*(1-y))/2.)
        if sd > 0:
            effect["female"] = float((x-y)/sd)
    return dict(flow=n, summaries=results, balance=effect)


def main():
    start = time.monotonic()
    dest = EXTRA/"characteristics.json"
    check(not dest.exists(), "characteristics already present")
    d, roster = joined(), load()
    check(roster[PID].is_unique and d[PID].is_unique, "one record per participant")
    out = {role: table(d, roster, role) for role in ROLE_NAME}
    print("flow", list(out["discovery"]["flow"]))
    for role, result in out.items():
        print(role, list(result["flow"].values()))
        fixed = json.loads((WORK/role/"fixed.json").read_bytes())
        for key, frame in [("fatmass", "fat"), ("meanCGM", "glucose")]:
            check(result["flow"][frame] == fixed["visit"][key]["n"], "visit mismatch")
        check(result["flow"]["paired"] == fixed["pairs"]["fatmass"]["n"], "pairing mismatch")
        print("SMD", role, sorted(((k, round(v, 3)) for k, v in result["balance"].items()),
                                  key=lambda x: -abs(x[1]))[:5])
    for stage in ("eligible", "paired"):
        print(stage, "n, female, median [Q1,Q3] by role", list(ROLE_NAME))
        rows = [r["summaries"][stage] for r in out.values()]
        print("sizes", [(r["n"], r["female"]) for r in rows])
        for k in COLUMNS[:10]:
            print(k, " ".join("%d %.2f [%.2f,%.2f]" % (x["n"], x["quartiles"][1],
                     x["quartiles"][0], x["quartiles"][2]) for x in (r["columns"][k] for r in rows)))
    write(dest, dict(results=out, code=sha(STUDY/"characteristics.py"), elapsed=time.monotonic()-start))
    print("DESCRIPTIONS COMPLETE", sha(dest))


if __name__ == "__main__":
    main()
