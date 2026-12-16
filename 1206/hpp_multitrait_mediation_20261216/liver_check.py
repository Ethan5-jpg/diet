"""Exploratory quality and timing checks for the longitudinal ultrasound signal."""
import time

import numpy as np
import pandas as pd

from inventory import FAM, KEY, PID, STUDY, check, date, read, sha, write
from layers import BEHAV, EXTRA, MED, joined, subset
from longitudinal import ordered_frame
from paths import adjusted, path
from phenotypes import AWAY, clinical_source

SOURCE = {
    "speed_of_sound_qbox": "s", "attenuation_coefficient_qbox": "att",
    "liver_ultrasound_qbox_depth": "depth", "liver_ultrasound_qbox_diameter": "diam",
    "liver_ultrasound_stability_index": "quality",
}
BODY = ["base_bmi", "base_waist"]
TECH = ["depth0", "depth2", "diam0", "diam2", "quality0", "quality2"]
DATES = ["t0", "t2", "t0_sq", "t2_sq"]
NUT = ["events", "protein", "carb", "upf"]


def add_qboxes(d):
    a = read(clinical_source("liver"), KEY + ["collection_date", "array_index", *SOURCE], d)
    a = a.loc[a.cohort.eq("10k")].rename(columns=SOURCE)
    a["day"] = date(a.collection_date)
    a = a.loc[a.s.gt(0)].copy()
    check(not a.duplicated(KEY + ["day", "array_index"]).any(), "duplicate acquisition")
    for k, stage, label in [("0", "00_00_visit", "base"), ("2", AWAY, "wave2")]:
        key = label + "_sos"
        t = a.loc[a.research_stage.eq(stage) & a.day.eq(a[PID].map(d[key+"_date"]))]
        z = t.groupby(PID).agg(sos=("s", "mean"), med=("s", "median"), sd=("s", "std"), nread=("s", "size"),
                    depth=("depth", "mean"), diam=("diam", "mean"), quality=("quality", "mean"),
                    tech_n=("quality", "count"), att=("att", "mean")).reindex(d.index)
        ok = d[key].notna() & d[key+"_date"].notna()
        check(np.allclose(z.loc[ok, "sos"], d.loc[ok, key]), "ultrasound replay")
        d = d.join(z.add_suffix(k))
        d["t"+k] = (d[key+"_date"]-pd.Timestamp("2021-01-01")).dt.days/365.25
        d["t"+k+"_sq"] = d["t"+k]**2
    return d


def quality(d):
    # Operational restrictions only, these are not clinical cut-offs.
    full = d.nread0.eq(3) & d.nread2.eq(3)
    stable = (full & d.tech_n0.eq(3) & d.tech_n2.eq(3) & d.quality0.ge(90) & d.quality2.ge(90)
              & d.sd0.le(20) & d.sd2.le(20))
    return full, stable


def metrics(d):
    return dict(n=len(d), families=int(d[FAM].nunique()), medlag=float(d.lag.median()),
                first_last_rho=float(d.y0.corr(d.y2, method="spearman")),
                first_last_pearson=float(d.y0.corr(d.y2)),
                sd=[float(d[k].std()) for k in ["y0", "y2", "dy"]],
                within_visit_sd=[float(d[k].median()) for k in ["sd0", "sd2"]])


def run(d, more, role, seed):
    z = ordered_frame(d, "sos")
    t = z.loc[z.start & z.level].copy()
    if t[FAM].nunique() < 100:
        return dict(status="underpowered")
    info = metrics(t)
    first = t.loc[t.early]
    baseline = t.loc[t.base_bmi_date.le(t["first"]) & t.base_waist_date.le(t["first"])].dropna(subset=BODY)
    complete = baseline.dropna(subset=[*TECH, *DATES, *NUT])
    full, stable = quality(t)
    tests = {}

    def fit(label, data=t, y="y2", cov=("y0",), raw=(), method="z", winsor=True):
        v = data.dropna(subset=[y, *cov, *raw])
        f = int(v[FAM].nunique())
        if f < 100:
            tests[label] = dict(n=len(v), families=f, joint=1.)
            return
        k = 2499 if role in ("holdouts", "all") else 1499
        tests[label] = path(v, "fiber", "gut_fiber", y, extra=[*more, *cov], seed=seed,
                            c_more=(v[list(raw)].to_numpy(float) if raw else None), draws=k,
                            method=method, winsor=winsor)

    fit("reference")
    fit("raw", winsor=False)
    fit("rank", method="rank")
    fit("pre", first)
    fit("pre_body", baseline.loc[baseline.early], cov=["y0", *BODY])
    fit("change", y="dy", cov=[])
    fit("all_three", t.loc[full])
    fit("all_three_median", t.loc[full], "med2", ["med0"])
    fit("stable", t.loc[stable])
    fit("stable_body", t.loc[stable], cov=["y0", *BODY])
    fit("time", cov=["y0", *DATES])
    fit("body_matched", baseline)
    fit("body", baseline, cov=["y0", *BODY])
    fit("matched", complete)
    fit("acquisition", complete, cov=["y0", *TECH, *DATES])
    fit("behavior", complete, cov=["y0", *NUT], raw=[*BEHAV, *MED])
    fit("combined", complete, cov=["y0", *BODY, *TECH, *DATES, *NUT], raw=[*BEHAV, *MED])
    fit("attenuation", t, "att2", ["att0"])
    fit("depth", t, "depth2", ["depth0"])
    fit("quality", t, "quality2", ["quality0"])
    p = adjusted([z["joint"] for z in tests.values()])
    print("paired", role, info, flush=True)
    for (key, r), q in zip(tests.items(), p, strict=True):
        r["holm_checks"] = float(q)
        if "ab" in r:
            print("%-10s %-17s %4d ab%+.4f [%+.4f,%+.4f] P%.4g H%.4g" % (
                role, key, r["n"], r["ab"], *r["ci_ab"], r["joint"], q), flush=True)
    return dict(info=info, tests=tests)


def main():
    start = time.monotonic()
    dest = EXTRA/"liver.json"
    check(not dest.exists(), "previously scored")
    d = add_qboxes(joined())
    results = {}
    for j, role in enumerate(["reserved", "outside", "discovery", "holdouts", "all"]):
        t, more = subset(d, role)
        results[role] = run(t, more, role, 20264410+j)
    write(dest, dict(results=results, code=sha(STUDY/"liver_check.py"), elapsed=time.monotonic()-start))
    print("ULTRASOUND COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
