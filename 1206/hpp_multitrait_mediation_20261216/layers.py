"""Add paired measurements, measurement clocks and sensitivity covariates inside Pheno."""
import json
import time

import numpy as np
import pandas as pd

from features import ACT, baseline
from integrity import candidate_lock
from inventory import (FAM, KEY, PID, RAW, ROLE, STUDY, WORK, check, date, raw, read, sha, write)
from phenotypes import AWAY, ROLE_NAME, distinct, panel
from repeat_inputs import repeated

EXTRA = WORK / "exploratory"
CAND = ("tag492", "leftfat", "weight", "vati", "sleepHR", "lyingDBP", "mag", "mfdfa")
DRUG = {"glucose": "A10", "lipids": "C10", "bp": "C0[23789]", "ppi": "A02BC",
        "antibact": "J01", "horm": "G03|H0[1-5]", "mental": "N0[56]", "vit": "A11"}
MED = ["rx_record", "rx_coded", *["rx_" + s for s in DRUG]]
BEHAV = [f"ls{i}{suffix}" for i in range(4) for suffix in ("", "_na")] + ["edu_1", "edu_7", "edu_na"]
FOLD = ["batch_" + str(x) for x in range(5)]
SUBSET = ["reserved", "outside", "discovery", "holdouts", "all"]


def load_candidates(role, d):
    root = WORK / role
    selection = json.loads((WORK / "discovery" / "selection.json").read_bytes())
    names = [v["y"] for v in selection["selected"]]
    check(len(names) == len(CAND), "candidate set")
    lock = candidate_lock(WORK/"discovery/selection.json")
    check(names == [v[2] for v in lock["selected"]], "candidate order")
    if role == "discovery":
        file = root / "traits.parquet"
        digest = json.loads((root / "breadth.json").read_bytes())["sha256"]
    else:
        file = root / "selected.parquet"
        digest = json.loads((root / "replication.json").read_bytes())["selected_sha256"]
    check(sha(file) == digest, "selected phenotypes")
    y = pd.read_parquet(file, columns=[PID, *names]).set_index(PID)
    check(y.index.equals(d.index), "selected alignment")
    y.columns = CAND
    check(np.allclose(y.weight, d.weight, equal_nan=True), "selected weight")
    return y.drop(columns="weight")


def sample_dates(d):
    out = pd.DataFrame(index=d.index)
    for k, name, field, path in [
        ("sleep", "sleepHR", "heart_rate_mean_during_sleep", raw("sleep")),
        ("lipid", "tag492", "tag_49:2", raw("lipid")),
        ("pressure", "lyingDBP", "lying_blood_pressure_diastolic", raw("pressure")),
    ]:
        keys = KEY + ["collection_date", field] + (["quality_score_heart_rate"] if k == "sleep" else [])
        a = read(path, keys, d)
        a = a.loc[a.cohort.eq("10k") & np.isfinite(a[field])].copy()
        a["day"] = date(a.collection_date)
        if k == "sleep":
            a = a.loc[a.quality_score_heart_rate.between(80, 100)]
        for stage, prefix in (("00_00_visit", "base_"), (AWAY, "wave2_")):
            t = a.loc[a.research_stage.eq(stage)]
            by = t.groupby(PID)
            x = by[field].median() if k == "sleep" else distinct(t, PID, [field])[field]
            z = x.reindex(d.index)
            if prefix == "base_":
                check(np.allclose(z, d[name], equal_nan=True), "date replay " + name)
            ok = by.day.count().eq(by.size())
            key = prefix + name
            out[key] = z
            out[key+"_date"] = by.day.min().where(ok).reindex(d.index).where(z.notna())
            out[key+"_end"] = by.day.max().where(ok).reindex(d.index).where(z.notna())
    return out


def lifestyle(d):
    out = pd.DataFrame(index=d.index)
    for j, k in enumerate(ACT):
        z = d[k].astype(float)
        check(z.dropna().between(0, 24 if j == 3 else 7).all(), "activity or sleep range")
        out[f"ls{j}"] = z.fillna(0)
        out[f"ls{j}_na"] = z.isna().astype(float)
    name = "domestic_education_qualifications"
    t = baseline(read(RAW / "sociodemographics/ukbb.parquet", KEY + [name], d))
    v = t[name].astype(str)
    for key, pat in (("edu_1", "1"), ("edu_7", "7"), ("edu_any", "[1-7]")):
        out[key] = v.str.contains(r"(?<!\d)" + pat + r"(?!\d)").groupby(t[PID]).max().reindex(
            d.index, fill_value=False).astype(float)
    out["edu_na"] = 1. - out.edu_any
    # Record presence separately. No current-use or non-use inferred from absent codes.
    fields = ["collection_date", "atc3", "atc4", "atc5"]
    a = baseline(read(RAW / "medications/medications.parquet", KEY + fields, d))
    t = a.loc[date(a.collection_date).le(a[PID].map(d.gut_date))].copy()
    tokens = t[fields[1:]].astype(str).agg(" ".join, axis=1).str.upper()
    t["rx_record"] = True
    t["rx_coded"] = tokens.str.contains(r"\b[A-Z][0-9]{2}")
    for key, pat in DRUG.items():
        t["rx_"+key] = tokens.str.contains(r"\b(?:" + pat + ")")
    rx = t.groupby(PID)[MED].max().reindex(d.index, fill_value=False).astype(float)
    check(rx.rx_coded.mean() > .1, "medication coding failed")
    return out.join(rx)


def stage_clocks(d):
    summaries = {}
    for y in ("bmi", "waist", "fatmass", "vat", "sos", "tag492", "sleepHR", "lyingDBP", "meanCGM", "mag"):
        m = d.oral_date if y == "lyingDBP" else d.gut_date
        if y in ["meanCGM", "mag"]:
            a, b = d.startCGM, d.endCGM
        else:
            a = d["base_"+y+"_date"]
            b = d.get("base_"+y+"_end", a)
        use = d[y].notna() & a.notna() & b.notna() & m.notna()
        before = int((use & b.lt(m)).sum())
        after = int((use & a.gt(m)).sum())
        ordered = int((use & d["last"].lt(m) & a.gt(m)).sum())
        lag = (b[use]-m[use]).dt.days.quantile([.1, .5, .9]).tolist()
        summaries[y] = dict(n=int(use.sum()), pre=before, post=after, strict=ordered, lag=lag)
        print(y, int(use.sum()), "before M", before, "after M", after, "ordered", ordered, lag)
    return summaries


def population():
    frames = []
    for role in ROLE_NAME:
        t = panel(role)
        t["role"] = role
        frames.append(t)
    d = pd.concat(frames, verify_integrity=True)
    check(d.groupby(FAM).role.nunique().max() == 1, "families across roles")
    return d


def main():
    start = time.monotonic()
    EXTRA.mkdir(parents=True, exist_ok=True)
    check(not (EXTRA/"layers.json").exists(), "cache exists")
    base = population()
    cand = pd.concat([load_candidates(k, base.loc[base.role.eq(k)]) for k in ROLE_NAME])
    d = base.join(cand)
    t = d.join(sample_dates(d)).join(lifestyle(d))
    clocks = stage_clocks(t)
    print("record fractions", t[MED].mean().round(3).to_dict())
    print("night follow-up", t.wave2_sleepHR.count(), "with aligned baseline",
          int((t.wave2_sleepHR.notna() & t.base_sleepHR_end.lt(t.gut_date)).sum()))
    out = t.drop(columns=base.columns)
    p = EXTRA/"layers.parquet"
    out.rename_axis(PID).reset_index().to_parquet(p, index=False)
    write(EXTRA/"layers.json", dict(clocks=clocks, sha256=sha(p), code=sha(STUDY/"layers.py"),
          n=len(t), seconds=time.monotonic()-start))
    print("LAYERS COMPLETE", len(t), int(time.monotonic()-start))


def joined():
    p = EXTRA/"layers.parquet"
    check(sha(p) == json.loads((EXTRA/"layers.json").read_bytes())["sha256"], "layer digest")
    a = pd.read_parquet(p).set_index(PID, verify_integrity=True)
    d = population()
    check(a.index.equals(d.index), "additional covariate alignment")
    d = d.join(a).join(repeated())
    d["holdout"] = d.role.eq("outside").astype(float)
    for j, col in enumerate(FOLD):
        d[col] = d.cv_fold.fillna(-1).eq(j).astype(float)
    return d


def subset(d, role):
    if role == "all":
        return d.copy(), ["holdout", *FOLD]
    if role == "holdouts":
        return d.loc[d.role.ne("discovery")].copy(), ["holdout"]
    check(role in ROLE_NAME, "role")
    return d.loc[d.role.eq(role)].copy(), FOLD if role == "discovery" else []


if __name__ == "__main__":
    main()
