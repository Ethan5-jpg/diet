"""Link registered baseline traits and dated clinical values. Separate runs by role."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from inventory import (D, DISC, FAM, HELD, KEY, PID, PROJECT, RAW, ROLE, STUDY, WORK, check,
                       date, raw, read, sha, shared, write)
from features import OUTSIDE, FOOD
from scores import scored

PANEL = ("meanCGM", "daySD", "dayCV", "bmi", "waist", "vat", "fatmass", "sos")
FUTURE = ("bmi", "waist", "vat", "fatmass", "sbp", "hdl", "tg", "hba1c")
CGM = {"meanCGM", "daySD", "dayCV", "betweenSD"}
REGISTRY = {"bmi": "bmi", "vat_volume": "vat", "total_fat_mass": "fatmass", "liver_speed_of_sound": "sos",
            "liver_elasticity": "elasticity", "liver_velocity": "velocity", "liver_attenuation": "attenuation",
            "liver_viscosity": "viscosity", "liver_dispersion": "dispersion"}
REG_UNITS = {"bmi": "kg/m^2", "vat": "cm^3", "fatmass": "g", "sos": "m/s"}
LAB = {"hdl": "hdl_cholesterol", "tg": "triglycerides", "hba1c": "hba1c", "ldl": "ldl_cholesterol",
       "tc": "total_cholesterol", "glu": "glucose", "alt": "alt", "ast": "ast", "ggt": "ggt", "urate": "urate",
       "neut": "neutrophils_num", "wbc": "wbc", "cr": "creatinine", "albumin": "albumin"}
TRAITS = {
    "anthropometrics": {"bmi": "bmi", "waist": "waist_circumference", "weight": "weight",
                         "height": "height", "hip": "hip_circumference", "whr": "waist_to_hip_ratio"},
    "body": {"vat": "total_scan_vat_volume", "fatmass": "body_comp_total_fat_mass",
             "pctfat": "body_comp_total_tissue_percent_fat", "trunk": "body_comp_trunk_fat_mass",
             "lean": "body_comp_total_lean_mass"},
    "pressure": {z: ["sitting_blood_pressure_" + n, "sitting_second_blood_pressure_" + n]
                 for z, n in [("sbp", "systolic"), ("dbp", "diastolic"), ("pulse", "pulse_rate")]},
    "blood": {k: "bt__" + v + "_float_value" for k, v in LAB.items()},
    "liver": {"sos": "speed_of_sound_qbox", "attenuation": "attenuation_coefficient_qbox"},
}
AWAY = "02_00_visit"
ROLE_NAME = {"discovery": DISC, "reserved": HELD, "outside": OUTSIDE}


def role_data(which):
    d = scored()
    return d.loc[d.eligible & d[ROLE].eq(ROLE_NAME[which])].set_index(PID, drop=False).rename_axis(None)


def clinical_source(tag):
    return RAW / "liver_ultrasound/liver_ultrasound.parquet" if tag == "liver" else raw(tag)


def read_clinical(d, tag):
    path = clinical_source(tag)
    by_trait = TRAITS[tag]
    fields = set(pq.ParquetFile(path).schema_arrow.names)
    mapping = {n: [v] if isinstance(v, str) else v for n, v in by_trait.items()}
    good = {n: v for n, v in mapping.items() if set(v) <= fields}
    check(set(mapping.keys() & set(FUTURE)).issubset(good), "missing core field " + tag)
    keys = KEY[:2] + ["collection_date"]
    if "research_stage" in fields:
        keys.append("research_stage")
    t = read(path, keys + sorted({k for cols in good.values() for k in cols}), d)
    t = t[t.cohort.eq("10k")].copy()
    t["date"] = date(t.collection_date)
    if "research_stage" not in t:
        t["research_stage"] = "undated_stage"
    vals = t[[PID, "research_stage", "date"]].copy()
    for n, v in good.items():
        z = t[v].apply(pd.to_numeric, errors="coerce")
        z = z.where(np.isfinite(z) & (z >= 0 if tag == "blood" else z > 0))
        vals[n] = z.mean(axis=1)
        if n == "hba1c":
            vals[n] = vals[n].where(vals[n].between(3, 18))
    # Liver measurements are replicate boxes from one exam.
    if tag == "liver":
        vals = vals.groupby([PID, "research_stage", "date"], as_index=False, dropna=False)[list(good)].mean()
    return vals, list(good)


def distinct(frame, keys, cols):
    group = frame.groupby(keys, observed=True)[cols]
    return group.first().where(group.nunique() <= 1)


def date_links(d, tag):
    t, names = read_clinical(d, tag)
    out = {}
    if tag != "blood":
        for visit, prefix in [("00_00_visit", "base_"), (AWAY, "wave2_")]:
            page = t.loc[t.research_stage.eq(visit)]
            fixed = distinct(page, PID, names + ["date"]).reindex(d.index)
            for k in names:
                out[prefix + k] = fixed[k]
                out[prefix + k + "_date"] = fixed.date.where(fixed[k].notna())
    daily = distinct(t.dropna(subset=["date"]), [PID, "date"], names).reset_index()
    daily = daily.join(d[["first", "last", "gut_date"]], on=PID)
    before = (daily["first"] - daily.date).dt.days
    after = (daily.date - daily.gut_date).dt.days
    ordered = daily["last"] < daily.gut_date
    for name in names:
        valid = daily[name].notna()
        for prefix, eligible, ascend in (
                ("prior_", before.between(1, 730), False),
                ("next_", ordered & after.between(1, 1095), True),
                ("late_", ordered & after.between(90, 1095), True)):
            a = daily.loc[eligible & valid, [PID, name, "date"]].sort_values("date", ascending=ascend)
            a = a.drop_duplicates(PID).set_index(PID).reindex(d.index)
            out[prefix + name] = a[name]
            out[prefix + name + "_date"] = a.date
    return pd.DataFrame(out, index=d.index)


def cgm(d):
    flags = ["person_phenotype_selected_connection", "point_qc_verified", "cgm_day_eligible"]
    y = ["glucose_mean_mg_dL", "glucose_sd_mg_dL", "glucose_CV_pct"]
    path = shared("cgm_visit_phenotypes")
    file = PROJECT / "data_qc/w14_eligibility_20261029/final_artifact_manifest.json"
    receipt = [r for r in json.loads(file.read_bytes()) if r["path"] == str(path)]
    check(len(receipt) == 1 and receipt[0]["sha256"] == sha(path), "cgm freeze")
    v = read(path, KEY + ["connection_id", "value", "n_qualified_CGM_days", "point_qc_verified",
                          "phenotype_eligible", "outcome_id", "device", "unit", "aggregation"], d)
    v = v.loc[v.phenotype_eligible & v.point_qc_verified & v.n_qualified_CGM_days.ge(3)]
    check(v.outcome_id.eq("glucose_visit_equal_day_mean").all() and v.unit.eq("mg/dL").all()
          and v.aggregation.eq("equal_qualified_day_mean_same_visit_no_food_overlap_requirement").all(),
          "CGM definition")
    q = read(shared("cgm_visit_qualified_daily"), KEY + ["date", "connection_id", "unit"] + y + flags, d)
    q = q.loc[q[flags].eq(True).all(axis=1) & q.unit.eq("mg/dL")].copy()
    q["date"] = date(q.date)
    q["connection_id"] = q.connection_id.astype("string")
    v["connection_id"] = v.connection_id.astype("string")
    q = q.merge(v[KEY + ["connection_id"]], on=KEY + ["connection_id"], validate="many_to_one")
    check(not v.duplicated(KEY).any() and not q.duplicated(KEY + ["date"]).any(), "CGM duplicates")
    pos = q.groupby(KEY)
    means = pos[y].mean().where(pos[y].count().ge(3))
    means.columns = ["meanCGM", "daySD", "dayCV"]
    means["betweenSD"] = pos[y[0]].std()
    means["startCGM"] = pos.date.min()
    means["endCGM"] = pos.date.max()
    x = v.merge(means.reset_index(), on=KEY, validate="one_to_one")
    check(len(x) == len(v) and np.allclose(x.meanCGM, x.value, atol=1e-6), "CGM equal-day replay")
    out = pd.DataFrame(index=d.index)
    for stage, pref in (("00_00_visit", ""), (AWAY, "wave2_")):
        page = x.loc[x.research_stage.eq(stage) & x.cohort.eq("10k")].set_index(PID).reindex(d.index)
        for name in ["meanCGM", "daySD", "dayCV", "betweenSD", "device", "startCGM", "endCGM", "connection_id"]:
            out[pref + name] = page[name]
    return out


def registry(d):
    a = read(shared("outcome_registry"), KEY + ["outcome_id", "phenotype_eligible", "value", "unit",
             "first_collection_date", "last_collection_date"], d)
    a = a.loc[a.cohort.eq("10k") & a.research_stage.eq("00_00_visit") & a.phenotype_eligible.eq(True)
              & a.outcome_id.isin(REGISTRY)].copy()
    a["endpoint"] = a.outcome_id.map(REGISTRY)
    for name, u in REG_UNITS.items():
        units = set(a.loc[a.endpoint.eq(name), "unit"])
        check(not units or units == {u}, "registry units " + name + " " + str(units))
    check(not a.duplicated([PID, "endpoint"]).any(), "duplicate registry")
    return a.pivot(index=PID, columns="endpoint", values="value").reindex(
        index=d.index, columns=list(REGISTRY.values())).astype(float)


def audit_replay(d, out):
    for key, target in [("D_Glu", "meanCGM"), ("D_TotalFat", "fatmass"), ("D_VAT", "vat"),
                        ("D_Liver_speed_of_sound", "sos")]:
        v = read(D / (key + "_raw_Y_TRE_ONLY.parquet"), KEY + ["Y_value"], d)
        t = v.merge(d[KEY], on=KEY, validate="one_to_one").set_index(PID)
        ok = t.Y_value.notna() & out[target].reindex(t.index).notna()
        check(np.allclose(t.loc[ok, "Y_value"], out.loc[t.index[ok], target], rtol=1e-7),
              "frozen " + key + " differs")
        print("replay", key, int(ok.sum()), "of", int(t.Y_value.notna().sum()), "present", out[target].count())


def build(d, discovery=False):
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(cgm, d), pool.submit(registry, d)]
        jobs += [pool.submit(date_links, d, tag) for tag in TRAITS]
        out = pd.concat([j.result() for j in jobs], axis=1, verify_integrity=True)
    for name in ["waist", "hip", "weight", "height", "whr", "sbp", "dbp", "pulse", "pctfat", "trunk", "lean"]:
        out[name] = out["base_" + name]
    if discovery:
        audit_replay(d, out)
    for tag in ["bmi", "vat", "fatmass", "sos"]:
        shared_values = out[[tag, "base_" + tag]].dropna()
        if len(shared_values):
            agree = np.isclose(shared_values.iloc[:, 0], shared_values.iloc[:, 1], rtol=1e-5).mean()
            print("registry vs visit", tag, len(shared_values), round(agree, 4))
    for ep in FUTURE:
        y = out["next_" + ep]
        late = out["late_" + ep]
        before = out["prior_" + ep]
        lag = (out["next_" + ep + "_date"] - d.gut_date).dt.days
        check(lag[y.notna()].between(1, 1095).all()
              and (out["prior_" + ep + "_date"].loc[before.notna()] < d["first"].loc[before.notna()]).all(),
              "outcome chronology")
        print("ordered", ep, int(y.count()), "with prior", int((y.notna() & before.notna()).sum()),
              "90d", int(late.count()), "lag", lag.quantile([.1, .5, .9]).round(1).tolist())
    print("visit coverage", out[list(PANEL)].count().to_dict(), "devices", out.device.value_counts().to_dict())
    return out


def panel(which):
    d = role_data(which)
    p = WORK / which / "phenotypes.parquet"
    r = json.loads((p.parent / "phenotypes.json").read_bytes())
    check(sha(p) == r["sha256"], "changed phenotype file")
    joined = pd.read_parquet(p)
    check(np.array_equal(joined[PID], d.index), "phenotype alignment")
    return d.join(joined.set_index(PID))


def main():
    start = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=ROLE_NAME)
    ap.add_argument("--lock", help="SHA256 of the sealed discovery selection")
    args = ap.parse_args()
    if args.role != "discovery":
        check(args.lock == sha(WORK / "discovery" / "selection.json"), "discovery selection required")
    d = role_data(args.role)
    print("preparing", args.role, len(d), d[FAM].nunique(), flush=True)
    dest = WORK / args.role
    dest.mkdir(exist_ok=True, parents=True)
    check(not (dest / "phenotypes.json").exists(), "immutable role panel already built")
    out = build(d, args.role == "discovery")
    p = dest / "phenotypes.parquet"
    out.rename_axis(PID).reset_index().to_parquet(p, index=False)
    write(dest / "phenotypes.json", dict(sha256=sha(p), n=len(d), role=args.role, selection=args.lock,
          code=sha(STUDY / "phenotypes.py"), seconds=time.monotonic()-start))
    print("PANEL COMPLETE", args.role, int(time.monotonic()-start), flush=True)


if __name__ == "__main__":
    main()
