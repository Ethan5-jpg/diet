"""Dated two-visit outcome pairs. No searches in the other roles."""
import hashlib
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from breadth import SOURCES
from inventory import FAM, KEY, PID, RAW, STUDY, WORK, check, date, read, sha, write
from paths import adjusted, path
from phenotypes import AWAY, clinical_source, distinct, panel
from scores import X_NAMES

ROOT = WORK/"prospective"
SOURCES2 = ("anth", "pressure", "body", "bone", "carotid", "grip", "ecg", "blood_prior", "liver")
SEEN = {
    "anth": {"waist_circumference", "weight", "bmi"},
    "pressure": {"sitting_blood_pressure_systolic", "sitting_second_blood_pressure_systolic",
                 "sitting_blood_pressure_pulse_rate", "sitting_second_blood_pressure_pulse_rate",
                 "lying_blood_pressure_diastolic"},
    "body": {"body_comp_total_fat_mass", "total_scan_vat_volume"},
    "blood_prior": {"bt__"+k+"_float_value" for k in ["hdl_cholesterol", "triglycerides", "hba1c"]},
}
ULTRA = ("elasticity_qbox_mean", "velocity_qbox_mean", "viscosity_qbox_mean", "dispersion_qbox_mean")
CODE = ["REPEATED_PANEL.md", "prospective.py", "inventory.py", "features.py", "scores.py",
        "phenotypes.py", "breadth.py", "paths.py"]


def load_dated(tag, d, use=None):
    source, pattern = SOURCES[tag]
    p = RAW/(source+".parquet") if tag != "liver" else clinical_source("liver")
    schema = pq.ParquetFile(p).schema_arrow
    if tag == "liver":
        fields = [k for k in ULTRA if k in schema.names]
    else:
        fields = [v.name for v in schema if re.search(pattern, v.name, re.I)
                  and v.name not in [*KEY, "array_index", *SEEN.get(tag, set())]
                  and (pa.types.is_floating(v.type) or pa.types.is_integer(v.type))]
    if use is not None:
        fields = [k for k in fields if k in use]
        check(set(fields) == set(use), "verification fields")
    check(fields, "no data dictionary entries " + tag)
    keys = KEY[:2] if tag == "blood_prior" else KEY
    if tag == "ecg":
        keys = [*keys, "array_index"]
    a = read(p, [*keys, "collection_date", *fields], d)
    a = a.loc[a.cohort.eq("10k")]
    if tag != "blood_prior":
        a = a.loc[a.research_stage.isin(["00_00_visit", AWAY])]
    if tag == "ecg":
        flag = "MDC_ECG_LEAD_II__ecg_quality"
        b = read(RAW/"ecg/ecg_qc.parquet", [*keys, flag], d)
        a = a.merge(b.loc[b[flag].eq("Excellent"), keys], on=keys, validate="one_to_one")
    a = a.copy()
    a["day"] = date(a.collection_date)
    a = a.dropna(subset=["day"])
    z = a[fields].astype(float)
    z = z.where(np.isfinite(z))
    if tag in ("blood_prior", "liver"):
        z = z.where(z.ge(0) if tag == "blood_prior" else z.gt(0))
    t = pd.concat([a[[*keys, "day"]], z], axis=1)
    if tag == "liver":
        t = t.groupby([*KEY, "day"], as_index=False, observed=True)[fields].mean()
    return t, fields


def calendar(t, fields, tag, d, site):
    by_date = distinct(t, [PID, "day"], fields).reset_index() if tag == "blood_prior" else t
    lag0 = (by_date[PID].map(d["first"])-by_date.day).dt.days
    lag2 = (by_date.day-by_date[PID].map(d[site+"_date"])).dt.days
    i0 = lag0.between(0, 730)
    i2 = lag2.between(90, 1095)
    if tag == "blood_prior":
        # By date already unique. Last valid before and first valid after, per test.
        pre = by_date.loc[i0].sort_values("day").groupby(PID, observed=True)[fields].last()
        post = by_date.loc[i2].sort_values("day").groupby(PID, observed=True)[fields].first()
    else:
        def at(mask, stage):
            page = by_date.loc[by_date.research_stage.eq(stage)]
            one_day = page.groupby(PID, observed=True).day.nunique().eq(1)
            z = distinct(page.loc[mask.reindex(page.index)], PID, fields)
            return z.loc[z.index.isin(one_day.index[one_day])]
        pre = at(i0, "00_00_visit")
        post = at(i2, AWAY)
    keep = d["last"].lt(d[site+"_date"])
    pre = pre.reindex(d.index).where(keep, axis=0)
    post = post.reindex(d.index).where(keep, axis=0)
    ok = pre.notna() & post.notna()
    return pre.where(ok), post.where(ok)


def sources(d, tag, selected=None):
    use = None if selected is None else {q["field"] for q in selected}
    t, fields = load_dated(tag, d, use)
    out = {}
    for site in ("gut", "oral"):
        if selected is not None and not any(s["site"] == site for s in selected):
            continue
        pre, post = calendar(t, fields, tag, d, site)
        out[site] = (pre, post)
    return out


def model(d, pair, field, x, m, minimum=200, draws=0, seed=20265309):
    b, a = pair
    mask = b[field].notna() & a[field].notna() & d[x].notna() & d[m].notna()
    t = d.loc[mask].copy()
    info = dict(n=len(t), families=int(t[FAM].nunique()))
    if info["families"] < minimum:
        return dict(**info, status="low support")
    t["before"], t["later"] = b.loc[mask, field], a.loc[mask, field]
    t["change"] = t.later-t.before
    for k in ["before", "later", "change"]:
        if t[k].nunique() < 10 or np.ptp(np.quantile(t[k], [.01, .99])) < 1.e-9:
            return dict(**info, status="low resolution")
    original = path(t, x, m, "later", extra=["before"], draws=draws, seed=seed)
    difference = path(t, x, m, "change", draws=draws, seed=seed)
    info.update(baseline=original, change=difference,
                concordant=bool(all(original[k]*difference[k] > 0 for k in ("a", "b"))))
    if minimum == 200 and original["joint"] < .01 and info["concordant"]:
        signs = 0
        for j in range(5):
            sample = t.loc[t.cv_fold.eq(j)]
            if sample[FAM].nunique() < 30 or sample.later.nunique() < 4:
                continue
            p = path(sample, x, m, "later", extra=["before"])
            signs += int(p["ab"]*original["ab"] > 0)
        info.update(stable=signs)
    return info


def fingerprint(b, a, name):
    z = np.column_stack([b[name], a[name]])
    x = np.isfinite(z).all(1)
    h = hashlib.sha256(x.tobytes())
    h.update(z[x].astype("<f8").tobytes())
    return h.hexdigest()


def select(rows):
    eligible = [r for r in rows if r["baseline"]["joint"] < .01 and r.get("stable", 0) >= 4 and r["concordant"]]
    eligible.sort(key=lambda r: (r["baseline"]["joint"], r["source"]+":"+r["field"], r["x"], r["m"]))
    picked = []
    for z in eligible:
        if z["source"] not in {r["source"] for r in picked}:
            picked.append(z)
            if len(picked) >= 6:
                break
    return picked


def discovery():
    start = time.monotonic()
    ROOT.mkdir(parents=True, exist_ok=True)
    check(not (ROOT/"panel_lock.json").exists(), "prospective screen already frozen")
    d = panel("discovery")
    rows = []
    seen = set()
    counts = {}
    for tag in SOURCES2:
        blocks = sources(d, tag)
        nfields = len(blocks["gut"][0].columns)
        taken = 0
        for site, (pre, post) in blocks.items():
            for field in sorted(pre.columns):
                if pre[field].count() < 200:
                    continue
                key = (site, fingerprint(pre, post, field))
                if key in seen:
                    continue
                seen.add(key)
                for x in X_NAMES:
                    m = site+"_"+x
                    info = model(d, (pre, post), field, x, m)
                    if "status" in info:
                        continue
                    rows.append(dict(source=tag, field=field, x=x, m=m, site=site, **info))
                    taken += 1
        counts[tag] = dict(fields=nfields, tests=taken)
        print(tag, nfields, taken, "elapsed", int(time.monotonic()-start), flush=True)
    check(len(rows) > 0, "no eligible paths")
    q = adjusted([r["baseline"]["joint"] for r in rows], "bh")
    for r, p in zip(rows, q, strict=True):
        r.update(q=float(p))
    selected = select(rows)
    file = ROOT/"panel_discovery.json"
    write(file, rows)
    traits = len({(r["source"], r["field"]) for r in rows})
    summary = dict(counts=counts, traits=traits, tests=len(rows), bh=int((q < .05).sum()),
                   candidate_paths=[[z[k] for k in ("x", "m", "source", "field")] for z in selected])
    lock = ROOT/"panel_lock.json"
    write(lock, dict(summary=summary, selected=selected, code={k: sha(STUDY/k) for k in CODE},
                     screen_sha256=sha(file)))
    print("NEW SCREEN", traits, len(rows), int((q < .05).sum()), "selected", len(selected))
    for z in selected:
        print(z["x"], z["m"], z["source"], z["field"], z["n"], z["stable"],
              "baseline %.5f p%.4g BH%.3g change %.5f" % (
                  z["baseline"]["ab"], z["baseline"]["joint"], z["q"], z["change"]["ab"]))
    print("PROSPECTIVE LOCK", sha(lock), "duration", int(time.monotonic()-start))


if __name__ == "__main__":
    discovery()
