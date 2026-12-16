"""Quantitative baseline panel adapted from the HPP Full_pheno V11 definitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from inventory import FAM, KEY, PID, RAW, STUDY, WORK, check, date, raw, read, sha, write
from phenotypes import CGM, PANEL, distinct, panel

SOURCES = {
    "anth": ("anthropometrics/anthropometrics", r"^(height|weight|bmi|.*circumference|waist_to_hip_ratio)$"),
    "pressure": ("blood_pressure/blood_pressure", r"^(lying|sitting|standing).*blood_pressure_"),
    "body": ("body_composition/body_composition", r"^(body_comp_|total_scan_)"),
    "bone": ("bone_density/bone_density", r"^(body_|bone_|bmd_|total_|.*(bmd|bmc|t_score|z_score|tissue_percent_fat))"),
    "carotid": ("carotid_ultrasound/carotid_ultrasound", r"^imt_(left|right)$"),
    "liver": ("liver_ultrasound/liver_ultrasound_aggregated", r"^(elasticity|velocity|viscosity|attenuation|dispersion|speed_of_sound)_"),
    "grip": ("hand_grip/hand_grip", r"^(finger|hand)_grip_strength_"),
    "retina": ("fundus/microvasculature", r"(left|right)$"),
    "lipid": ("serum_lipidomics/serum_lipidomics", r".+"),
    "nmr": ("nightingale_metabolomics/nightingale_metabolomics", r".+"),
    "cgm": ("cgm/iglu", r"^cgm_(?!mean$)"),
    "ecg": ("ecg/ecg", r"^(hr_bpm|[a-z_]+_ms|[pqt]+_axis|[a-z]+_mv_.*)$"),
    "sleep": ("sleep/sleep", r"^(ahi(_|$)|odi(_|$)|.*spo2|.*saturation|.*heart_rate)"),
    "hrv": ("sleep/hrv", r"^hrv_(?!quality_).+_during_(night|nrem|rem|wake)$"),
    "blood_prior": ("blood_tests/blood_tests", r"^bt__.+_float_value$"),
    "adiposity": ("curated_phenotypes/abdominal_adiposity", r"(vat_sat_ratio|vat_index|sat_mass|visceral_adipose_index)$"),
    "renal": ("curated_phenotypes/ckd", r"(egfr|blood_bun|blood_creatinine|urine_acr|urine_microalbumin|urine_creatinine)$"),
    "glycemic": ("curated_phenotypes/diabetes", r"(hba1c|fpg|ealc|hbgi|mage)$"),
    "lipids": ("curated_phenotypes/hyperlipidemia", r"_value$"),
    "liver_indices": ("curated_phenotypes/mafld", r"(index|score|fli|hsi|fib4|imaging|cap|alt|ast)$"),
}
FIXED = {"anth": ["bmi", "waist", "height", "hip", "weight", "whr"],
         "body": ["vat", "fatmass", "trunk", "lean", "pctfat"],
         "pressure": ["sbp", "dbp", "pulse"],
         "liver": ["sos", "elasticity", "velocity", "attenuation", "dispersion", "viscosity"],
         "cgm": ["meanCGM", "daySD", "dayCV", "betweenSD"]}
ALIAS = {name: group for group, cols in FIXED.items() for name in cols}


def group(name):
    return ALIAS.get(name, name.split(":", 1)[0])


def load_group(tag, d, subset=None, safe=None):
    """Filter identifiers at input. When requested read only the named held-out traits."""
    file, pattern = SOURCES[tag]
    path = RAW / (file + ".parquet")
    schema = pq.ParquetFile(path).schema_arrow
    fields = [v.name for v in schema if (pa.types.is_integer(v.type) or pa.types.is_floating(v.type))
              and v.name not in {*KEY, "array_index", "connection_id"} and re.search(pattern, v.name, re.I)
              and not v.name.startswith("quality_score")]
    if subset is not None:
        fields = [k for k in fields if tag + ":" + k in subset]
    if not fields:
        return pd.DataFrame(index=d.index)
    hrv = ["hrv_quality_score_during_" + z for z in ("night", "nrem", "rem", "wake")]
    ecg = "MDC_ECG_LEAD_II__ecg_quality"
    quality = dict(hrv=hrv, sleep=["quality_score_spo2", "quality_score_heart_rate"],
                   cgm=["connection_id"], ecg=["array_index"], nmr=["array_index"], blood_prior=["collection_date"])
    keys = KEY[:2] if tag == "blood_prior" else KEY
    keys = [k for k in keys if k in schema.names]
    z = read(path, [*keys, *quality.get(tag, []), *fields], d)
    if "cohort" in keys:
        z = z.loc[z.cohort.eq("10k")]
    else:
        check(safe is not None, "unresolved cohort")
        z = z.loc[z[PID].isin(safe)]
    if "research_stage" in keys:
        z = z.loc[z.research_stage.eq("00_00_visit")]
    check(tag == "blood_prior" or "research_stage" in keys, "no research stage " + tag)
    if tag in ["nmr", "ecg"]:
        join = KEY + ["array_index"]
        qpath = RAW / ("ecg/ecg_qc.parquet" if tag == "ecg" else "nightingale_metabolomics/tags_per_biomarker.parquet")
        qcols = [ecg] if tag == "ecg" else [k + "_tag" for k in fields]
        q = read(qpath, join + qcols, d)
        q = q[q.cohort.eq("10k") & q.research_stage.eq("00_00_visit")]
        z = z.merge(q, on=join, how="inner", validate="one_to_one")
        if tag == "ecg":
            z = z.loc[z[ecg].eq("Excellent")]
        else:
            z[fields] = z[fields].mask(z[qcols].notna().to_numpy())
    if tag == "cgm":
        z = z.loc[z.connection_id.astype("string").eq(z[PID].map(d.connection_id).astype("string"))]
    cols = z[fields].apply(pd.to_numeric, errors="coerce").astype(float)
    cols = cols.where(np.isfinite(cols))
    if tag in ["sleep", "hrv"]:
        for k in fields:
            which = ("hrv_quality_score_during_" + k.rsplit("_", 1)[-1] if tag == "hrv" else
                     "quality_score_heart_rate" if "heart_rate" in k else "quality_score_spo2")
            cols[k] = cols[k].where(z[which].between(80, 100))
    if tag == "blood_prior":
        # Blood records before the diary are temporal comparators, not future outcomes.
        lag = (z[PID].map(d["first"]) - date(z.collection_date)).dt.days
        for k in fields:
            ok = lag.between(1, 365) & cols[k].ge(0)
            if k == "bt__hba1c_float_value":
                ok &= cols[k].between(3, 18)
            nearest = lag.where(ok).groupby(z[PID]).transform("min")
            cols[k] = cols[k].where(lag.eq(nearest) & ok)
    cols[PID] = z[PID]
    if tag in ["sleep", "hrv"]:
        values = cols.groupby(PID, observed=True)[fields].median()
    else:
        values = distinct(cols, PID, fields)
    return values.reindex(d.index).add_prefix(tag + ":")


def assemble(d, selected=None):
    tags = list(SOURCES) if selected is None else sorted({group(x) for x in selected if ":" in x})
    need = [k for k in ALIAS if selected is None or k in selected]
    safe = None
    if any(SOURCES[t][0].startswith("curated_") for t in tags):
        pop = read(RAW / "population/population.parquet", KEY[:2], d).drop_duplicates()
        safe = pop.loc[~pop.duplicated(PID, keep=False) & pop.cohort.eq("10k"), PID]
    frames = [d[need]]
    with ThreadPoolExecutor(4) as ex:
        pending = {tag: ex.submit(load_group, tag, d, selected, safe) for tag in tags}
        for tag, future in pending.items():
            z = future.result()
            print("source", tag, len(z.columns), flush=True)
            frames.append(z)
    y = pd.concat(frames, axis=1, verify_integrity=True)
    if selected is not None:
        check(set(selected) == set(y), "missing selected endpoint")
        return y
    return y


def retain(d, y):
    family = d[FAM].to_numpy()
    seen, keep, removed = {}, [], {}
    for k in y:
        a = y[k].to_numpy(float)
        ok = np.isfinite(a)
        observed = a[ok]
        why = None
        if len(np.unique(family[ok])) < 200:
            why = "families"
        elif len(np.unique(observed)) < 10 or np.std(np.clip(observed, *np.quantile(observed, [.01, .99]))) < 1.e-11:
            why = "degenerate"
        key = hashlib.sha256(np.packbits(ok).tobytes()+observed.astype("<f8").tobytes()).hexdigest()
        if why is None and key in seen:
            why = "duplicate " + seen[key]
        if why is not None:
            removed[k] = why
        else:
            seen[key] = k
            keep.append(k)
    check(set(PANEL) <= set(keep), "primary panel incomplete")
    return y[keep], removed


def main():
    start = time.monotonic()
    d = panel("discovery")
    root = WORK / "discovery"
    check(not (root / "breadth.json").exists(), "existing discovery panel")
    y = assemble(d)
    retained, excluded = retain(d, y)
    cache = root / "traits.parquet"
    retained.rename_axis(PID).reset_index().to_parquet(cache, index=False)
    counts = pd.Series([group(k) for k in retained]).value_counts().to_dict()
    print("ELIGIBLE", retained.shape, counts, flush=True)
    write(root / "breadth.json", dict(fields=len(y.columns), counts=counts, excluded=excluded,
          code=sha(STUDY / "breadth.py"), sha256=sha(cache), seconds=time.monotonic()-start))
    print("TRAITS COMPLETE", int(time.monotonic()-start))


if __name__ == "__main__":
    main()
