"""Rebuild diet and locked microbiome inputs. Does not read outcome values."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from inventory import (D, DAY, DISC, FAM, HELD, KEY, PID, PROJECT, ROLE, STUDY, W20,
                       WORK, check, date, read, roster, samples, sha, shared, write)

OUTSIDE = "outside"
RELATED = "observed_related_group_id"
SMOKE = "smoking_current_status_label"
ALCOHOL = "alcohol_current_frequency_label"
ACT = ["activity_walking_10min_days_weekly_numeric", "activity_moderate_days_weekly_numeric",
       "activity_vigorous_days_weekly_numeric", "sleep_hours_daily_numeric"]
HOST = ["age_calendar_years", "sex_code", SMOKE, ALCOHOL, *ACT, RELATED]
TAXA = [("ruminococcus_bromii",), ("bifidobacterium_adolescentis",),
        ("eubacterium_rectale", "agathobacter_rectalis")]
FOOD = PROJECT / "data_qc/preprocessing_20261030_v1/food_qc_v1/food_daily_primary_TRE_ONLY.parquet"
TMP = WORK / "inputs"
INDEX = "population.parquet"


def baseline(d):
    return d.loc[d.cohort.eq("10k") & d.research_stage.eq("00_00_visit")].copy()


def members():
    r = roster()
    c = baseline(read(shared("covariate_registry"), KEY + HOST))
    check(c[PID].is_unique, "one baseline record")
    t = c.merge(r, on=KEY, how="inner", validate="one_to_one")
    check(len(t) == len(r), "covariate roster")
    links = PROJECT / "freeze/known_related_membership_TRE_ONLY.parquet"
    related = read(links, [PID, "cohort", FAM])
    blocked = related.loc[related.cohort.eq("10k") & related[FAM].isin(r[FAM]), PID]
    check(r[PID].isin(blocked).all(), "known family map")
    old_groups = t[RELATED].dropna()
    a = c.loc[~c[PID].isin(blocked) & c[RELATED].notna() & ~c[RELATED].isin(old_groups)].copy()
    a[FAM] = "w11:" + a[RELATED].astype(str)
    a[ROLE] = OUTSIDE
    s = baseline(read(shared("sample_registry"), KEY + ["site"]))
    a = a.loc[a[PID].isin(s.loc[s.site.eq("gut"), PID])]
    all_people = pd.concat([t, a], ignore_index=True)
    check(all_people[PID].is_unique and all_people.groupby(FAM)[ROLE].nunique().max() == 1
          and all_people.groupby(RELATED)[ROLE].nunique().max() == 1, "overlapping roles")
    d = read(D / "discovery_covariates_food_TRE_ONLY.parquet")
    check(np.array_equal(d.input_row, np.arange(len(d))) and d[ROLE].eq(DISC).all()
          and d.groupby(FAM).cv_fold.nunique().max() == 1
          and set(d.cv_fold) == set(range(5)), "discovery folds")
    fields = KEY + [ROLE, FAM]
    data = all_people.merge(d[fields + ["input_row", "cv_fold"]], on=fields, how="left", validate="one_to_one")
    check(data.loc[data[ROLE].eq(DISC), "input_row"].notna().sum() == len(d) == 4427, "roster order")
    return data.sort_values(["input_row", PID]).reset_index(drop=True), d


def diets(people, disc):
    cols = ["energy_kcal", "fiber_g", "energy_eligible", "fiber_eligible", "n_events",
            "UPF_lower_pp", "UPF_upper_pp"]
    day = read(FOOD, DAY + cols, people).merge(people[KEY], on=KEY, validate="many_to_one")
    day["date"] = date(day.date)
    check(not day.duplicated(DAY).any(), "food days")
    e = day.loc[day.energy_eligible & day.energy_kcal.gt(0)].copy()
    check(len(e) == len(day) and e.energy_kcal.between(500, 4000).all(), "W20 energy QC")
    check(e.UPF_lower_pp.ge(-1e-6).all() and e.UPF_upper_pp.le(100.00001).all()
          and (e.UPF_upper_pp + 1e-7 >= e.UPF_lower_pp).all(), "UPF bounds")
    e["density"] = 1000 * e.fiber_g.where(e.fiber_eligible) / e.energy_kcal
    agg = e.groupby(PID).agg(fiber=("density", "mean"), nd=("density", "count"), ne=("date", "count"))
    archive = disc.set_index(PID)
    us = archive.index[archive.n_fiber_days.ge(3) & archive.fiber_density.notna()]
    check(np.allclose(agg.loc[us, "fiber"], archive.loc[us, "fiber_density"], rtol=1e-8)
          and np.array_equal(agg.loc[us, "nd"], archive.loc[us, "n_fiber_days"]), "fiber replay")
    q = e.loc[e.density.notna()].copy()
    check(q.date.notna().all() and q.density.ge(0).all(), "diet completeness")
    q = q.sort_values([PID, "date"])
    q["daynum"] = q.groupby(PID).cumcount()
    q["block"] = np.where(q.daynum < q.groupby(PID).date.transform("size") // 2, "early", "late")
    features = q.groupby(PID).agg(first=("date", "min"), last=("date", "max"), days=("date", "size"),
                                   kcal=("energy_kcal", "mean"), events=("n_events", "mean"),
                                   fiber=("density", "mean"), upf=("UPF_lower_pp", "mean"),
                                   upf_high=("UPF_upper_pp", "mean"))
    parts = q.groupby([PID, "block"])[["density", "UPF_lower_pp"]].mean().unstack()
    parts.columns = ["_".join(t) for t in parts.columns]
    features = features.join(parts)
    features["span"] = (features["last"] - features["first"]).dt.days + 1
    features["eligible"] = (features.days.ge(3) & features.span.le(90) & features.kcal.gt(0))
    print("fiber replay", len(us), "records", len(q), "eligible by role", flush=True)
    q.to_parquet(TMP / "days.parquet", index=False)
    return features.reset_index()


def panel_indices(taxa):
    names = [s.rsplit("|", 1)[-1].lower().strip().removeprefix("s__").replace(" ", "_") for s in taxa]
    hits = [[k for k, t in enumerate(names) if t in aliases] for aliases in TAXA]
    check([len(z) for z in hits] == [1, 1, 1], "three gut markers")
    return [z[0] for z in hits]


def profiles(site, data, disc, reg):
    mat = shared(site + "_selected_abundance")
    receipt = "004" if site == "oral" else "005"
    fingerprint = json.loads((PROJECT / f"data_qc/{W20}/access_receipts/{receipt}.json").read_bytes())
    check(fingerprint["source_sha256"] == sha(mat), site + " W20 checksum")
    taxa = json.loads((D / f"{site}_taxa.json").read_bytes())
    subset = reg.loc[reg.site.eq(site), KEY + ["sample_id", "mdate"]]
    m = read(mat, KEY + ["sample_id", "site"] + taxa, data)
    m = m.merge(data[KEY], on=KEY, validate="many_to_one")
    check(m.site.eq(site).all() and len(m) == len(subset), site + " rows")
    m = subset.merge(m, on=KEY + ["sample_id"], validate="one_to_one")
    check(len(m) == len(subset), site + " W13 sample mapping")
    m = data[KEY].merge(m, on=KEY, how="left", validate="one_to_one")
    a = m[taxa].to_numpy(float)
    with np.load(D / f"{site}_raw_TRE_ONLY.npz", allow_pickle=False) as f:
        check(np.allclose(a[:len(disc)], f["abundance"], atol=1e-12, rtol=1e-10, equal_nan=True),
              site + " profile replay")
    present = np.isfinite(a).all(axis=1)
    x = a[present]
    check((x >= 0).all() and np.allclose(x.sum(1), 1., atol=.001, rtol=0), site + " scale")
    x = x / x.sum(axis=1, keepdims=True)
    z = pd.DataFrame({PID: data[PID], site + "_date": m.mdate, site + "_observed": present})
    log = np.log(x, out=np.zeros_like(x), where=x > 0)
    z.loc[present, site + "_shannon"] = -(x * log).sum(1)
    z.loc[present, site + "_richness"] = (x > 0).sum(1)
    if site == "gut":
        hit = panel_indices(taxa)
        z.loc[present, "panel3"] = np.log1p(x[:, hit].sum(1) / 1e-4)
    a[present] = x
    np.savez(TMP / (site + ".npz"), pid=data[PID].to_numpy(np.int64), ab=a,
             taxa=np.asarray(taxa, dtype=str))
    print(site, a.shape, "replayed", len(disc), "usable", int(present.sum()), flush=True)
    return z


def macros(people):
    day = pd.read_parquet(TMP / "days.parquet")
    fields = ["calories_kcal_clean", "carbohydrate_g_clean", "protein_g_clean",
              "lipid_g_clean", "sodium_mg_clean", "alcohol_g_clean"]
    keys = [PID, "date"]
    ix = pd.MultiIndex.from_frame(day[keys])
    blocks = []
    path = shared("food_events_clean")
    for batch in pq.ParquetFile(path, pre_buffer=False).iter_batches(
            batch_size=65536, columns=DAY + ["qc_primary_eligible"] + fields, use_threads=False):
        e = baseline(batch.to_pandas(ignore_metadata=True))
        e["date"] = date(e.date)
        e = e.loc[e.qc_primary_eligible & pd.MultiIndex.from_frame(e[keys]).isin(ix)]
        if e.empty:
            continue
        agg = e.groupby(keys, sort=False)[fields].agg(["sum", "count"])
        agg.columns = ["_".join(t) for t in agg.columns]
        agg["event_n"] = e.groupby(keys, sort=False).size()
        blocks.append(agg)
    sums = pd.concat(blocks).groupby(level=keys).sum().reset_index()
    day = day.merge(sums, on=keys, how="left", validate="one_to_one")
    ok = np.isclose(day.energy_kcal, day.calories_kcal_clean_sum, rtol=.005, atol=.1)
    print("event energy match", int(ok.sum()), len(day), flush=True)
    check(ok.mean() > .85, "event energy reconciliation")
    names = ["carb", "protein", "fat", "sodium", "alcohol"]
    for f, name, multiple in zip(fields[1:], names, [400, 400, 900, 1000, 700], strict=True):
        good = ok & day[f + "_count"].eq(day.event_n) & day[f + "_sum"].ge(0)
        day[name] = multiple * day[f + "_sum"].where(good) / day.energy_kcal
    p = day.groupby(PID)[names]
    values = p.mean().where(p.count().ge(3))
    values["carb_days"] = p.count().carb
    return values.reset_index()


def main():
    start = time.monotonic()
    TMP.mkdir(exist_ok=True, parents=True)
    data, disc = members()
    print("W20 and outside", data.groupby(ROLE).size().to_dict(), flush=True)
    with ThreadPoolExecutor(3) as ex:
        food = ex.submit(diets, data, disc)
        reg = samples(data)
        matrices = [ex.submit(profiles, s, data, disc, reg) for s in ["gut", "oral"]]
        inputs = food.result()
        nut = ex.submit(macros, data)
        pieces = [inputs, *(j.result() for j in matrices), nut.result()]
    for p in pieces:
        data = data.merge(p, on=PID, how="left", validate="one_to_one")
    data["eligible"] = data.eligible.eq(True) & data.age_calendar_years.notna() & data.sex_code.isin([0, 1])
    for site in ["gut", "oral"]:
        data[site + "_lag"] = (data[site + "_date"] - data["last"]).dt.days
    check(np.array_equal(data[PID].iloc[:len(disc)], disc[PID]), "alignment")
    print(data.loc[data.eligible].groupby(ROLE).agg(
        n=(PID, "size"), families=(FAM, "nunique"), gut=("gut_shannon", "count"),
        oral=("oral_shannon", "count"), carb=("carb", "count")).to_string(), flush=True)
    data.to_parquet(TMP / INDEX, index=False)
    write(TMP / "receipt.json", dict(
        sha256={p.name: sha(p) for p in TMP.iterdir() if p.suffix in [".parquet", ".npz"]},
        code={n: sha(STUDY / n) for n in ["inventory.py", "features.py"]},
        roster=sha(D / "roles_v2_full_TRE_ONLY.parquet"), food=sha(FOOD), seconds=time.monotonic()-start))
    print("FEATURES COMPLETE", int(time.monotonic() - start), flush=True)


def load(name=INDEX):
    path = TMP / name
    lock = json.loads((TMP / "receipt.json").read_bytes())
    check(lock["sha256"][name] == sha(path), "input cache checksum")
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    return np.load(path, allow_pickle=False)


if __name__ == "__main__":
    main()
