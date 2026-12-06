"""Verify W13 visits and encode two microbiome sites with early-family data only."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from prepare_reserved import KEY, LOCK, PID, project
from prepare_meals import TAXA as ORIGINAL_TAXA, ZONE

SITES = ("oral", "gut")
NPC = 5
W20 = "w20_simplified_20261101_v2"
FOUR = tuple(ORIGINAL_TAXA.values())


def verify_and_load(root, people, digest):
    shared = root/"analysis/shared"
    registry_path = shared/"sample_registry_TRE_ONLY.parquet"
    columns = KEY+["site", "sample_id", "sample_lock_status", "abundance_calendar_date",
                   "linked_index_calendar_date", "date_conflict_between_linked_sources"]
    lock = project(registry_path, columns, people[PID])
    if (lock.duplicated(KEY+["site"]).any() or not lock.sample_id.is_unique
            or lock.sample_id.isna().any() or set(lock.site) != set(SITES)
            or not lock.sample_lock_status.eq(LOCK).all()
            or not lock.groupby(PID).site.nunique().reindex(people[PID]).eq(2).all()):
        raise ValueError("Expected exactly one W13 locked oral and gut sample per visit")
    earlier = lock.abundance_calendar_date.fillna(lock.linked_index_calendar_date)
    lock["sample_day"] = pd.to_datetime(earlier, errors="raise").dt.normalize().where(
        ~lock.date_conflict_between_linked_sources.fillna(False).astype(bool)
    )
    matrices, taxa, fingerprints = {}, {}, {}
    for site, receipt_id in (("oral", "004.json"), ("gut", "005.json")):
        path = shared/f"{site}_selected_abundance_TRE_ONLY.parquet"
        receipt = json.loads((root/f"data_qc/{W20}/access_receipts/{receipt_id}").read_bytes())
        fingerprint = digest(path)
        if fingerprint != receipt["source_sha256"]:
            raise ValueError(f"W20 {site} abundance file fingerprint changed")
        names = json.loads((root/f"data_qc/{W20}/{site}_taxa.json").read_bytes())
        data = project(path, KEY+["site", "sample_id"]+names, people[PID])
        expected = lock.loc[lock.site.eq(site), KEY+["sample_id"]]
        matched = data[KEY+["sample_id"]].merge(expected, on=KEY+["sample_id"], how="outer",
                                                indicator=True, validate="one_to_one")
        if not (data.site.eq(site).all() and matched["_merge"].eq("both").all()):
            raise ValueError(f"W13 registry and locked {site} sample rows disagree")
        aligned = people[KEY].merge(data[KEY+names], on=KEY, how="left", validate="one_to_one")
        matrices[site] = aligned[names].to_numpy(float)
        taxa[site] = names
        fingerprints[site] = fingerprint
    fingerprints["sample_registry"] = digest(registry_path)
    return matrices, taxa, lock, fingerprints


def pc_scores(z, training):
    mean = z[training].mean(axis=0)
    fit = z[training]-mean
    # Match the existing HPP PCA normalization, leaving the fitted center and axes fixed for W20.
    _, axes = eigh(fit.T@fit, subset_by_index=[z.shape[1]-NPC, z.shape[1]-1], driver="evr")
    axes = axes[:, ::-1]
    anchor = np.argmax(abs(axes), axis=0)
    axes = axes*np.where(axes[anchor, np.arange(NPC)] >= 0, 1., -1.)
    pc = (z-mean)@axes
    scale = pc[training].std(axis=0)
    if (scale < 1e-10).any():
        raise ValueError("Not enough supported training dimensions for five components")
    return pc/scale


def encoders(root, people, training, matrices, taxa):
    preprocess = root/"scripts/preprocessing_20261030_v1"
    sys.path.insert(0, str(preprocess))
    from preprocessing_v1_20261030 import MicrobiomeCLR

    out = {}
    audit = {}
    for site in SITES:
        clf = MicrobiomeCLR().fit(matrices[site][training], taxa[site],
                                  people.loc[training, PID].tolist(), site=site)
        transformed = clf.transform(matrices[site], taxa[site], site=site)
        if not transformed["supported"].all() or len(transformed["feature_names"]) < NPC:
            raise ValueError(f"Registered {site} profile has insufficient coverage of early-training taxa")
        out[site] = pc_scores(transformed["values"], training)
        audit[site] = dict(clr_species=len(transformed["feature_names"]), pcs=NPC)
    leaf = [name.rsplit("|", 1)[-1].removeprefix("s__") for name in taxa["gut"]]
    if any(leaf.count(name) != 1 for name in FOUR):
        raise ValueError("The four historical gut taxa do not map uniquely to W13")
    full = matrices["gut"]
    relative = full/full.sum(axis=1, keepdims=True)
    logs = np.log(relative+1e-6)
    four = logs[:, [leaf.index(name) for name in FOUR]]-logs.mean(axis=1, keepdims=True)
    centered = four-four[training].mean(axis=0)
    scale = centered[training].std(axis=0)
    if (scale <= 1e-10).any():
        raise ValueError("A historical gut taxon did not vary in early families")
    out["four_raw_clr"] = four
    out["four_gut"] = centered/scale
    return out, audit


def timing(root, meals, lock):
    visits = meals[[PID, "connection_id"]].drop_duplicates()
    if not visits[PID].is_unique:
        raise ValueError("One predeclared selected meal trace is required per person")
    cg = project(root/"data_qc/cgm_point_connection_QC.parquet", KEY+["connection_id", "first_observed"], visits[PID])
    cg["connection_id"] = cg.connection_id.astype(str)
    times = cg[[PID, "connection_id", "first_observed"]].drop_duplicates()
    times = visits.merge(times, on=[PID, "connection_id"], how="left", validate="one_to_one")
    times["trace_start"] = pd.to_datetime(times.first_observed, utc=True).dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    samples = lock.pivot(index=PID, columns="site", values="sample_day").reset_index()
    joined = times[[PID, "trace_start"]].merge(samples, on=PID, validate="one_to_one")
    oral = joined.oral.lt(joined.trace_start)
    gut = joined.gut.lt(joined.trace_start)
    joined["both_before_cgm"] = oral & gut
    audit = dict(
        known_dates_both=int(joined[["trace_start", "oral", "gut"]].notna().all(axis=1).sum()),
        oral_before_cgm_people=int(oral.sum()), gut_before_cgm_people=int(gut.sum()),
        both_before_cgm_people=int(joined.both_before_cgm.sum()),
    )
    return joined[[PID, "both_before_cgm"]], audit
