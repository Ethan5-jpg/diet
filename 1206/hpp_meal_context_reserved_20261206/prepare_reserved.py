"""Assemble prespecified W20 household meal predictors before calculating reserved outcomes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/x) for x in ("hpp_meal_partition_20261206", "hpp_meal_baseline_calibration_20261206",
                                             "hpp_meal_context_exploration_20261206")]
import prepare_meals as old
from audit_shift import digest, write_json
from diet_context import nutrients_before, COLUMNS

PID = "participant_id"
FAMILY = "split_unit_id"
KEY = old.KEY
IDENTITY = [PID, FAMILY, "start_utc", "connection_id"]
# Existing reference kept beside the original meal protocol in the TRE.
REFERENCE = HERE.parent/"hpp_meal_partition_20261206/reference"
LOCK = "locked_W13_independent_full_source_verification_passed"


def project(path, cols, people=None):
    filters = [(k, "=", val) for k, val in old.STAGE.items()]
    if people is not None:
        filters.append((PID, "in", list(map(int, people))))
    return pq.read_table(path, columns=cols, filters=filters).to_pandas(ignore_metadata=True)


def select_people(project_root, discovery_file):
    pointer = project_root/"config/w20_simplified_20261101_v2/active_execution.json"
    path = project_root/"collaborator_handoff_20261102_v1/inputs/discovery_v2/roles_v2_full_TRE_ONLY.parquet"
    role_hash = digest(path)
    if role_hash != json.loads(pointer.read_bytes())["roles_sha256"]:
        raise ValueError("Registered W20 role roster fingerprint does not match")
    roles = pd.read_parquet(path, columns=KEY+[FAMILY, "final_role"])
    if (roles.isna().any().any() or not roles[PID].is_unique or not roles.cohort.eq("10k").all()
            or not roles.research_stage.eq("00_00_visit").all()
            or roles.groupby(FAMILY).final_role.nunique().max() != 1
            or roles.final_role.value_counts().to_dict() != {"discovery":4427, "confirmation_reserved":1878}):
        raise ValueError("Unexpected source roster size, visit or role assignments")
    discovery = pd.read_parquet(discovery_file, columns=[PID, FAMILY, "final_role"]).drop_duplicates()
    check = roles[[PID, FAMILY, "final_role"]].merge(
        discovery, on=[PID, FAMILY, "final_role"], how="right", indicator=True, validate="one_to_one",
    )
    if not (check["_merge"].eq("both").all() and discovery.final_role.eq("discovery").all()):
        raise ValueError("Archived model meal cohort is not entirely W20 discovery")
    reserved = roles.loc[roles.final_role.eq("confirmation_reserved")].copy()
    if set(reserved[FAMILY]) & set(discovery[FAMILY]) or set(reserved[PID]) & set(discovery[PID]):
        raise ValueError("Reserved family or participant overlap with any previous discovery meal row")
    shared = project_root/"analysis/shared"
    samples = project(shared/"sample_registry_TRE_ONLY.parquet", KEY+["site", "sample_id", "sample_lock_status"],
                      reserved[PID])
    if (samples.duplicated(KEY+["site"]).any() or not samples.sample_id.is_unique
            or samples.sample_id.isna().any() or not samples.sample_lock_status.eq(LOCK).all()
            or set(samples.site) != {"oral", "gut"}
            or not samples.groupby(PID).site.nunique().reindex(reserved[PID]).eq(2).all()):
        raise ValueError("Reserved roster lacks same-visit dual-site W13 sample lock")
    host = project(shared/"covariate_registry_TRE_ONLY.parquet",
                   KEY+["age_calendar_years", "sex_code"], reserved[PID])
    reserved = reserved.merge(host, on=KEY, how="left", validate="one_to_one")
    people = reserved.set_index(PID, verify_integrity=True)
    return people, dict(role_sha256=role_hash, roster_people=len(people), roster_families=int(people[FAMILY].nunique()),
                        dual_site_w13_people=len(people), previous_meal_people=discovery[PID].nunique(),
                        family_overlap=0, participant_overlap=0)


def read_config():
    sys.path.insert(0, str(REFERENCE))
    from hppmeal import cgm
    config = json.loads((REFERENCE/"config/default.json").read_bytes())
    if any(config[key] != val for key, val in old.STAGE.items()):
        raise ValueError("Frozen reference meal protocol has a different visit")
    return config, cgm


def connections_for(index, dataset, cfg, cgm):
    result = {}
    for row in index.itertuples(index=False):
        path = old.checked_ref(dataset/"cgm", row.cgm_time_series)
        if not path.is_file():
            continue
        trace = old.rows(path, KEY+["connection_id", "collection_timestamp", "glucose"], scoped=False)
        selected = (trace[PID].eq(row.participant_id) & trace.connection_id.eq(row.connection_id)
                    & trace.cohort.eq(row.cohort) & trace.research_stage.eq(row.research_stage))
        trace = trace.loc[selected & trace.collection_timestamp.notna()].copy()
        if trace.empty:
            continue
        trace["t"] = old.time_seconds(trace.collection_timestamp.astype("datetime64[ns, UTC]"))
        glucose = pd.to_numeric(trace.glucose, errors="coerce")
        trace["valid"] = glucose.between(cfg["plausible_min"], cfg["plausible_max"]).astype(int)
        found, _ = cgm.prepare_connections(trace)
        if set(found) & set(result):
            raise ValueError("Repeated CGM connection file")
        result.update(found)
    return result


def masked_window(connections, start, cfg, cgm):
    # Retain finite/missing QC flags after the meal. No postmeal glucose magnitude enters the response.
    masked = {key: (t, np.where((t >= start) & np.isfinite(g), 100., g)) for key, (t, g) in connections.items()}
    sample, _ = cgm.match_meal(masked, start, cfg)
    return sample


def link(job, dataset, config, cgm):
    pid, index, events = job
    connections = connections_for(index, dataset, config["cgm"], cgm)
    kept, counts = [], Counter()
    for start, gap, values in old.episodes(events, config["meal"]):
        counts["isolated_complete_meals"] += 1
        sample = masked_window(connections, start, config["cgm"], cgm)
        if not sample["cgm_valid"]:
            counts[sample["cgm_reason"]] += 1
            continue
        stamp = pd.Timestamp(start, unit="s", tz="UTC").tz_convert(old.ZONE).tz_localize(None)
        angle = 2*np.pi*(stamp.hour+stamp.minute/60)/24
        kcal, carb, fat, protein, fiber = values
        kept.append(dict(participant_id=pid, day=stamp.normalize(), start_utc=start,
                         connection_id=sample["connection_id"], log_gap=np.log1p(gap), log_energy=np.log(kcal),
                         hour_sin=np.sin(angle), hour_cos=np.cos(angle), carb=carb, fat=fat, protein=protein,
                         fiber_density=1000*fiber/kcal, baseline_glucose=sample["baseline_glucose"],
                         pre_slope_per_min=sample["pre_slope_per_min"]))
    if len(kept)<5 or len({x["connection_id"] for x in kept})!=1 or len({x["day"] for x in kept})<3:
        counts["insufficient_or_multiple_connections_people"] += 1
        return None, counts
    frame = pd.DataFrame(kept)
    raw = events.sort_values("collection_timestamp", kind="stable")
    start, history = nutrients_before(raw, frame)
    np.testing.assert_allclose(start, frame.start_utc, atol=.001, rtol=0)
    frame[COLUMNS] = history
    return frame, counts


def index_for(dataset, people):
    index = project(dataset/"cgm/cgm.parquet", KEY+["connection_id", "cgm_time_series"], people)
    return index.dropna(subset=["connection_id", "cgm_time_series"]).drop_duplicates()


def features(args):
    cfg, cgm = read_config()
    people, audit = select_people(args.project, args.cache)
    print("MEAL_RESERVED_ROSTER_VERIFIED", audit["roster_people"], audit["roster_families"], flush=True)
    index = index_for(args.dataset, people.index)
    food_cols = KEY+["collection_timestamp", "food_id", "weight_g"]+old.NUTRIENTS
    all_food = project(args.dataset/"diet_logging/diet_logging_events.parquet", food_cols, people.index).drop_duplicates(food_cols)
    refs = dict(tuple(index.groupby(PID)))
    jobs = ((pid, refs[pid], group.loc[group.collection_timestamp.notna()])
            for pid, group in all_food.groupby(PID, sort=True) if pid in refs)
    status, parts = Counter(), []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (frame, counts) in enumerate(pool.map(partial(link, dataset=args.dataset, config=cfg, cgm=cgm), jobs), 1):
            if frame is not None:
                parts.append(frame)
            status.update(counts)
            if i%250 == 0:
                print("MEAL_RESERVED_BUILD", i, len(parts), flush=True)
    if not parts:
        raise ValueError("No prespecified W20 reserved participant has supported meals")
    frame = pd.concat(parts, ignore_index=True).join(people[[FAMILY, "age_calendar_years", "sex_code"]],
                                                    on=PID, validate="many_to_one")
    clinical = old.read_clinical(old.load_clinical(args.dataset), frame.groupby(PID).day.min(), audit)
    frame = frame.join(clinical, on=PID, validate="many_to_one")
    device = project(args.project/"data_qc/cgm_point_connection_QC.parquet",
                     KEY+["connection_id", "device"], frame[PID].unique())
    device["connection_id"] = device.connection_id.astype(str)
    unique = device[[PID, "connection_id", "device"]].drop_duplicates()
    unique = unique.loc[~unique.duplicated([PID, "connection_id"], keep=False)]
    frame = frame.merge(unique, on=[PID, "connection_id"], how="left", validate="many_to_one")
    if frame.duplicated(IDENTITY).any() or "net_mean" in frame:
        raise ValueError("Reserved predictors contain duplicate meal keys or an outcome")
    path = args.work/"reserved_features_TRE_ONLY.parquet"
    frame.to_parquet(path, index=False)
    audit.update(
        eligible_people=int(frame[PID].nunique()), eligible_families=int(frame[FAMILY].nunique()), meals=len(frame),
        known_device_people=int(frame.loc[frame.device.notna(), PID].nunique()), meal_qc=dict(status),
        feature_sha256=digest(path), meal_code_sha256=digest(REFERENCE/"hppmeal/cgm.py"),
        meal_config_sha256=digest(REFERENCE/"config/default.json"), assembly_sha256=digest(Path(__file__)),
        training_cache_sha256=digest(args.cache), reserve_postmeal_magnitudes_used=False,
    )
    write_json(args.work/"features_receipt.json", audit)
    print("MEAL_RESERVED_FEATURES_LOCKED", audit["eligible_people"], audit["eligible_families"], audit["meals"], flush=True)


def labels(job, dataset, config, cgm):
    _, index, meals = job
    traces = connections_for(index, dataset, config["cgm"], cgm)
    y = np.empty(len(meals))
    for i, row in enumerate(meals.itertuples(index=False)):
        sample, _ = cgm.match_meal(traces, row.start_utc, config["cgm"])
        if not sample["cgm_valid"] or sample["connection_id"] != row.connection_id:
            raise ValueError("A frozen meal failed to replay the original target window")
        np.testing.assert_allclose(
            [sample["baseline_glucose"], sample["pre_slope_per_min"]],
            [row.baseline_glucose, row.pre_slope_per_min], atol=1e-10, rtol=0,
        )
        y[i] = sample["iauc_net_0_120"]/120
    if not np.isfinite(y).all():
        raise ValueError("Frozen labels are not all finite")
    return pd.Series(y, index=meals.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "dataset", "cache", "work"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Write private rows only outside the shared study directory")
    args.work.mkdir(mode=0o700, parents=True, exist_ok=False)
    features(args)


if __name__ == "__main__":
    main()
