"""Check frozen HPP meal context estimates on the separate W20 reserved families."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONTEXT = HERE.parent/"hpp_meal_context_exploration_20261206"
REFERENCE = HERE.parent/"hpp_meal_reference_refinement_20261206"
sys.path[:0] = [str(CONTEXT), str(REFERENCE)]
import refine_reference as ref
from audit_shift import digest, original, write_json
from context_model import INCUMBENT, fit
from prepare_reserved import IDENTITY, PID, FAMILY, index_for, labels, read_config

Y = "net_mean"
NAMES = (INCUMBENT, "same_day", "combined")
DRAW = 5000
MIN_STRATUM_FAMILIES = 100
SOURCE_SHA = {
    CONTEXT/"context_model.py": "66f233ce5b0b16f7e985f53afcb6926290f7534479e2cd94da916268711a7839",
    REFERENCE/"refine_reference.py": "73b569c0fcdf93344f4a0e6b6255b8ce5862c6207e798d6e73c13aaad444e39e",
}
SUBGROUPS = ["same_day_available", "same_day_unavailable", "libre_pro_iq", "family_started_later"]


def check_code():
    if any(digest(path) != expected for path, expected in SOURCE_SHA.items()):
        raise ValueError("The previously explored model code changed")


def freeze(args):
    check_code()
    if args.discovery_context is None or args.archived is None:
        raise ValueError("Provide the original discovery context and archived frozen validation predictions")
    receipt = json.loads((args.features/"features_receipt.json").read_bytes())
    feature = args.features/"reserved_features_TRE_ONLY.parquet"
    if (receipt["feature_sha256"] != digest(feature) or receipt["training_cache_sha256"] != digest(args.cache)
            or receipt["assembly_sha256"] != digest(HERE/"prepare_reserved.py")
            or receipt["reserve_postmeal_magnitudes_used"]):
        raise ValueError("Premeal-only reserved dataset receipt changed")
    reserved = pd.read_parquet(feature)
    if Y in reserved or len(reserved) != receipt["meals"] or reserved.duplicated(IDENTITY).any():
        raise ValueError("Reserved predictors contain labels or differ from their locked cohort")
    d, early, old_late = ref.load_inputs(args.cache)
    prior_lock = json.loads((args.archived/"freeze.json").read_bytes())
    discovery_context_file = args.discovery_context/"context_TRE_ONLY.parquet"
    if (digest(discovery_context_file) != prior_lock["context_receipt"]["context_sha256"]
            or digest(args.cache) != prior_lock["cache_sha256"]):
        raise ValueError("Archived discovery features or their training labels changed")
    context = pd.read_parquet(discovery_context_file)
    pd.testing.assert_frame_equal(d[["meal_row", PID]], context[["meal_row", PID]])
    d = pd.concat([d, context.drop(columns=["meal_row", PID])], axis=1)
    if set(reserved[PID]) & set(d[PID]) or set(reserved[FAMILY]) & set(d[FAMILY]):
        raise ValueError("At least one reserved household or person overlapped the whole discovery cohort")
    if set(reserved.columns) & set(original.TAXA):
        raise ValueError("This frozen primary comparison is on meal-context baselines")
    joined = pd.concat([d, reserved], ignore_index=True, sort=False)
    training = np.r_[early, np.zeros(len(reserved), bool)]
    pred = ~training
    if not joined.loc[pred, Y].isna().all():
        raise ValueError("Any unread holdout targets must remain empty during fit")
    estimates, _, info = fit(joined, training, pred, extras=False)
    past = args.archived/"predictions_TRE_ONLY.parquet"
    if digest(past) != prior_lock["prediction_sha256"]:
        raise ValueError("Previously frozen temporal predictions changed")
    old = pd.read_parquet(past)
    pd.testing.assert_frame_equal(d.loc[old_late, ref.ID].reset_index(drop=True), old[ref.ID])
    for name in NAMES:
        np.testing.assert_allclose(estimates[name][:len(old)], old[name+"__base"], rtol=0, atol=1e-8)
    result = reserved[IDENTITY].copy()
    for name in NAMES:
        result[name] = estimates[name][len(old):]
    result["same_day_available"] = info[len(old):, 0].astype(bool)
    if not np.isfinite(result[list(NAMES)].to_numpy(float)).all():
        raise ValueError("Incomplete frozen reserved predictions")
    path = args.work/"predictions_TRE_ONLY.parquet"
    result.to_parquet(path, index=False)
    write_json(args.work/"prediction_lock.json", {
        "features_sha256":digest(feature), "feature_receipt_sha256":digest(args.features/"features_receipt.json"),
        "predictions_sha256":digest(path), "run_sha256":digest(Path(__file__)), "cache_sha256":digest(args.cache),
        "compared_models":list(NAMES), "fit_people":int(joined.loc[training, PID].nunique()),
        "fit_families":int(joined.loc[training, FAMILY].nunique()),
        "source_reference_replay_meals":len(old), "held_meals":len(result),
        "held_people":int(result[PID].nunique()), "held_families":int(result[FAMILY].nunique()),
        "earlier_same_day_meal_share":float(result.same_day_available.mean()),
        "original_late_labels_read":False, "reserved_labels_read":False,
        "positive_rule":"Overall, cohort-centered and within-person paired R2 gains lower 95% bounds > 0, and lower MAE point estimate",
        "subgroup_minimum_families":MIN_STRATUM_FAMILIES, "subgroups":SUBGROUPS,
    })
    print("W20_MEAL_PREDICTIONS_FROZEN", len(result), result[PID].nunique(), result[FAMILY].nunique(), flush=True)


def metrics(d, y, x, *, draws=DRAW):
    w = ref.weight(d)
    _, household = np.unique(d[FAMILY].astype(str), return_inverse=True)
    n = int(household.max())+1
    center = y-np.average(y, weights=w)
    tss = w@center**2
    error = y[:, None]-x
    within_y = original.centered(y[:, None], d[PID])[:, 0]
    within_error = original.centered(error, d[PID])

    def household_sum(values):
        return np.column_stack([np.bincount(household, weights=w*c) for c in values.T])

    count = np.random.default_rng(2026120615).multinomial(n, np.full(n, 1/n), size=draws)
    group_inputs = household_sum(np.column_stack([np.ones(len(y)), center, center**2, within_y**2]))
    stats = count@group_inputs
    boot_tss = stats[:, 2]-stats[:, 1]**2/stats[:, 0]
    model_inputs = household_sum(np.column_stack([error**2, error, within_error**2, np.abs(error)]))
    boot_sq, boot_error, boot_within, boot_mae = np.split(count@model_inputs, 4, axis=1)
    boot_centered = boot_sq-boot_error**2/stats[:, 0, None]
    mse = w@error**2
    mean_error = w@error/w.sum()
    adjusted = mse-w.sum()*mean_error**2
    within_ss = w@within_error**2
    mae = (w@abs(error))/w.sum()

    def summaries(i):
        def interval(point, distribution):
            return dict(point=float(point), ci95=np.quantile(distribution, [.025, .975]).tolist())

        return dict(
            delta_r2_pp=interval(100*(mse[0]-mse[i])/tss,
                                 100*(boot_sq[:, 0]-boot_sq[:, i])/boot_tss),
            cohort_centered_delta_pp=interval(100*(adjusted[0]-adjusted[i])/tss,
                                              100*(boot_centered[:, 0]-boot_centered[:, i])/boot_tss),
            within_person_delta_pp=interval(100*(within_ss[0]-within_ss[i])/(w@within_y**2),
                                            100*(boot_within[:, 0]-boot_within[:, i])/stats[:, 3]),
            mae_improvement_mgdl=interval(mae[0]-mae[i], (boot_mae[:, 0]-boot_mae[:, i])/stats[:, 0]),
        )

    return dict(people=int(d[PID].nunique()), families=n, meals=len(d),
                r2=dict(zip(NAMES, (1-mse/tss).tolist())),
                mean_error_mgdl=dict(zip(NAMES, mean_error.tolist())), mae_mgdl=dict(zip(NAMES, mae.tolist())),
                versus_reference={name:summaries(i) for i, name in enumerate(NAMES) if i})


def score(args):
    check_code()
    lock = json.loads((args.work/"prediction_lock.json").read_bytes())
    receipt_path = args.features/"features_receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    private = args.work/"predictions_TRE_ONLY.parquet"
    feature = args.features/"reserved_features_TRE_ONLY.parquet"
    for key, f in (("predictions_sha256", private), ("features_sha256", feature),
                   ("feature_receipt_sha256", receipt_path), ("run_sha256", Path(__file__)), ("cache_sha256", args.cache)):
        if lock[key] != digest(f):
            raise ValueError(f"Model or cohort changed after outcome lock: {key}")
    from prepare_reserved import REFERENCE as MEAL_REFERENCE
    for key, f in (("meal_code_sha256", MEAL_REFERENCE/"hppmeal/cgm.py"),
                   ("meal_config_sha256", MEAL_REFERENCE/"config/default.json"),
                   ("assembly_sha256", HERE/"prepare_reserved.py")):
        if receipt[key] != digest(f):
            raise ValueError(f"Window definition changed after prediction freeze: {key}")
    if args.dataset is None:
        raise ValueError("Reserved outcome source is required after predictions freeze")
    d = pd.read_parquet(feature)
    p = pd.read_parquet(private)
    pd.testing.assert_frame_equal(d[IDENTITY], p[IDENTITY])
    cfg, cgm = read_config()
    refs = dict(tuple(index_for(args.dataset, d[PID].unique()).groupby(PID)))
    jobs = ((pid, refs[pid], group) for pid, group in d.groupby(PID))
    outcome = np.empty(len(d))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, values in enumerate(pool.map(partial(labels, dataset=args.dataset, config=cfg, cgm=cgm), jobs), 1):
            outcome[values.index] = values.to_numpy()
            if i%250 == 0:
                print("W20_MEAL_LABEL_REPLAY", i, flush=True)
    estimate = p[list(NAMES)].to_numpy(float)
    primary = metrics(d, outcome, estimate)
    component = primary["versus_reference"]["combined"]
    passes = (all(component[k]["ci95"][0] > 0 for k in
                  ("delta_r2_pp", "cohort_centered_delta_pp", "within_person_delta_pp"))
              and component["mae_improvement_mgdl"]["point"] > 0)
    support = p.same_day_available.to_numpy(bool)
    strata = dict(same_day_available=support, same_day_unavailable=~support,
                  libre_pro_iq=d.device.eq("abbott_freestyle_libre_pro_iq").fillna(False).to_numpy(bool),
                  family_started_later=d.groupby(FAMILY).day.transform("min").ge(pd.Timestamp("2021-11-19")).to_numpy(bool))
    subgroup = {}
    for name, mask in strata.items():
        n = d.loc[mask, FAMILY].nunique()
        subgroup[name] = (metrics(d.loc[mask], outcome[mask], estimate[mask], draws=2000)
                          if n >= MIN_STRATUM_FAMILIES else dict(families=int(n), too_small=True))
    write_json(args.output, dict(prediction_lock=lock, assembly=receipt, primary=primary, subgroup=subgroup,
                                 passes_prespecified_rule=bool(passes), household_bootstrap_draws=DRAW))
    print("W20_MEAL_STRICT_SCORE_COMPLETE", len(d), d[PID].nunique(), d[FAMILY].nunique(), bool(passes), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    for key in ("features", "cache", "work"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("discovery-context", "archived", "dataset", "output"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Keep predictions in a private TRE directory outside the study")
    if args.stage == "freeze":
        args.work.mkdir(mode=0o700, parents=True, exist_ok=False)
        freeze(args)
    else:
        if args.output is None or args.output.exists():
            parser.error("Choose a new aggregate result file")
        score(args)


if __name__ == "__main__":
    main()
