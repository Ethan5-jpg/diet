"""Fit historical-meal calibration in early families and score frozen late predictions."""

import argparse
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from audit_shift import MEALS, PID, Y_PRE, digest, original, split_cache, write_json

Y = "net_mean"
HISTORY_N = 3
METHODS = ("original", "prior_meal_reference", "omit_absolute")
ID = ["meal_row", PID, "split_unit_id"]
COLS = original.HOST + original.MEAL + original.TAXA + [Y_PRE, "pre_slope_per_min"]
PRIMARY = "prior_meal_reference"
INTERACTION = "fiber_minus_stool_main"


def premeal_history(d):
    reference = np.full(len(d), np.nan)
    for _, meals in d.groupby(PID):
        past = []
        for _, day in meals.sort_values("day", kind="stable").groupby("day", sort=False):
            if len(past) >= HISTORY_N:
                reference[day.index.to_numpy()] = np.median(past)
            past.extend(day[Y_PRE].tolist())
    return reference


def predictions(d, train, test, approach):
    cols = original.HOST + original.MEAL + ["pre_slope_per_min"]
    if approach == PRIMARY:
        cols += ["relative_premeal", "history_available"]
    y = d[Y].to_numpy(float)
    base, missing = original.design(d, cols, train)
    fiber = base[:, cols.index("fiber_density")]
    squares = base[:, [cols.index(c) for c in ("carb", "fiber_density")]]**2
    design = np.column_stack([np.ones(len(d)), base, squares, missing])
    gut, _ = original.design(d, original.TAXA, train)
    weights = (1/d.groupby(PID)[PID].transform("size")).to_numpy(float)
    w = np.sqrt(weights/weights[train].sum())
    coef = np.linalg.lstsq(design[train]*w[train, None], y[train]*w[train], rcond=None)[0]
    main = design@coef
    static, static_missing = original.design(d, original.HOST, train)
    host = np.column_stack([np.ones(len(d)), static, static_missing])
    add_stool = original.correction(y-main, gut, host, train, w)
    protected = np.column_stack([design, gut])
    add_fiber = original.correction(y-main-add_stool, gut*fiber[:, None], protected, train, w)
    return np.column_stack([main[test], (main+add_stool)[test], (main+add_stool+add_fiber)[test]])


def predict(cache, work):
    d, early, late = split_cache(cache, COLS)
    d = d.assign(meal_row=np.arange(len(d))).loc[early | late].reset_index(drop=True)
    train, test = early[early | late], late[early | late]
    matching = [PID, "day", "hour_sin", "hour_cos"]
    training = pd.read_parquet(cache, columns=matching+[Y],
                               filters=[(PID, "in", d.loc[train, PID].unique().tolist())])
    pd.testing.assert_frame_equal(training[matching].reset_index(drop=True), d.loc[train, matching].reset_index(drop=True))
    d.loc[train, Y] = training[Y].to_numpy(float)
    if not d.loc[test, Y].isna().all() or not np.isfinite(d.loc[train, Y]).all():
        raise ValueError("Training target projection failed or contained late-family outcomes")
    reference = premeal_history(d)
    d["history_available"] = np.isfinite(reference).astype(float)
    d["relative_premeal"] = np.where(np.isfinite(reference), d[Y_PRE]-reference, 0.)
    frozen = d.loc[test, ID].reset_index(drop=True)
    arrays = [original.predict(d, "postmeal", train, test),
              predictions(d, train, test, PRIMARY), predictions(d, train, test, "omit_absolute")]
    if not all(a.shape == (16899, 3) and np.isfinite(a).all() for a in arrays):
        raise ValueError("A model did not predict every historically held-out meal")
    for name, a in zip(METHODS, arrays):
        frozen[[name+"_"+k for k in original.METHODS]] = a
    path = work / "late_predictions_TRE_ONLY.parquet"
    frozen.to_parquet(path, index=False)
    write_json(work/"prediction_lock.json", dict(
        cache_sha256=digest(cache), code_sha256=digest(Path(__file__)),
        shared_code_sha256=digest(Path(__file__).with_name("audit_shift.py")), prediction_sha256=digest(path),
        train_people=int(d.loc[train, PID].nunique()), train_families=int(d.loc[train, "split_unit_id"].nunique()),
        train_meals=int(train.sum()), held_people=int(frozen[PID].nunique()), held_families=int(frozen.split_unit_id.nunique()),
        held_meals=len(frozen), history_minimum_prior_date_meals=HISTORY_N,
        train_history_meal_fraction=float(d.loc[train, "history_available"].mean()),
        held_history_meal_fraction=float(d.loc[test, "history_available"].mean()),
        held_meal_outcomes_read_before_freeze=False, fixed_recipes=list(METHODS),
    ))
    print("MEAL_CALIBRATION_PREDICTIONS_LOCKED", len(frozen), flush=True)


def paired_change(d, y, old, new):
    _, household = np.unique(d.split_unit_id.astype(str), return_inverse=True)
    wt = (1/d.groupby(PID)[PID].transform("size")).to_numpy(float)
    error_old, error_new = (y[:, None]-old)**2, (y[:, None]-new)**2
    interaction_change = (error_new[:, 1]-error_new[:, 2]) - (error_old[:, 1]-error_old[:, 2])
    contrasts = np.column_stack([error_old[:, 0]-error_new[:, 0], interaction_change])
    sum_by_household = np.column_stack([np.bincount(household, weights=wt*c) for c in contrasts.T])
    center = y - np.average(y, weights=wt)
    sums = np.column_stack([np.bincount(household, weights=wt*v) for v in (np.ones(len(y)), center, center**2)])
    n = len(sums)
    count = np.random.default_rng(2026120613).multinomial(n, np.full(n, 1/n), size=2000)
    draws = count @ sums
    denom = draws[:, 2]-draws[:, 1]**2/draws[:, 0]
    boot = 100*(count@sum_by_household)/denom[:, None]
    point = 100*np.sum(sum_by_household, axis=0)/sums[:, 2].sum()
    return {name: dict(pp=float(p), ci95_pp=ci.tolist())
            for name, p, ci in zip(("baseline_vs_original", "change_in_fiber_increment"),
                                   point, np.quantile(boot, [.025, .975], axis=0).T)}


def score(cache, work, output):
    lock = json.loads((work/"prediction_lock.json").read_bytes())
    path = work/"late_predictions_TRE_ONLY.parquet"
    for field, f in (("prediction_sha256", path), ("cache_sha256", cache), ("code_sha256", Path(__file__)),
                     ("shared_code_sha256", Path(__file__).with_name("audit_shift.py"))):
        if lock[field] != digest(f):
            raise ValueError(f"Frozen analysis changed: {field}")
    d, _, late = split_cache(cache, [Y])
    held = d.assign(meal_row=np.arange(len(d))).loc[late].reset_index(drop=True)
    frozen = pd.read_parquet(path)
    pd.testing.assert_frame_equal(held[ID], frozen[ID])
    y = held[Y].to_numpy(float)
    y_within = original.centered(y[:, None], held[PID])[:, 0]
    reference = frozen[[METHODS[0]+"_"+k for k in original.METHODS]].to_numpy(float)
    weight = 1/held.groupby(PID)[PID].transform("size")
    results = {}
    for name in METHODS:
        a = frozen[[name+"_"+k for k in original.METHODS]].to_numpy(float)
        results[name] = dict(
            meal_level=original.measure(held, a, y),
            within_person=original.measure(held, original.centered(a, held[PID]), y_within),
            observed_mean_mgdl=float(np.average(y, weights=weight)),
            baseline_mean_mgdl=float(np.average(a[:, 0], weights=weight)),
            baseline_bias_mgdl=float(np.average(y-a[:, 0], weights=weight)),
        )
        if name != METHODS[0]:
            results[name]["paired_change_from_original"] = paired_change(held, y, reference, a)
    archived = json.loads((MEALS/"meal_comparison_aggregate.json").read_bytes())[
        "comparisons"]["later_calendar"]["outcomes"]["postmeal"]
    for scope in ("meal_level", "within_person"):
        before = archived[scope]["delta_r2_pp"]
        after = results["original"][scope]["delta_r2_pp"]
        for key, original_value in before.items():
            np.testing.assert_allclose(original_value["point"], after[key]["point"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(original_value["ci"], after[key]["ci"], atol=1e-8, rtol=0)
    write_json(output, dict(lock=lock, primary=PRIMARY, outcome="net_mean", results=results))
    print("MEAL_CALIBRATION_SCORE_COMPLETE", len(held), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict", "score"])
    for key in ("cache", "work"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Keep household rows in a private TRE work path")
    if args.stage == "predict":
        args.work.mkdir(mode=0o700, parents=True, exist_ok=False)
        predict(args.cache, args.work)
    else:
        if args.output is None or args.output.exists():
            parser.error("Use a new path for aggregate output")
        score(args.cache, args.work, args.output)


if __name__ == "__main__":
    main()
