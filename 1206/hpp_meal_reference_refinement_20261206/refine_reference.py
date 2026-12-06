"""Select a personal premeal reference by forward validation in early HPP families."""

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "hpp_meal_baseline_calibration_20261206"
sys.path.insert(0, str(PARENT))
import calibrate_meals as parent
from audit_shift import PID, Y_PRE, digest, original, split_cache, write_json

INCUMBENT = "all_prior_min3"
NAMES = (INCUMBENT, "recent7_min3", "short_history_shrink", "clock_adjusted", "clock_adjusted_short_history")
MINIMUM_GAIN_PP = .10
MINIMUM_POSITIVE_WINDOWS = 2
Y, ID = parent.Y, parent.ID
PARENT_SHA = "e64a5a75b7bd15e6bebcb8e6a1871d61005487285aacc9530965adb87de5820f"
AUDIT_SHA = "b7b5c87b68221ca5b81f3efdea679b4b8cc6983b4183f0b9a232662d9c068bb5"


def premeal_trend(d, training):
    # Estimate clock and interval variation using only within-person differences in training families.
    s, c = d.hour_sin.to_numpy(), d.hour_cos.to_numpy()
    gap = np.clip(d.log_gap.to_numpy(), *np.quantile(d.loc[training, "log_gap"], [.01, .99]))
    x = np.column_stack([s, c, 2*s*c, c*c-s*s, gap])
    who = d.loc[training, PID]
    a = original.centered(x[training], who)
    y = original.centered(d.loc[training, [Y_PRE]].to_numpy(), who)[:, 0]
    w = np.sqrt((1/who.groupby(who).transform("size")).to_numpy(float))
    coef = np.linalg.lstsq(a*w[:, None], y*w, rcond=None)[0]
    return x@coef


def history_features(d, training):
    measured = d[Y_PRE].to_numpy(float)
    residual = measured-premeal_trend(d, training)
    reference = np.full((len(d), 3), np.nan)
    n = np.zeros(len(d), dtype=int)
    for _, meals in d.groupby(PID, sort=False):
        raw_past, adjusted_past = [], []
        for _, day in meals.sort_values("day", kind="stable").groupby("day", sort=False):
            rows = day.index.to_numpy()
            n[rows] = len(raw_past)
            if raw_past:
                reference[rows] = [np.median(raw_past), np.median(raw_past[-7:]), np.median(adjusted_past)]
            raw_past.extend(measured[rows])
            adjusted_past.extend(residual[rows])

    def fields(values, j, minimum):
        ok = n >= minimum
        factor = np.minimum(n/3, 1.) if minimum == 1 else 1.
        return np.where(ok, factor*(values-reference[:, j]), 0.), ok.astype(float)

    return n, {
        INCUMBENT: fields(measured, 0, 3),
        "recent7_min3": fields(measured, 1, 3),
        "short_history_shrink": fields(measured, 0, 1),
        "clock_adjusted": fields(residual, 2, 3),
        "clock_adjusted_short_history": fields(residual, 2, 1),
    }


def fit_predict(d, training, test, features):
    delta, ok = features
    frame = d.assign(relative_premeal=delta, history_available=ok)
    return parent.predictions(frame, training, test, parent.PRIMARY)


def weight(d):
    return (1/d.groupby(PID)[PID].transform("size")).to_numpy(float)


def load_inputs(cache):
    if digest(PARENT/"calibrate_meals.py") != PARENT_SHA or digest(PARENT/"audit_shift.py") != AUDIT_SHA:
        raise ValueError("Previous personal-reference implementation changed")
    d, early, late = split_cache(cache, parent.COLS)
    d = d.assign(meal_row=np.arange(len(d))).loc[early | late].reset_index(drop=True)
    early, late = early[early | late], late[early | late]
    keys = [PID, "day", "hour_sin", "hour_cos"]
    early_labels = pd.read_parquet(cache, columns=keys+[Y], filters=[(PID, "in", d.loc[early, PID].unique().tolist())])
    pd.testing.assert_frame_equal(early_labels[keys].reset_index(drop=True), d.loc[early, keys].reset_index(drop=True))
    d.loc[early, Y] = early_labels[Y].to_numpy(float)
    if not d.loc[late, Y].isna().all() or not np.isfinite(d.loc[early, Y]).all():
        raise ValueError("Training-only outcome projection failed")
    return d, early, late


def select(d):
    spans = d.groupby("split_unit_id").day.agg(["min", "max"]).sort_values("min")
    starts = [spans["min"].iloc[int(len(spans)*f)] for f in (.4, .6, .8)]
    edges = starts + [spans["max"].max()+pd.Timedelta(days=1)]
    results = []
    for start, end in zip(edges, edges[1:]):
        train = d.split_unit_id.isin(spans.index[spans["max"] < start]).to_numpy()
        test = d.split_unit_id.isin(spans.index[(spans["min"] >= start) & (spans["max"] < end)]).to_numpy()
        if not train.any() or not test.any() or d.loc[train, "day"].max() >= d.loc[test, "day"].min():
            raise ValueError("No strictly forward development split")
        _, features = history_features(d, train)
        y = d.loc[test, Y].to_numpy(float)
        w = weight(d.loc[test])
        tss = w@((y-np.average(y, weights=w))**2)
        candidates = {}
        for name in NAMES:
            pred = fit_predict(d, train, test, features[name])[:, 0]
            error = y-pred
            candidates[name] = dict(r2=float(1-(w@error**2)/tss), mean_error_mgdl=float(np.average(error, weights=w)))
        results.append(dict(
            first_day=str(start.date()), end_before=str(end.date()), train_people=int(d.loc[train, PID].nunique()),
            eval_people=int(d.loc[test, PID].nunique()), eval_families=int(d.loc[test, "split_unit_id"].nunique()),
            eval_meals=int(test.sum()), candidates=candidates,
        ))
    summary = {}
    for name in NAMES:
        deltas = [100*(r["candidates"][name]["r2"]-r["candidates"][INCUMBENT]["r2"]) for r in results]
        summary[name] = dict(pp_by_window=deltas, mean_pp=float(np.mean(deltas)),
                             positive_windows=sum(x > 0 for x in deltas))
    best = max(NAMES[1:], key=lambda name: summary[name]["mean_pp"])
    qualified = [name for name in NAMES[1:] if summary[name]["mean_pp"] >= MINIMUM_GAIN_PP
                 and summary[name]["positive_windows"] >= MINIMUM_POSITIVE_WINDOWS]
    candidate = max(qualified, key=lambda name: summary[name]["mean_pp"]) if qualified else best
    return dict(windows=results, comparison=summary, candidate=candidate, meets_development_rule=bool(qualified),
                required_mean_pp=MINIMUM_GAIN_PP, required_positive_windows=MINIMUM_POSITIVE_WINDOWS)


def freeze(cache, work, archived):
    d, early, late = load_inputs(cache)
    development = select(d.loc[early].reset_index(drop=True))
    write_json(work/"development.json", development)
    name = development["candidate"]
    print("REFERENCE_FORWARD_SELECTION", name, development["meets_development_rule"], flush=True)
    n, features = history_features(d, early)
    old = fit_predict(d, early, late, features[INCUMBENT])
    # The original calibration and its previously frozen predictions remain read-only.
    old_file = archived/"late_predictions_TRE_ONLY.parquet"
    old_lock = json.loads((archived/"prediction_lock.json").read_bytes())
    if digest(old_file) != old_lock["prediction_sha256"] or old_lock["cache_sha256"] != digest(cache):
        raise ValueError("Archived calibration prediction fingerprint changed")
    frozen = d.loc[late, ID].reset_index(drop=True).assign(prior_meals=n[late])
    previous = pd.read_parquet(old_file)
    pd.testing.assert_frame_equal(frozen[ID], previous[ID])
    old_cols = [parent.PRIMARY+"_"+k for k in original.METHODS]
    np.testing.assert_allclose(old, previous[old_cols].to_numpy(float), rtol=0, atol=1e-8)
    new = fit_predict(d, early, late, features[name])
    if not np.isfinite(new).all():
        raise ValueError("Refined predictions are missing or nonfinite")
    for label, array in ((INCUMBENT, old), (name, new)):
        frozen[[label+"_"+k for k in original.METHODS]] = array
    path = work/"predictions_TRE_ONLY.parquet"
    frozen.to_parquet(path, index=False)
    write_json(work/"lock.json", dict(
        code_sha256=digest(Path(__file__)), cache_sha256=digest(cache), predictions_sha256=digest(path),
        development_sha256=digest(work/"development.json"), candidate=name, uses_held_y_for_selection=False,
        train_people=int(d.loc[early, PID].nunique()), held_people=int(frozen[PID].nunique()),
        held_families=int(frozen.split_unit_id.nunique()), held_meals=len(frozen),
        incumbent_history_share=float(features[INCUMBENT][1][late].mean()),
        candidate_history_share=float(features[name][1][late].mean()),
    ))
    print("REFERENCE_PREDICTIONS_LOCKED", len(frozen), flush=True)


def score(cache, work, output):
    lock = json.loads((work/"lock.json").read_bytes())
    path = work/"predictions_TRE_ONLY.parquet"
    for name, file in (("code", Path(__file__)), ("cache", cache), ("predictions", path),
                       ("development", work/"development.json")):
        if digest(file) != lock[name+"_sha256"]:
            raise ValueError(f"Post-freeze change in {name}")
    dev = json.loads((work/"development.json").read_bytes())
    d, _, late = split_cache(cache, [Y])
    held = d.assign(meal_row=np.arange(len(d))).loc[late].reset_index(drop=True)
    predictions = pd.read_parquet(path)
    pd.testing.assert_frame_equal(held[ID], predictions[ID])
    y = held[Y].to_numpy(float)
    names = (INCUMBENT, lock["candidate"])
    all_pred = [predictions[[name+"_"+k for k in original.METHODS]].to_numpy(float) for name in names]
    before, after = all_pred
    metrics = {}
    for name, pred in zip(names, all_pred):
        metrics[name] = dict(
            meal=original.measure(held, pred, y),
            within_person=original.measure(held, original.centered(pred, held[PID]),
                                           original.centered(y[:, None], held[PID])[:, 0]),
            mean_error_mgdl=float(np.average(y-pred[:, 0], weights=weight(held))),
        )
    meals = predictions.prior_meals.to_numpy(int)
    by_history = {}
    for key, use in (("none", meals == 0), ("one_or_two", (meals > 0) & (meals < 3)), ("at_least_three", meals >= 3)):
        by_history[key] = dict(meals=int(use.sum()), people=int(held.loc[use, PID].nunique()),
                               paired=parent.paired_change(held.loc[use], y[use], before[use], after[use]))
    change = parent.paired_change(held, y, before, after)
    write_json(output, dict(lock=lock, development=dev, metrics=metrics, paired=change, by_prior_meals=by_history))
    print("REFERENCE_SCORE_COMPLETE", len(held), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    for key in ("cache", "work"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--archived", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Use a private TRE directory outside the shared study")
    if args.stage == "freeze":
        if args.archived is None:
            parser.error("Provide the existing archived calibration run")
        args.work.mkdir(mode=0o700, parents=True, exist_ok=False)
        freeze(args.cache, args.work, args.archived)
    else:
        if args.output is None or args.output.exists():
            parser.error("Use a new path for aggregate output")
        score(args.cache, args.work, args.output)


if __name__ == "__main__":
    main()
