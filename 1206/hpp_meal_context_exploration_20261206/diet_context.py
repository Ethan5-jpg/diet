"""Attach strictly earlier diary nutrients to the fixed HPP meal cohort."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"hpp_meal_baseline_calibration_20261206"))
from audit_shift import MEALS, PID, digest, split_cache, write_json

sys.path.insert(0, str(MEALS))
from prepare_meals import KEY, NUTRIENTS, STAGE, ZONE

COLUMNS = ["kcal_6h", "carb_fraction_6h", "fiber_density_6h", "kcal_24h", "fiber_density_24h", "events_6h"]


def clock_seconds(frame):
    return np.mod(np.arctan2(frame.hour_sin, frame.hour_cos)*43200/np.pi, 86400)


def nutrients_before(events, meal):
    stamps = pd.to_datetime(events.collection_timestamp, utc=True).dt.as_unit("ns").astype("int64").to_numpy()/1e9
    if np.any(np.diff(stamps) < 0):
        raise ValueError("Prior intake requires sorted diary timestamps")
    local = pd.to_datetime(events.collection_timestamp, utc=True).dt.tz_convert(ZONE).dt.tz_localize(None)
    local_seconds = local.dt.as_unit("ns").astype("int64").to_numpy()/1e9
    day_seconds = pd.to_datetime(meal.day).dt.as_unit("ns").astype("int64").to_numpy()/1e9
    requested = day_seconds + np.mod(clock_seconds(meal) + 1e-6, 86400)
    order = np.argsort(local_seconds, kind="stable")
    display = local_seconds[order]
    boundary = np.searchsorted(display, requested-0.02)
    top = np.searchsorted(display, requested+0.02, side="right")
    if np.any(top <= boundary):
        raise ValueError("Historical meal timestamp absent from the raw diary")
    start = stamps[order[boundary]]
    if not np.all(start == stamps[order[top-1]]):
        raise ValueError("Ambiguous local wall time for a historical meal")
    stop = np.searchsorted(stamps, start, side="left")
    if (stop == 0).any():
        raise ValueError("An isolated meal has no previously recorded diary event")
    gap = (start-stamps[stop-1])/60
    np.testing.assert_allclose(gap, np.expm1(meal.log_gap.to_numpy()), atol=.0001, rtol=0)

    fields = ["calories_kcal", "carbohydrate_g", "dietary_fiber_g"]
    values = events[fields].to_numpy(float)
    good = np.isfinite(values) & (values >= 0)
    cum = np.r_[np.zeros((1, len(fields))), np.cumsum(np.where(good, values, 0.), axis=0)]
    missing = np.r_[np.zeros((1, len(fields))), np.cumsum(~good, axis=0)]

    def window(hours):
        begin = np.searchsorted(stamps, start-hours*3600, side="left")
        totals = cum[stop]-cum[begin]
        complete = missing[stop] == missing[begin]
        kcal, carbs, fiber = np.where(complete, totals, np.nan).T
        energy = np.where(kcal > 0, kcal, np.nan)
        return kcal, 4*carbs/energy, 1000*fiber/energy, stop-begin

    kcal6, carb6, fiber6, n6 = window(6)
    kcal24, _, fiber24, _ = window(24)
    return start, np.column_stack([kcal6, carb6, fiber6, kcal24, fiber24, n6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "cache", "work"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    w = args.work.resolve()
    if w.is_relative_to(HERE.parents[1]):
        raise ValueError("Meal histories require a private TRE work directory")
    w.mkdir(mode=0o700, parents=True, exist_ok=False)
    d, early, late = split_cache(args.cache, ["hour_sin", "hour_cos", "log_gap"])
    d = d.assign(meal_row=np.arange(len(d))).loc[early | late].copy()
    events_file = args.dataset/"diet_logging/diet_logging_events.parquet"
    identity = KEY+["collection_timestamp", "food_id", "weight_g"]+NUTRIENTS
    filters = [(key, "=", value) for key, value in STAGE.items()] + [(PID, "in", d[PID].unique().tolist())]
    table = pq.read_table(events_file, columns=identity, filters=filters).to_pandas(ignore_metadata=True)
    table = table.loc[table.collection_timestamp.notna()].drop_duplicates(identity).sort_values(
        [PID, "collection_timestamp"], kind="stable",
    )
    print("CONTEXT_DIARY_LOADED", int(table[PID].nunique()), flush=True)
    groups = table.groupby(PID, sort=False)
    context = []
    for pid, meals in d.groupby(PID, sort=False):
        stamp, values = nutrients_before(groups.get_group(pid), meals)
        frame = pd.DataFrame(values, columns=COLUMNS)
        context.append(frame.assign(meal_row=meals.meal_row.to_numpy(), participant_id=pid, start_utc=stamp))
    result = pd.concat(context, ignore_index=True).set_index("meal_row").loc[d.meal_row].reset_index()
    np.testing.assert_array_equal(result[PID], d[PID])
    path = w/"context_TRE_ONLY.parquet"
    result.to_parquet(path, index=False)
    write_json(w/"context_receipt.json", dict(
        cache_sha256=digest(args.cache), context_sha256=digest(path), own_code_sha256=digest(Path(__file__)),
        people=int(result[PID].nunique()), meals=len(result),
        known_earlier_event_6h=float(result.events_6h.gt(0).mean()),
        available_fiber_24h=float(result.fiber_density_24h.notna().mean()),
    ))
    print("CONTEXT_LOCKED", len(result), flush=True)


if __name__ == "__main__":
    main()
