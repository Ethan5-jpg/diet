"""Describe which meals benefit from the frozen same-date and combined predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiment import ID, LEVELS, PID, Y, digest, ref, split_cache, write_json


def same_day_support(d):
    available = np.zeros(len(d), dtype=bool)
    for _, group in d.groupby([PID, "day"], sort=False):
        ordered = group.sort_values("start_utc", kind="stable")
        stamp = ordered.start_utc.to_numpy(float)
        left = np.searchsorted(stamp, stamp-8*3600, side="left")
        right = np.searchsorted(stamp, stamp-2*3600, side="right")
        available[ordered.index.to_numpy()] = right > left
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "context", "work", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads((args.work/"freeze.json").read_bytes())
    predictions_file = args.work/"predictions_TRE_ONLY.parquet"
    context_file = args.context/"context_TRE_ONLY.parquet"
    for key, path, recorded in (
        ("cache", args.cache, lock["cache_sha256"]),
        ("predictions", predictions_file, lock["prediction_sha256"]),
        ("context", context_file, lock["context_receipt"]["context_sha256"]),
    ):
        if digest(path) != recorded:
            raise ValueError(f"Frozen {key} source changed")
    d, _, late = split_cache(args.cache, [Y])
    held = d.assign(meal_row=np.arange(len(d))).loc[late].reset_index(drop=True)
    pred = pd.read_parquet(predictions_file)
    pd.testing.assert_frame_equal(held[ID], pred[ID])
    context = pd.read_parquet(context_file, columns=["meal_row", PID, "start_utc"])
    held = held.merge(context, on=["meal_row", PID], how="left", validate="one_to_one")
    if held.start_utc.isna().any():
        raise ValueError("Historical meals missing matched timestamps")
    mask = same_day_support(held)
    np.testing.assert_allclose(mask.mean(), lock["support"]["past_same_day_cgm"], atol=1e-12, rtol=0)
    y = held[Y].to_numpy(float)

    def pair(before, after, indices):
        old, new = [pred[[prefix+"__"+level for level in LEVELS]].to_numpy(float)[indices]
                    for prefix in (before, after)]
        return ref.parent.paired_change(held.loc[indices], y[indices], old, new)["baseline_vs_original"]

    all_rows = np.ones(len(held), dtype=bool)
    out = dict(combined_vs_same_day=pair("same_day", "combined", all_rows), by_support={})
    for name, group in (("earlier_same_day", mask), ("no_eligible_same_day", ~mask)):
        out["by_support"][name] = dict(
            people=int(held.loc[group, PID].nunique()), meals=int(group.sum()),
            same_day_vs_reference=pair("personal_reference", "same_day", group),
            combined_vs_reference=pair("personal_reference", "combined", group),
        )
    write_json(args.output, out)
    print(json.dumps(out, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
