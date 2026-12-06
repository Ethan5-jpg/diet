"""Bound the contribution of a cohort mean shift without opening patient labels again."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from test_modification import BASE, MAIN, IDENTITY, PID, digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "work", "context-report", "interaction-report", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads(args.context_report.read_bytes())
    report = json.loads(args.interaction_report.read_bytes())
    p = args.work/"predictions_TRE_ONLY.parquet"
    f = args.features/"reserved_features_TRE_ONLY.parquet"
    lock = report["lock"]
    if (digest(p) != lock["predictions_sha256"] or digest(f) != lock["features_sha256"]
            or prior["prediction_lock"]["features_sha256"] != lock["features_sha256"]
            or prior["prediction_lock"]["predictions_sha256"] != lock["original_context_prediction_sha256"]):
        raise ValueError("The two frozen results use different meal or model inputs")
    observed = report["overall"]["meal_level"]["r2"][BASE]
    old = prior["primary"]
    np.testing.assert_allclose(observed, old["r2"]["combined"], rtol=0, atol=1e-10)
    pred = pd.read_parquet(p)
    inputs = pd.read_parquet(f, columns=IDENTITY)
    pd.testing.assert_frame_equal(pred[IDENTITY], inputs[IDENTITY])
    weight = 1/pred.groupby(PID)[PID].transform("size")
    shift = float(np.average(pred[MAIN]-pred[BASE], weights=weight))
    old_bias = old["mean_error_mgdl"]["combined"]
    new_bias = old_bias-shift
    bias_benefit = old_bias**2-new_bias**2
    # Jensen: mean squared error >= mean absolute error squared.
    # Hence outcome variance = MSE/(1-R2) has the following lower bound.
    variance_lower = old["mae_mgdl"]["combined"]**2/(1-observed)
    max_mean_benefit = 100*max(bias_benefit,0.)/variance_lower
    raw = report["overall"]["meal_level"]["changes"]["both_site_main_vs_context"]["pp"]
    write_json(args.output, dict(
        original_mean_error_mgdl=old_bias, mean_microbiome_adjustment_mgdl=shift,
        with_microbiome_mean_error_mgdl=new_bias, max_positive_mean_bias_gain_pp=max_mean_benefit,
        observed_gain_pp=raw, lower_bound_cohort_centered_gain_point_pp=raw-max_mean_benefit,
        interaction_report_sha256=digest(args.interaction_report),
    ))
    print("DUAL_SITE_MAIN_MEAN_CHECK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
