"""Check calibration-independent AUCs and the saved primary HPP result."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from evaluate_response import assemble, cross_validate, metrics

def verify(project_root, data_root, results):
    profiles, cohorts, coverage = assemble(project_root, data_root)
    key = "cgm_matched_days_same_visit"
    y, down, families, predictions, _ = cross_validate(cohorts[key], profiles)
    saved = json.loads(results.read_text(encoding="utf-8"))
    assert coverage == saved["coverage"]
    check = metrics(y, down, predictions)
    for k, v in saved["experiments"][key]["metrics"].items():
        assert np.isclose(check[k], v, atol=1e-9), k

    rows, weights = [], []
    for _, test in GroupKFold(n_splits=5).split(y, groups=families):
        weights.append(int(down[test].sum()) * int((1-down[test]).sum()))
        rows.append([[roc_auc_score(down[test], predictions[m, k, test]) for m in (0, 1)] for k in (1, 2)])
    within = np.average(rows, axis=0, weights=weights)

    _, code = np.unique(families, return_inverse=True)
    groups = [np.flatnonzero(code==i) for i in range(code.max()+1)]
    rng = np.random.default_rng(20261205)
    draw = []
    for _ in range(1200):
        q = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        draw.append([roc_auc_score(down[q], predictions[m,2,q]) for m in (0,1)])
    ci = np.percentile(draw,[2.5,97.5],axis=0).T
    print("INDEPENDENT_RERUN_OF_SAVED_RESULTS_OK")
    print("Pair-weighted within-fold AUC (host, gut), logistic then tree:", within.tolist())
    print("Pooled absolute tree AUC intervals (host, gut):", ci.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path, help="HPP multisystem project directory inside TRE")
    parser.add_argument("--data-root", type=Path, default=Path.home() / "studies/hpp_datasets")
    parser.add_argument("--results", required=True, type=Path, help="Aggregate JSON from evaluate_response.py")
    args = parser.parse_args()
    verify(args.project_root, args.data_root, args.results)


if __name__ == "__main__":
    main()
