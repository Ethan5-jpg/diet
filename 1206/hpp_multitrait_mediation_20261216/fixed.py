"""Run the fixed and time-ordered panels and paired CGM contrasts."""
import argparse
import json
import time

import numpy as np
import pandas as pd

from features import OUTSIDE
from inventory import FAM, STUDY, WORK, check, sha, write
from paths import adjusted, paired, path
from phenotypes import CGM, FUTURE, PANEL, ROLE_NAME, panel

X = "fiber"
M = "gut_fiber"


def estimate(d, y, seed, draws, prefix="", before=False, extra=(), **kwargs):
    support = [prefix + y, X, M, *extra]
    if before:
        extra = [*extra, "prior_" + y]
        support.append("prior_" + y)
    sample = d.dropna(subset=support)
    n = sample[FAM].nunique()
    if n < 100:
        return dict(n=len(sample), families=n, joint=1., status="underpowered")
    return path(sample, X, M, prefix+y, draws=draws, seed=seed, extra=extra,
                device=y in CGM, **kwargs)


def evaluate(d, draws, seed):
    results = {}
    for label, targets, pref in [("visit", PANEL, ""), ("ordered", FUTURE, "next_")]:
        tests = {y: estimate(d, y, seed+i, draws, pref) for i, y in enumerate(targets)}
        corrected = adjusted([r["joint"] for r in tests.values()])
        for (y, r), p in zip(tests.items(), corrected):
            r["holm"] = float(p)
            if "ab" in r:
                print("%-8s %-8s %4d %4d a%+.4f b%+.4f ab%+.5f c%+.4f p%.3g H%.3g" % (
                    label, y, r["n"], r["families"], r["a"], r["b"], r["ab"],
                    r["total"], r["joint"], r["holm"]), flush=True)
            else:
                print(label, y, r["status"], r["families"], flush=True)
        results[label] = tests
        seed += 1000
    sensitivity = {}
    for j, y in enumerate(FUTURE):
        z = d.loc[d["prior_" + y].notna()].copy()
        k = seed+100*j
        small = min(draws, 2499)
        r = dict(same=estimate(z, y, k, small, "next_"),
                 adjusted=estimate(z, y, k, small, "next_", before=True),
                 prior=estimate(z, y, k+1, 0, "prior_"),
                 beyond90=estimate(d, y, k+2, 0, "late_"))
        use = d["next_" + y].notna()
        lag = (d.loc[use, "next_" + y + "_date"] - d.loc[use, "gut_date"]).dt.days
        r["lag"] = lag.quantile([.1, .5, .9]).tolist() if len(lag) else []
        sensitivity[y] = r
    results["prior"] = sensitivity
    results["pairs"] = {}
    for i, y in enumerate(PANEL[3:]):
        eligible = d.dropna(subset=[y, "meanCGM", "device", X, M])
        if eligible[FAM].nunique() < 100:
            continue
        z = paired(eligible, X, M, y, draws=max(draws, 1999), seed=seed+1000+i)
        results["pairs"][y] = z
        print("compare", y, z["n"], "target %.4f cgm %.4f gap %.4f" % (z["target"], z["anchor"], z["gap"]),
              "sim", np.round(z["gap_sim"], 4).tolist(), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=ROLE_NAME)
    args = ap.parse_args()
    dest = WORK / args.role / "fixed.json"
    check(not dest.exists(), "existing results")
    start = time.monotonic()
    d = panel(args.role)
    seed = 20261216 + 10000*list(ROLE_NAME).index(args.role)
    draws = 9999 if args.role == "reserved" else 2499
    out = evaluate(d, draws, seed)
    out.update(role=args.role, boot=draws, seed=seed, seconds=time.monotonic()-start,
               code={key: sha(STUDY / key) for key in ["fixed.py", "paths.py", "phenotypes.py", "scores.py"]})
    write(dest, out)
    print("FIXED COMPLETE", args.role, round(time.monotonic()-start, 1))


if __name__ == "__main__":
    main()
