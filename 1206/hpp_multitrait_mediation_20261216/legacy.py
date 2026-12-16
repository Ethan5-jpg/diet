"""Independently verify the original 1206 comparator in a fresh private directory."""
import argparse
import json
import subprocess
import sys

import numpy as np

from inventory import PROJECT, STUDY, WORK, check, sha

SOURCE = "6b08284e68ec27d670bfe979dae62314ab95ef270db5849ce67289c454ac0722"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=str)
    args = ap.parse_args()
    folder = STUDY.parent/(args.source_root or "hpp_fiber_stability_20261205")
    script = folder/"fiber_stability.py"
    check(sha(script) == SOURCE, "historical implementation")
    out = WORK/"legacy"
    out.mkdir(exist_ok=True)
    result = out/"replay.json"
    if not result.exists():
        subprocess.run([sys.executable, "-B", "-u", str(script), "--project-root", str(PROJECT),
                        "--output", str(result)], cwd=out, check=True, timeout=3000)
    r = json.loads(result.read_bytes())
    prior = folder/"fiber_stability_aggregate.json"
    if prior.exists():
        ref = json.loads(prior.read_bytes())
        check(r["splits"] == ref["splits"] and r["summary"].keys() == ref["summary"].keys(), "legacy settings")
        for name, row in r["summary"].items():
            for term in ["mean_delta_vs_off", "simultaneous_ci_vs_off", "delta_by_split", "positive_folds"]:
                check(np.allclose(row[term], ref["summary"][name][term], atol=1.e-7, rtol=0), "legacy discrepancy")
        print("ARCHIVED GAINS REPRODUCED", sha(prior))
    for name, v in r["summary"].items():
        print(name, v["mean_delta_vs_off"], v["simultaneous_ci_vs_off"], v["stable_points"])
    print("CGM REPLAY COMPLETE", sha(result))


if __name__ == "__main__":
    main()
