"""Compare primary estimates, extensions and family refits in two private runs."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from inventory import WORK, check, sha

TIMING = {"elapsed", "elapsed_s", "seconds", "runtime", "runtime_s"}
REBIND = {"selection_sha256", "lock", "body_score_digest", "selection", "screen_sha256"}
SUMMARY = [
    "discovery/fixed.json", "discovery/selection.json", "reserved/fixed.json", "outside/fixed.json",
    "reserved/replication.json", "outside/replication.json", "prospective/prospective_validation.json",
    "prospective/panel_lock.json", "exploratory/refit/summary_1999.json",
    "exploratory/body_refit_v2/result_1999.json", "exploratory/atlas/atlas.json",
]


def compare(a, b, path=""):
    """Ignore recorded wall time and run-specific seals only. Test decision flags exactly."""
    if isinstance(a, dict):
        check(isinstance(b, dict) and set(a) == set(b), "different fields "+path)
        return sum(compare(a[k], b[k], path+"/"+str(k)) for k in a
                   if k not in TIMING and not (k in REBIND and isinstance(a[k], str) and len(a[k]) == 64))
    if isinstance(a, list):
        check(isinstance(b, list) and len(a) == len(b), "different list "+path)
        return sum(compare(x, y, path+"/"+str(i)) for i, (x, y) in enumerate(zip(a, b, strict=True)))
    if isinstance(a, float):
        check(type(b) in (int, float) and math.isclose(a, b, abs_tol=1.e-11, rel_tol=1.e-8),
              "numeric difference "+path)
        return 1
    check(type(a) is type(b) and a == b, "different value "+path)
    return int(isinstance(a, int))


def paper_files(x, y):
    def collect(f):
        return {k.name for k in (f/"paper").iterdir() if k.suffix in (".csv", ".txt")}
    names = collect(x)
    check(names == collect(y) and "plot_constraint.txt" in names, "paper tables")
    equal = 0
    for name in sorted(names):
        a, b = x/"paper"/name, y/"paper"/name
        if sha(a) == sha(b):
            equal += 1
            continue
        check(name.startswith("table_"), "rounded plot mismatch "+name)
        def rows(path):
            with path.open(encoding="utf8", newline="") as f:
                return list(csv.reader(f))
        r, s = rows(a), rows(b)
        for aa, bb in zip(r, s, strict=True):
            for u, v in zip(aa, bb, strict=True):
                if u != v:
                    compare(float(u), float(v), name)
    print("PAPER", len(names), "matched,", equal, "byte identical")


def compare_runs(x, y, legacy=True):
    check(x.resolve() != y.resolve(), "use two distinct run directories")
    files = [*SUMMARY] + (["legacy/replay.json"] if legacy else [])
    extra = sorted("exploratory/"+p.name for p in (x/"exploratory").glob("*.json"))
    check(set(extra) == {"exploratory/"+p.name for p in (y/"exploratory").glob("*.json")}, "exploratory files")
    n, failures = 0, []
    for name in files+extra:
        try:
            n += compare(json.loads((x/name).read_bytes()), json.loads((y/name).read_bytes()), name)
        except ValueError as exc:
            failures.append(name)
            print("CHECK", name, str(exc)[:180])
    print("SUMMARIES", len(files+extra)-len(failures), "/", len(files+extra), "numeric entries checked", n)
    paper_files(x, y)
    for part in ["discovery/screen", "exploratory/atlas/atlas"]:
        a, b = [pd.read_parquet(r/(part+".parquet")) for r in (x, y)]
        pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1.e-11, rtol=1.e-8)
        print("SCREEN", part, len(a), "rows match")
    for folder, expected in [("refit", 20), ("body_refit_v2", 22)]:
        root = Path("exploratory")/folder
        outputs = sorted(f.name for f in (x/root).glob("*.npz"))
        check(len(outputs) == expected and outputs == sorted(f.name for f in (y/root).glob("*.npz")),
              "refit file names")
        exact = 0
        for name in outputs:
            with np.load(x/root/name, allow_pickle=False) as a, np.load(y/root/name, allow_pickle=False) as b:
                check(set(a.files) == set(b.files), "refit keys")
                identical = True
                for k in a.files:
                    u, v = a[k], b[k]
                    check(u.shape == v.shape and np.allclose(u, v, atol=1.e-11, rtol=1.e-8), "refit values "+name)
                    identical &= np.array_equal(u, v)
                exact += int(identical)
        print("BOOTSTRAP", folder, expected, "matched,", exact, "exact")
    check(not failures, "differences in "+str(failures))
    print("INDEPENDENT RUN COMPARISON COMPLETE")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path, help="earlier private work directory")
    p.add_argument("--skip-legacy", action="store_true")
    args = p.parse_args()
    compare_runs(args.original, WORK, not args.skip_legacy)


if __name__ == "__main__":
    main()
