"""Score the locked contrasts on W20 reserved or family-disjoint supplementary records."""
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from breadth import assemble, group
from integrity import candidate_lock
from inventory import FAM, PID, STUDY, WORK, check, sha, write
from paths import adjusted, path
from phenotypes import PANEL, FUTURE, panel


def read_json(p):
    return json.loads(p.read_bytes())


def verify(lockfile):
    sealed = WORK / "discovery" / "selection.json"
    lock = candidate_lock(sealed)
    if lockfile is not None:
        check(lock == read_json(lockfile), "selection digest")
    src = read_json(sealed)
    for k, val in src["code"].items():
        check(sha(STUDY / k) == val, "source differs " + k)
    check(src["sha256"] == sha(sealed.parent / "screen.parquet"), "screen digest")
    matrix = [[r["x"], r["m"], r["y"]] for r in src["selected"]]
    for i, (orig, entry) in enumerate(zip(matrix, lock["selected"], strict=True)):
        if orig != entry:
            print("correct transcription for slot", i, orig)
    check(matrix == lock["selected"] and src["tests"] == lock["paths"]
          and src["endpoints"] == lock["traits"] and src["bh"] == lock["bh05_paths"]
          and src["bh_endpoints"] == lock["bh05_traits"], "selection and matrix differ")
    print("LOCK VERIFIED", sha(sealed), flush=True)
    return src, sha(sealed)


def run(*args):
    subprocess.run([sys.executable, "-B", "-u", *args], check=True, cwd=STUDY, timeout=2700)


def additional(d, roster, role):
    y = assemble(d, [r["y"] for r in roster])
    rows = []
    for j, item in enumerate(roster):
        x, m, name = item["x"], item["m"], item["y"]
        a = d.assign(response=y[name]).dropna(subset=[x, m, "response"])
        r = dict(y=name, x=x, m=m, n=len(a), families=int(a[FAM].nunique()), joint=1.)
        if r["families"] < 100 or a.response.nunique() < 10 or np.ptp(np.quantile(a.response, [.01, .99])) <= 1.e-10:
            r.update(status="low support")
        else:
            r.update(path(a, x, m, "response", device=group(name) == "cgm",
                          draws=4999 if role == "reserved" else 2499, seed=20261501+j))
        rows.append(r)
    return rows, y


def same_sign(test, dev):
    return bool(all(k in test and k in dev and np.sign(test[k]) == np.sign(dev[k]) for k in ("a", "b")))


def summarize(dev, fixed, selected, scores):
    pairs = []
    for kind, keys in [("visit", PANEL), ("ordered", FUTURE)]:
        for key in keys:
            pairs.append((kind, key, dev[kind][key], fixed[kind][key]))
    for a, b in zip(selected, scores, strict=True):
        pairs.append(("selected", b["y"], a, b))
    p = [r["joint"] for _, _, _, r in pairs]
    h = np.hstack([adjusted(p[i:i+8], size=8) for i in [0, 8, 16]])
    all_h = adjusted(p, size=24)
    for (kind, name, prior, result), q, qa in zip(pairs, h, all_h, strict=True):
        agree = same_sign(result, prior)
        if "holm" in result:
            check(np.isclose(result["holm"], q), "Holm mismatch")
        result.update(agree=agree, holm=float(q), global_holm=float(qa),
                      replicated=bool(agree and q < .05))
        if "ab" in result:
            print("%-8s %-48s %4d %4d a%+.4f b%+.4f ab%+.5f [%+.5f,%+.5f] H%.3g G%.3g %s" % (
                kind, name, result["n"], result["families"], result["a"], result["b"], result["ab"],
                *result["ci_ab"], q, qa, "*" if result["replicated"] else "-"))
        else:
            print(kind, name, result["status"], result["families"])
    return fixed, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["check", "reserved", "outside"])
    ap.add_argument("--lockfile", type=str)
    args = ap.parse_args()
    start = time.monotonic()
    src, lock = verify(STUDY / args.lockfile if args.lockfile else None)
    if args.role == "check":
        return
    root = WORK / args.role
    dest = root / "replication.json"
    check(not dest.exists(), "scored previously")
    if not (root / "phenotypes.json").exists():
        run("phenotypes.py", args.role, "--lock", lock)
    check(read_json(root / "phenotypes.json")["selection"] == lock, "role panel selection")
    if not (root / "fixed.json").exists():
        run("fixed.py", args.role)
    d = panel(args.role)
    dev = read_json(WORK / "discovery/fixed.json")
    fixed = read_json(root / "fixed.json")
    check(dev["code"] == fixed["code"], "model versions differ")
    scored, traits = additional(d, src["selected"], args.role)
    fixed, added = summarize(dev, fixed, src["selected"], scored)
    c = root / "selected.parquet"
    traits.rename_axis(PID).reset_index().to_parquet(c, index=False)
    fixed.update(selected=added, selected_sha256=sha(c), selection_sha256=lock, script=sha(STUDY / "replicate.py"),
                 elapsed=time.monotonic()-start)
    write(dest, fixed)
    print("VALIDATION COMPLETE", args.role, round(time.monotonic()-start, 1), sha(dest))


if __name__ == "__main__":
    main()
