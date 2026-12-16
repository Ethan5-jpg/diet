"""Confirm only prespecified prospective discoveries. No adaptation in the test roles."""
import argparse
import json
import time

import numpy as np

from integrity import candidate_lock
from inventory import STUDY, check, sha, write
from paths import adjusted
from phenotypes import panel
from prospective import ROOT, model, sources


def verify(file):
    lockfile = ROOT/"panel_lock.json"
    public = candidate_lock(lockfile, True)
    if file is not None:
        check(public == json.loads(file.read_bytes()), "repeat selection digest")
    lock = json.loads(lockfile.read_bytes())
    if public["sha256"] != sha(lockfile) or public["candidate_paths"] != lock["summary"]["candidate_paths"]:
        print("Check transcription", sha(lockfile), lock["summary"]["candidate_paths"])
    check(public["sha256"] == sha(lockfile), "candidate lock")
    check(sha(ROOT/"panel_discovery.json") == lock["screen_sha256"], "screen checksum")
    check(all(sha(STUDY/k) == digest for k, digest in lock["code"].items()), "sources changed")
    check(all(lock["summary"][k] == public[k] for k in ("tests", "traits", "bh", "candidate_paths")),
          "candidate list")
    print("REPEATED ENDPOINTS VERIFIED", public["sha256"])
    return lock


def results(tests, role):
    d = panel(role)
    out = []
    for i, z in enumerate(tests):
        x, m, tag, key = z["x"], z["m"], z["source"], z["field"]
        pair = sources(d, tag, [z])[z["site"]]
        v = model(d, pair, key, x, m, minimum=100, draws=4999, seed=20265902+i)
        out.append(dict(x=x, m=m, source=tag, field=key, **v))
    methods = ["baseline", "change"]
    p = [[t.get(k, {}).get("joint", 1.) for t in out] for k in methods]
    combined = adjusted(np.ravel(p), size=12).reshape(2, len(out))
    for i, key in enumerate(methods):
        h = adjusted(p[i], size=6)
        for j, z in enumerate(out):
            if key not in z:
                continue
            original = tests[j][key]
            r = z[key]
            same = bool(all(original[t]*r[t] > 0 for t in ["a", "b"]))
            r.update(agree=same, holm=float(h[j]), global_holm=float(combined[i, j]),
                     supported=bool(h[j] < .05 and same))
    for z in out:
        print(role, z["x"], z["m"], z["source"], z["field"], z["n"], z["families"], z.get("status", ""))
        if "baseline" in z:
            for key in methods:
                r = z[key]
                print("  %-10s a%+.4f b%+.4f ab%+.5f [%+.5f,%+.5f] P%.4g H%.3g G%.3g %s" % (
                      key, r["a"], r["b"], r["ab"], *r["ci_ab"], r["joint"], r["holm"], r["global_holm"],
                      "*" if r["supported"] else "-"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    start = time.monotonic()
    lock = verify(STUDY/args.lock if args.lock else None)
    if args.check or not lock["selected"]:
        return
    dest = ROOT/"prospective_validation.json"
    check(not dest.exists(), "already evaluated")
    rows = {role: results(lock["selected"], role) for role in ["reserved", "outside"]}
    write(dest, dict(results=rows, seconds=time.monotonic()-start, code=sha(STUDY/"prospective_validate.py"),
                     lock=sha(ROOT/"panel_lock.json")))
    print("REPEATED TRAITS COMPLETE", sha(dest))


if __name__ == "__main__":
    main()
