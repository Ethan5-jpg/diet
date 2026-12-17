"""Read locked mediation inputs, save only aggregates in a separate private V.

From this directory, set W to the completed 20261216 analysis workspace,
V to a fresh private output directory, and use python -B on each entry point.
The paired trigger is an actual earlier measure, not an imputed baseline.
"""
from pathlib import Path
import os
import sys
import json
import hashlib

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "hpp_multitrait_mediation_20261216"
sys.path.insert(0, str(OLD / "profiles"))
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import sweep as s
import numpy as np
import pandas as pd
from inventory import FAM, WORK, STUDY, check, sha
from paths import clipped, zscore, adjusted
from features import panel_indices

V = Path(os.environ.get("V", str(WORK.parent / HERE.name)))
BASE_HASH = "0ecd8dbc3bc6da84ff754e9d1eb6652f8c25dcacbe976aba253dd33866e62d68"
MARKERS = ("score", "shannon", "three")


def tree(root):
    rows = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*.py")}
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def preflight():
    os.umask(0o077)
    s.check_dirs()
    check(OLD == STUDY and tree(OLD) == BASE_HASH, "upstream code fingerprint")
    check(V.is_absolute() and not V.is_symlink() and not V.resolve().is_relative_to(HERE.parent)
          and not V.resolve().is_relative_to(WORK.resolve()), "V must be separate and private")
    V.mkdir(parents=True, exist_ok=True)


def result(key):
    path = V / (key + ".json")
    obj = s.get(path)
    check(obj["base"] == BASE_HASH, "upstream changed")
    for file, digest in obj["code"].items():
        check(sha(HERE / file) == digest, "changed source " + file)
    for name, digest in obj["parents"].items():
        check(sha(V / (name + ".json")) == digest, "changed parent " + name)
    return obj["data"]


def save(script, data, modules=(), parents=()):
    name = Path(script).name
    dest = V / (Path(name).stem + ".json")
    code = {f: sha(HERE / f) for f in [name, "study_io.py", *modules]}
    upstream = {p: sha(V / (p + ".json")) for p in parents}
    payload = json.dumps(dict(base=BASE_HASH, code=code, parents=upstream, data=data),
                         sort_keys=True, allow_nan=False, indent=1).encode()
    if dest.exists():
        check(dest.read_bytes() == payload, "different existing result")
    else:
        with dest.open("xb") as file:
            file.write(payload)
    print("VERIFIED", dest.name, sha(dest), flush=True)


def gut_axes(ab, taxa, score):
    check(ab.shape == (len(score), len(taxa)) and np.allclose(ab.sum(axis=1), 1.), "gut input")
    entropy = -(ab * np.log(ab, out=np.zeros_like(ab), where=ab > 0)).sum(1)
    panel = np.log1p(ab[:, panel_indices(taxa)].sum(axis=1) / 1.e-4)
    return np.column_stack([score, entropy, panel])


def dosage(v):
    return zscore(clipped(np.asarray(v, dtype=float)))
