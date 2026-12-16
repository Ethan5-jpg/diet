"""Reproduce the study in a fresh Pheno directory. Existing research data are read only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from inventory import PROJECT, RAW, STUDY, WORK, check, sha, write


def get(file):
    return json.loads(file.read_bytes())


def sources():
    manifest = get(STUDY/"sha256.json")
    code = {f.name for f in STUDY.iterdir() if f.suffix in (".py", ".md", ".json") and f.name != "sha256.json"}
    check(code == set(manifest), "incomplete source manifest")
    for name, digest in manifest.items():
        check(name == Path(name).name and not (STUDY/name).is_symlink(), "unsafe source path")
        check(sha(STUDY/name) == digest, "source checksum "+name)
    print("SOURCES VERIFIED", len(manifest), sha(STUDY/"sha256.json"), flush=True)


def rebind(original, current, repeated=False):
    """The initial seal includes elapsed time. A re-run must still recover the same public choices."""
    keys = ("tests", "traits", "bh", "candidate_paths")
    if repeated:
        check(all(original[k] == current["summary"][k] for k in keys), "different repeat selection")
    else:
        rows = [[r["x"], r["m"], r["y"]] for r in current["selected"]]
        check(original["selected"] == rows, "different discovery selection")
        for a, b in [("traits", "endpoints"), ("paths", "tests"), ("bh05_paths", "bh"), ("bh05_traits", "bh_endpoints")]:
            check(original[a] == current[b], "discovery counts changed "+a)


def seal(repeated=False):
    original = get(STUDY/("prospective_selection.json" if repeated else "selection.json"))
    current = WORK/("prospective/panel_lock.json" if repeated else "discovery/selection.json")
    rebind(original, get(current), repeated)
    key = "sha256" if repeated else "selection_sha256"
    name = "dated_selection.json" if repeated else "initial_selection.json"
    path = WORK/"reproduction"/name
    lock = dict(original)
    lock[key] = sha(current)
    if not path.exists():
        write(path, lock)
    check(get(path) == lock, "local replay seal mismatch")
    print("MATCHED PUBLISHED CANDIDATES", original[key], "new run", lock[key], flush=True)
    return str(path.resolve())


def do(phase, cmd, *, resume=False):
    logs = WORK/"reproduction"
    receipt = logs/(phase+".json")
    if resume and receipt.exists():
        done = get(receipt)
        check(done["command"] == cmd and done["code"] == sha(STUDY/"sha256.json"), "run configuration")
        check(sha(logs/done["log"]) == done["digest"], "previous log changed")
        print("verified prior stage", phase, flush=True)
        return
    check(not receipt.exists(), "stage already run")
    start = time.monotonic()
    log = logs/(phase+"_"+str(time.time_ns())+".log")
    print("running", phase, cmd[0], flush=True)
    with log.open("xb") as f:
        r = subprocess.run([sys.executable, "-B", "-u", *cmd], stdout=f, stderr=subprocess.STDOUT,
                           cwd=STUDY, timeout=3600)
    check(r.returncode == 0, "failed stage "+phase+" see "+str(log))
    write(receipt, dict(command=cmd, code=sha(STUDY/"sha256.json"), log=log.name, digest=sha(log),
                        seconds=time.monotonic()-start))
    print("finished", phase, round(time.monotonic()-start, 1), flush=True)


def destination(resume):
    check("W" in os.environ and WORK.is_absolute(), "set W to an absolute, new private directory")
    target = WORK.resolve()
    for forbidden in [PROJECT.resolve(), RAW.resolve(), STUDY.parent.resolve()]:
        check(not target.is_relative_to(forbidden), "private work directory only")
    if not resume:
        check(not target.exists(), "fresh reproduction requires a new work directory")
        (target/"reproduction").mkdir(parents=True, mode=0o700)
        write(target/"reproduction"/"run.json", dict(code=sha(STUDY/"sha256.json"), project=str(PROJECT.resolve()),
                                                     raw=str(RAW.resolve()), python=sys.executable))
    old = get(target/"reproduction"/"run.json")
    check(old == dict(code=sha(STUDY/"sha256.json"), project=str(PROJECT.resolve()), raw=str(RAW.resolve()),
                      python=sys.executable), "reproduction settings")


def meal_reference(requested=None):
    """Use the versioned copy in the study, or the matching repository source."""
    here = STUDY.parent/"hpp_meal_partition_20261206"/"reference"
    choices = [requested] if requested else [here, STUDY.parent.parent/"meal_cgm_exploration"]
    for folder in choices:
        if (folder/"hppmeal"/"cgm.py").is_file() and (folder/"config"/"default.json").is_file():
            return folder.resolve()
    raise ValueError("supply the archived meal code directory using --meal-reference")


def reproduce(args):
    destination(args.resume)
    def run(name, *cmd):
        do(name, list(cmd) or [name+".py"], resume=args.resume)
    run("unit", "-m", "unittest", "discover", "-v")
    for stage in ["inventory", "features", "scores"]:
        run(stage)
    run("discovery", "phenotypes.py", "discovery")
    run("fixed", "fixed.py", "discovery")
    run("breadth")
    run("screen")
    lock = seal()
    run("selection_check", "replicate.py", "check", "--lockfile", lock)
    for role in ["reserved", "outside"]:
        run(role, "replicate.py", role, "--lockfile", lock)
    run("prospective")
    dated = seal(True)
    run("prospective_validate", "prospective_validate.py", "--lock", dated)
    for s in ["repeat_inputs", "layers", "prediction", "longitudinal", "sensitivity",
              "liver_check", "liver_grid", "joint", "diary", "flexible", "families",
              "atlas", "transfer", "refit", "shape", "labs", "interactions", "attrition", "clinical"]:
        run(s)
    for s in ["calendar_support", "paired_adjustment", "sensor", "characteristics"]:
        run(s)
    ref = meal_reference(args.meal_reference)
    run("meal_compare", "meal_compare.py", "--reference", str(ref))
    for s in ["body_score", "body_refit", "lipid_family", "later_score", "site_compare",
              "pair_coverage", "pair_overlap", "residual_check", "pressure_check"]:
        run(s)
    if not args.skip_legacy:
        run("legacy")
    run("evidence")
    run("figures", "figures.py", str(WORK/"paper"))
    run("constraint_figure")
    run("audit", "audit.py", "--reproduction", *(["--skip-legacy"] if args.skip_legacy else []))
    print("REPRODUCTION COMPLETE", flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("verify", "run"))
    p.add_argument("--resume", action="store_true", help="verify and skip completed stages of this same run")
    p.add_argument("--skip-legacy", action="store_true", help="omit the separate 1205 reference implementation")
    p.add_argument("--meal-reference", type=Path, help="directory with archived hppmeal/cgm.py and config/default.json")
    args = p.parse_args()
    sources()
    if args.action == "run":
        reproduce(args)


if __name__ == "__main__":
    main()
