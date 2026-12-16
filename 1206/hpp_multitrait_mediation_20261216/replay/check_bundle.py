"""Read-only verification for the main analysis, extensions and internal archives."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve()
BASE = SCRIPT.parents[1]
sys.path.insert(0, str(BASE))
import integrity
FOLDERS = ("specificity", "panel_ranks", "prior_dxa", "replay")
EXPECTED = "bdaed149d247be2dd3e0cd07ce7e3cf1abeb3e678800ee75630b2c31c708d18e"
OUTS = {"specificity": "summary.json", "panel_ranks": "estimates.json", "prior_dxa": "estimates.json"}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sources():
    tree = {}
    for folder in (BASE, *[BASE/d for d in FOLDERS]):
        for path in folder.iterdir():
            if path == SCRIPT or path.is_dir() or path.name == ".gitattributes":
                continue
            require(path.suffix == ".py" and not path.is_symlink() and path.is_file(), "unexpected source entry")
            tree[path.relative_to(BASE).as_posix()] = digest(path.read_bytes())
    checksum = digest(json.dumps(tree, sort_keys=True).encode())
    print("BUNDLE", len(tree), checksum, flush=True)
    print("CHECKER", digest(SCRIPT.read_bytes()), flush=True)
    require(checksum == EXPECTED, "source version or paths have changed")


# Compare original private archives without copying any of their contents to the source tree.
LEGACY = {'.': 'd56aab9907dd4e504816ca60730cf2ead0be95411748389f8963279f0101c0b6',
 'panel_ranks': 'd6641ef910f9e32993d2f4d3d93bd1e3b9cbd31c4f2e634838b21d03c0756138',
 'prior_dxa': 'afdd624755bf531fadc79ff76c5e6442d8655c431f0c86d488caa956a9ca5b8a',
 'specificity': 'fb7c6261e5e73a88087d51047b8e0865db2389d890d3a2866b66e819b9c72e33',
 'support': '67cea73425ab4921f4c91788e809db8785ff6dfc6ec75411b523b64ae901f3fb'}


def old_version(record, folder):
    if record["parent"] == LEGACY["."]:
        require(record["source"] == LEGACY[folder], "historical module version")
        return True
    require(record["parent"] == integrity.verify(BASE), "parent version")
    require(record["source"] == integrity.verify(BASE/folder), "module version")
    return False


def compare_all(old, new):
    from compare_initial import run
    from compare_runs import compare_runs, compare
    require(old.resolve() != new.resolve(), "need separate work directories")
    if (old/"exploratory/diary.json").exists() and not (new/"exploratory/diary.json").exists():
        run(old, new)
    else:
        compare_runs(old, new)
    for folder, name in OUTS.items():
        a, b = [(root/folder/name).read_bytes() for root in (old, new)]
        x, y = json.loads(a), json.loads(b)
        for data in (x, y):
            old_version(data, folder)
        n = compare(x, y)
        print("COMPARED", folder, n, "exact", a == b, flush=True)


def members(data, directory, expected=None, must=()):
    with ZipFile(io.BytesIO(data)) as z:
        keys = z.namelist()
        require(len(set(keys)) == len(keys) and len(keys) > 0, "duplicate or missing entries")
        require(set(must) <= set(keys), "missing main outputs")
        if expected is not None:
            require(set(keys) == set(expected), "extension archive contents")
        for k in keys:
            payload = z.read(k)
            if expected is None:
                p = (directory/k).resolve()
                require(p.is_relative_to(directory.resolve()) and p.is_file(), "wrong member path")
                match = p.read_bytes()
            else:
                match = expected[k]
            require(payload == match, "archive difference "+k)
    return len(keys)


def archives(work, tag, extra):
    require(tag.isalnum() and extra.isalnum(), "archive labels")
    def verify(label, files=None):
        f = work/"archives"/("results_"+label+"_TRE_ONLY.zip")
        data = f.read_bytes()
        required = ("paper/table_fixed.csv", "paper/plot_constraint.txt", "exploratory/diary_checked.json",
                    "reserved/replication.json", "outside/replication.json") if files is None else ()
        n = members(data, work, files, required)
        print("VERIFIED", label, n, len(data), digest(data), flush=True)

    verify(tag)
    s = work/"specificity"
    files = {key: (s/key).read_bytes() for key in ["summary.json", "benchmark.txt", "locked.txt",
                                                   "figures/specificity.png", "figures/specificity.svg"]}
    legacy = old_version(json.loads(files["summary.json"]), "specificity")
    version = LEGACY["support"] if legacy else digest((BASE/"specificity/support.py").read_bytes())
    files["support.sha256"] = (version+"\n").encode()
    verify("specificity_"+extra, files)
    for folder, module, label in [("panel_ranks", "ranks", "ranks"), ("prior_dxa", "earlier", "prior_dxa")]:
        from importlib import import_module
        tabulate = import_module(folder+"."+module).short_text
        data = (work/folder/"estimates.json").read_bytes()
        record = json.loads(data)
        if old_version(record, folder):
            path = work/"archives"/("results_"+label+"_"+extra+"_TRE_ONLY.zip")
            with ZipFile(io.BytesIO(path.read_bytes())) as z:
                manifest = z.read("sha256.json")
            require(digest(manifest) == LEGACY[folder], "historical manifest")
        else:
            manifest = integrity.source_manifest(BASE/folder)
        verify(label+"_"+extra, {"estimates.json": data, "summary.txt": tabulate(record),
                                "sha256.json": manifest})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--archives", nargs=2, metavar=("MAIN", "EXTENSION"))
    args = ap.parse_args()
    sources()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    if args.tests:
        for folder in (".", *FOLDERS):
            subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", folder, "-q"],
                           check=True, cwd=BASE)
    if args.compare or args.archives:
        work = Path(os.environ["W"])
        require(work.is_absolute() and work.is_dir(), "existing private W is required")
        if args.compare:
            compare_all(args.compare, work)
        if args.archives:
            archives(work, *args.archives)
    print("BUNDLE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
