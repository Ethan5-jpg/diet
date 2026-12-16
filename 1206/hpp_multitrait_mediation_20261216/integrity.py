"""Verify source-only deployments and authenticate selections without publishing results."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {'.': 'df1270baa9cb5a9c61fd7ea9520e238d10e96ef2c5bdc59d1699b046997f7a36',
 'panel_ranks': '581db0c198afdfe4a5e5b949584289b998a2ee0bcb6c4c5176da6eaab3640f94',
 'prior_dxa': '6827e35ab77c61bf31f5ee35183262008a8879f949d9eb973980e9b4de258eed',
 'specificity': 'c6077a6bd76e4156bb2bde94d987a9a51637b1ba737848a9a4e15504c1edefaa'}
# These commit to the candidate order and counts, independently of run time.
CHOICES = ("9d6095675d65a4a7c2c17ee2031e0fc6ce6961ffa59324942e1d26e3249f915b", "0c2ea82edd251b4b8f569fcd6aa791fec606a08a5bbe69600116733f0a50f2e2")


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def extract(current, repeated):
    if repeated:
        return {k: current["summary"][k] for k in ("candidate_paths", "tests", "traits", "bh")}
    return dict(selected=[[r[k] for k in ("x", "m", "y")] for r in current["selected"]],
                paths=current["tests"], traits=current["endpoints"], bh05_paths=current["bh"],
                bh05_traits=current["bh_endpoints"])


def candidate_lock(path, repeated=False):
    raw = path.read_bytes()
    canonical = extract(json.loads(raw), repeated)
    if digest(canonical) != CHOICES[int(repeated)]:
        raise ValueError("candidate choices or screening denominators differ")
    canonical["sha256" if repeated else "selection_sha256"] = sha256(raw).hexdigest()
    return canonical


def source_manifest(folder):
    """Hash executable inputs in one module. This verifier has an independent bundle check."""
    members = {}
    for path in folder.iterdir():
        if path.is_symlink():
            raise ValueError("source symlink")
        if path.is_dir() or path.name in (".gitattributes", "integrity.py"):
            continue
        if path.suffix != ".py" or not path.is_file():
            raise ValueError("non-source file in source manifest")
        members[path.name] = sha256(path.read_bytes()).hexdigest()
    return json.dumps(members, sort_keys=True).encode()


def verify(folder):
    key = "." if folder.resolve() == ROOT else folder.name
    actual = sha256(source_manifest(folder)).hexdigest()
    if PINS.get(key) != actual:
        raise ValueError("source checksum or manifest mismatch for " + key)
    return actual


def archive_dir(work):
    work = work.resolve()
    archive = work/"archives"
    if not work.is_dir() or work.is_relative_to(ROOT.parent) or archive.is_symlink():
        raise ValueError("separate private experiment workspace required")
    archive.mkdir(mode=0o700, exist_ok=True)
    return archive
