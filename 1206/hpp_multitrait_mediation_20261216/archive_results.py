"""Save summaries and resampling results inside the study. Never archive participant inputs."""
import argparse
from zipfile import ZIP_DEFLATED, ZipFile

from inventory import STUDY, WORK, check, sha


def save(tag):
    check(tag.isalnum(), "tag")
    out = STUDY/("results_"+tag+"_TRE_ONLY.zip")
    check(not out.exists(), "already present")
    archive = WORK/out.name
    names = []
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(WORK.rglob("*")):
            rel = p.relative_to(WORK)
            if not p.is_file() or p.is_symlink() or p.stat().st_size == 0:
                continue
            if rel.parts[0] in ("source_history", "projection", "inputs", "repeat", "legacy") and p.suffix != ".json":
                continue
            keep = (p.suffix in (".json", ".status") or
                    (rel.parts[0] == "paper" and p.suffix in (".csv", ".svg", ".png", ".txt")) or
                    (p.parent.name.startswith("body_refit") and p.suffix == ".npz"))
            if keep:
                z.write(p, rel.as_posix())
                names.append(rel.as_posix())
    with ZipFile(archive) as z:
        check(z.testzip() is None and names == z.namelist(), "zip verification")
    out.write_bytes(archive.read_bytes())
    check(sha(archive) == sha(out), "study archive verification")
    print("SAVED", out.name, len(names), out.stat().st_size, sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    save(parser.parse_args().tag)
