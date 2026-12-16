"""Save summaries and resampling results in the private workspace. Never archive participant inputs."""
import argparse
from zipfile import ZIP_DEFLATED, ZipFile

from integrity import archive_dir
from inventory import WORK, check, sha


def save(tag):
    check(tag.isalnum(), "tag")
    out = archive_dir(WORK)/("results_"+tag+"_TRE_ONLY.zip")
    check(not out.exists(), "already present")
    names = []
    with ZipFile(out, "x", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(WORK.rglob("*")):
            rel = p.relative_to(WORK)
            if rel.parts[0] == "archives" or not p.is_file() or p.is_symlink() or p.stat().st_size == 0:
                continue
            if rel.parts[0] in ("source_history", "projection", "inputs", "repeat", "legacy") and p.suffix != ".json":
                continue
            keep = (p.suffix in (".json", ".status") or
                    (rel.parts[0] == "paper" and p.suffix in (".csv", ".svg", ".png", ".txt")) or
                    (p.parent.name.startswith("body_refit") and p.suffix == ".npz"))
            if keep:
                z.write(p, rel.as_posix())
                names.append(rel.as_posix())
    with ZipFile(out) as z:
        check(z.testzip() is None and names == z.namelist(), "zip verification")
    print("SAVED", out.name, len(names), out.stat().st_size, sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    save(parser.parse_args().tag)
