"""Compare the original development directory with a clean run, including its older diary analysis."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_runs import compare, compare_runs
from inventory import STUDY, WORK, check, sha
from workflow import get, sources

OLD = "e6c3e338c0cfd9b35e3b17d4de85c7ed3f3ed37a4a6a313f6eb89dbc9ce34902"
PARENT = "d56aab9907dd4e504816ca60730cf2ead0be95411748389f8963279f0101c0b6"


def history(x, y):
    def names(p):
        return {q.name for q in (p/"exploratory").glob("*.json")}

    first, second = names(x), names(y)
    check(first-second == {"diary.json"} and second <= first and "diary_checked.json" in second,
          "unexpected historical outputs")
    code = x/"source_history"/("diary.py."+OLD)
    check(sha(code) == OLD, "original diary source")
    data = [get(p/"exploratory"/f) for p, f in [(x, "diary.json"), (x, "diary_checked.json"),
                                               (y, "diary_checked.json")]]
    for i, row in enumerate(data):
        check(set(row) == {"code", "seconds", "results"}, "diary fields")
        check(row["code"] == (OLD if not i else sha(STUDY/"diary.py")), "diary version")
    count = compare(data[0]["results"], data[1]["results"], "historic diary")
    check(count > 0 and compare(data[0]["results"], data[2]["results"], "clean diary") == count,
          "diary checks")
    print("OLDER DIARY NUMERIC MATCH", count, "exact", data[0]["results"] == data[1]["results"] == data[2]["results"])


def run(x, y):
    x, y = x.resolve(), y.resolve()
    check(x != y and x.is_dir() and y.is_dir(), "distinct run directories")
    check(sha(STUDY/"sha256.json") == PARENT, "parent manifest")
    sources()
    history(x, y)
    # Use only links in a disposable view of the initial run. Preserve both originals.
    with TemporaryDirectory(prefix="verified_", dir=y) as temp:
        view = Path(temp)
        for name in ("paper", "legacy", "discovery", "prospective", "reserved", "outside"):
            (view/name).symlink_to(x/name, target_is_directory=True)
        (view/"exploratory").mkdir()
        for p in (x/"exploratory").iterdir():
            if p.name != "diary.json":
                (view/"exploratory"/p.name).symlink_to(p, target_is_directory=p.is_dir())
        compare_runs(view, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    run(parser.parse_args().original, WORK)
