"""Read-only reproducibility and statistical integrity checks in the Pheno environment."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from evidence import as_csv, paper_blocks, tables
from features import FOOD
from inventory import D, FAM, PID, ROLE, STUDY, WORK, check, sha
from layers import EXTRA, joined
from paths import adjusted
from phenotypes import FUTURE, PANEL, ROLE_NAME
from prospective_validate import verify as verify_repeated
from replicate import verify as verify_selected
from workflow import get, sources


def check_source(receipt, script):
    code = get(receipt)["code"]
    if isinstance(code, str):
        check(code == sha(STUDY/script), "code differs "+script)
    else:
        check(script in code and all(Path(key).name == key and sha(STUDY/key) == val for key, val in code.items()),
              "step code differs "+script)


def lock_checks(reproduction):
    initial = WORK/"reproduction"/"initial_selection.json" if reproduction else STUDY/"selection.json"
    dated = WORK/"reproduction"/"dated_selection.json" if reproduction else STUDY/"prospective_selection.json"
    if reproduction:
        for file, source, key in [(initial, STUDY/"selection.json", "selection_sha256"),
                                  (dated, STUDY/"prospective_selection.json", "sha256")]:
            x, y = get(file), get(source)
            x.pop(key)
            y.pop(key)
            check(x == y, "published selections changed")
    _, seal = verify_selected(initial)
    verify_repeated(dated)
    v = get(WORK/"prospective"/"prospective_validation.json")
    check(v["code"] == sha(STUDY/"prospective_validate.py") and v["lock"] == get(dated)["sha256"],
          "repeat validation link")
    check(all(len(z) == len(get(dated)["candidate_paths"]) for z in v["results"].values()), "repeat denominator")
    check(get(WORK/"inventory.json")["roster"] == sha(D/"roles_v2_full_TRE_ONLY.parquet"), "W20")
    for root, field in [("inputs", "sha256"), ("projection", "assets")]:
        folder = WORK/root
        ref = get(folder/"receipt.json")
        check_source(folder/"receipt.json", "features.py" if root == "inputs" else "scores.py")
        check(all(sha(folder/k) == v for k, v in ref[field].items()), "assets "+root)
        if root == "inputs":
            check(ref["food"] == sha(FOOD), "food source changed")
    check_source(WORK/"repeat"/"inputs.json", "repeat_inputs.py")
    check_source(EXTRA/"layers.json", "layers.py")
    for role in ["discovery", "reserved", "outside"]:
        folder = WORK/role
        check_source(folder/"phenotypes.json", "phenotypes.py")
        check_source(folder/"fixed.json", "fixed.py")
        if role == "discovery":
            check_source(folder/"breadth.json", "breadth.py")
            check(get(folder/"breadth.json")["sha256"] == sha(folder/"traits.parquet"), "trait matrix")
        else:
            role_result(folder, seal)
    print("ARTIFACT LOCKS AND DENOMINATORS VERIFIED")


def role_result(folder, seal):
    z = get(folder/"replication.json")
    check(z["selection_sha256"] == seal and z["script"] == sha(STUDY/"replicate.py"), "replication seal")
    check(z["selected_sha256"] == sha(folder/"selected.parquet"), "additional study outcomes")
    chosen = [[item[k] for k in ["x", "m", "y"]] for item in z["selected"]]
    check(chosen == get(STUDY/"selection.json")["selected"], "candidate order")
    original = get(folder/"fixed.json")
    rows = []
    for label, names in (("visit", PANEL), ("ordered", FUTURE)):
        for name in names:
            row = z[label][name]
            check(all(row[k] == val for k, val in original[label][name].items()), "fixed estimate changed")
            rows.append(row)
    rows.extend(z["selected"])
    check(len(rows) == 24, "fixed family size")
    q = adjusted([row["joint"] for row in rows])
    for i, (row, p) in enumerate(zip(rows, q, strict=True)):
        family = rows[8*(i//8):8*(i//8+1)]
        check(np.isclose(p, row["global_holm"]) and np.isclose(
              adjusted([r["joint"] for r in family])[i % 8], row["holm"]), "Holm")
        if "ab" in row:
            check(np.allclose([row["a"]*row["b"], row["total"]-row["direct"]], row["ab"], atol=1.e-9),
                  "path identity")
            check(row["joint"] == max(row["pa"], row["pb"]), "joint p")
        else:
            check(row["joint"] == 1., "empty slots")


def population_checks():
    d = joined()
    check(d.index.is_unique and d[PID].is_unique and d.groupby(FAM).role.nunique().max() == 1, "units")
    check(set(d.role) == set(ROLE_NAME) and d.role.map(ROLE_NAME).eq(d[ROLE]).all(), "role mapping")
    dev = d.loc[d.role.eq("discovery")]
    check(dev.groupby(FAM).cv_fold.nunique().max() == 1 and set(dev.cv_fold) == set(range(5)), "five-fold assignment")
    check(d.loc[d.role.ne("discovery"), "cv_fold"].isna().all(), "unexpected training indicator")
    for y in FUTURE:
        use = d["next_"+y].notna()
        lag = (d.loc[use, "next_"+y+"_date"]-d.loc[use, "gut_date"]).dt.days
        check(d.loc[use, "last"].lt(d.loc[use, "gut_date"]).all() and lag.between(1, 1095).all(), "dates "+y)
    r = d.loc[d.r_ordered]
    check(r["last"].lt(r.gut_date).all() and r.gut_date.lt(r.r_first).all() and
          r.r_last.lt(r.r_gut_date).all() and r.r_gap.ge(365).all(), "repeat timing")
    print("ROLES", {k: [len(z), z[FAM].nunique()] for k, z in d.groupby("role")}, "repeat n", len(r))


def atlas_checks():
    root = EXTRA/"atlas"
    index = get(root/"atlas.json")
    for k in ["discovery", "reserved", "outside", "atlas"]:
        check_source(root/(k+".json"), "atlas.py")
        check(get(root/(k+".json"))["digest"] == sha(root/(k+".parquet")), "atlas "+k)
    z = pd.read_parquet(root/"atlas.parquet")
    check(len(z) == index["tests"] == 2*get(STUDY/"selection.json")["paths"], "atlas denominator")
    check(np.allclose(adjusted(z.common), z.holm) and z.loc[~z.complete].common.eq(1).all(), "atlas adjustments")
    for k, t in z.groupby("model"):
        n = index["summary"][k]
        check((t.holm < .05).sum() == n["supported"] and t.complete.sum() == n["available"], "atlas summary")
        print("ATLAS", k, n["supported"], n["supported_traits"], n["available"])


def extra_checks(core_only):
    expected = ["prediction", "longitudinal", "sensitivity", "liver_check", "liver_grid", "joint", "diary",
                "flexible", "families", "transfer", "shape", "labs", "interactions"]
    if not core_only:
        expected += ["attrition", "clinical", "calendar_support", "paired_adjustment", "sensor", "meal_compare",
                     "body_score", "lipid_family", "later_score", "site_compare", "characteristics",
                     "pair_coverage", "pair_overlap", "residual_check", "pressure_check"]
    rename = {"liver_check": "liver", "diary": "diary_checked",
              "pair_coverage": "coverage", "pair_overlap": "overlap"}
    for stem in expected:
        check_source(EXTRA/(rename.get(stem, stem)+".json"), stem+".py")
    refit = EXTRA/"refit"
    check_source(refit/"summary_1999.json", "refit.py")
    r = get(refit/"summary_1999.json")
    check(r["draws"] == 1999, "full resamples")
    for j in range(1, 2000, 100):
        tag = "refit_%05d_%05d" % (j, min(j+99, 1999))
        b = get(refit/(tag+".json"))
        check(b["start"] == j and b["end"] == min(j+100, 2000) and b["digest"] == sha(refit/(tag+".npz"))
              and b["seed"] == r["seed"] and b["code"] == r["code"],
              "resampling checkpoint "+tag)
    repeated = get(EXTRA/"longitudinal.json")["results"]
    for role, out in repeated.items():
        for row in out["future"].values():
            check(len({(row[k]["n"], row[k]["families"]) for k in ["baseline", "complete", "adjusted", "change"]}) == 1,
                  "time comparison different samples")
    if not core_only:
        for role, by_name in get(EXTRA/"attrition.json")["results"].items():
            for y, record in by_name.items():
                if "weighted" not in record or y not in repeated[role]["future"]:
                    continue
                old = repeated[role]["future"][y]
                for k in ["adjusted", "change", "level"]:
                    original = old["complete" if k == "level" else k]
                    check(original["n"] == record["retained"] and
                          np.isclose(original["ab"], record["complete"][k]["estimate"], atol=1.e-8), "time replay "+y)
        for rows in get(EXTRA/"clinical.json")["results"].values():
            for record in rows.values():
                r = record["r2"]
                check(len(rows)*3 == record["tests"] and np.isclose(record["gut"]["gain"], r[1]-r[0])
                      and np.isclose(record["body"]["gain"], r[2]-r[0])
                      and np.isclose(record["after_body"]["gain"], r[3]-r[2]), "anthropometry replay")
    print("EXPLORATORY SOURCE RECEIPTS AND TIME PAIRS VERIFIED")



def constraint_checks():
    from body_refit import LABELS, ROLES, SEED, TARGETS, verify
    current = EXTRA/"body_refit_v2"
    former = EXTRA/"body_refit"
    summary = current/"result_1999.json"
    check_source(summary, "body_refit.py")
    r = get(summary)
    source = EXTRA/"body_score.json"
    check((r["body_score_digest"], r["seed"], r["draws"], r["halves"]) ==
          (sha(source), SEED, 1999, 200), "constraint inputs")
    sig = {k: r[k] for k in ("body_score_digest", "seed", "code")}
    n, previous = 0, 0
    for label, count in [("half", 200), ("boot", 1999)]:
        pieces = []
        for j in range(1, count+1, 100):
            end = min(j+100, count+1)
            name = label+"_%04d_%04d" % (j, end-1)
            p = current/(name+".npz")
            m = get(p.with_suffix(".json"))
            check(m == dict(signature=sig, start=j, stop=end, checksum=sha(p), half=label=="half"),
                  "constraint batch receipt")
            with np.load(p, allow_pickle=False) as x:
                point, draws = x["pt"], x["v"]
                check(draws.shape == (end-j, len(ROLES), len(TARGETS), len(LABELS)) and
                      np.isfinite(draws).all(), "constraint dimensions")
                if not n:
                    pt = point
                    verify(get(source), pt)
                check(np.array_equal(point, pt), "point estimates across batches")
                pieces.append(draws)
                n += 1
            if former.exists():
                backup = former/p.name
                check(get(backup.with_suffix(".json"))["checksum"] == sha(backup), "archive batch receipt")
                with np.load(backup, allow_pickle=False) as y:
                    check(np.array_equal(y["pt"], point) and np.array_equal(y["v"], draws),
                          "archived arrays differ")
                    previous += 1
        all_draws = np.concatenate(pieces)
        q = np.quantile(all_draws, [.025, .5, .975], axis=0)
        for i, role in enumerate(ROLES):
            for j, (x, y) in enumerate(TARGETS):
                for k, metric in enumerate(LABELS):
                    z = r["results"][role][x+"_"+y][metric]
                    check(z["point"] == pt[i, j, k] and np.allclose(z[label], q[:, i, j, k],
                          rtol=0., atol=1.e-12), "constraint quantiles")
    check(n == 22 and previous in (0, 22), "constraint checkpoint count")
    print("CONSTRAINT BATCHES", n, "matched to prior run", previous)


def followup_checks():
    constraint_checks()
    meal, pop = EXTRA/"meal_compare.json", EXTRA/"meals"/"population.json"
    check_source(pop, "meal_compare.py")
    check(get(meal)["people"] == get(pop)["sha256"] == sha(pop.with_suffix(".parquet")), "meal linkage")
    for role, rows in get(EXTRA/"later_score.json")["results"].items():
        entries = []
        for record in rows.values():
            if "status" in record:
                continue
            check(record["families"] >= 100 and record["lag1"] >= 90 and record["lag2"] > 0, "later timing")
            earlier, later = (record["stages"][key] for key in ["before", "after"])
            for k, diff in record["differences"].items():
                check(np.isclose(diff["value"], earlier[k]["ab"]-later[k]["ab"]), "later gap")
            entries += [*earlier.values(), *later.values()]
        check(np.allclose(adjusted([a["joint"] for a in entries], size=56), [a["holm"] for a in entries]),
              "later family "+role)
    lipid = get(EXTRA/"lipid_family.json")["results"]
    from lipid_family import correct
    for name, part in lipid.items():
        before = {k: {key: rec["holm"] for key, rec in rows.items()} for k, rows in part["roles"].items()}
        check(part["common"] == correct(part["roles"], 56 if name == "primary" else 28), "lipid common Holm")
        check(all(rec["holm"] == before[k][key] for k, rows in part["roles"].items()
                  for key, rec in rows.items()), "lipid adjustments")
    print("ADDITIONAL TIME, MEAL AND LIPID CHECKS COMPLETE")


def paired_checks():
    sample = get(EXTRA/"characteristics.json")["results"]
    coverage = get(EXTRA/"coverage.json")["results"]
    overlap = get(EXTRA/"overlap.json")["results"]
    residual = get(EXTRA/"residual_check.json")["results"]
    for role in ("reserved", "outside"):
        p = get(WORK/role/"fixed.json")["pairs"]["fatmass"]
        check(p["n"] == sample[role]["flow"]["paired"], "participant flow")
        for target, r in coverage[role].items():
            check(sample[role]["flow"][target] == r["target"] and p["n"] == r["paired"], "target population")
            check(np.isclose(r["rows"]["0.0"]["gap"], p["gap"]), "paired benchmark")
            for v in r["rows"].values():
                check(0 < v["effective"] <= p["n"]+1.e-6 and np.isclose(
                      abs(v["estimate"][0])-abs(v["estimate"][1]), v["gap"]), "paired calibration")
        for scheme in ("quarter", "year_days"):
            r = overlap[role+"_"+scheme]
            check(r["available"] == sample[role]["flow"]["glucose"] and
                  r["selected"] <= r["measured"] == p["n"], "calendar pairing")
            if "results" in r:
                check(r["results"]["direct"]["maximum"] <= 4.+1.e-7, "coverage ratios")
        z = residual[role]["original"]["estimates"]
        check(np.isclose(z["gap"]["value"], p["gap"]), "sensitivity benchmark")
        level = z["critical"]["value"]
        c = z["scale_fat"]["value"]+z["scale_glucose"]["value"]
        check(np.isclose(level, max(0., p["gap"])/np.hypot(max(0., p["gap"]), c)), "sensitivity equality")
    for family, rows in get(EXTRA/"site_compare.json")["results"].items():
        size = 12 if family.endswith("_gut") else 24
        members = []
        for r in rows.values():
            if "status" in r:
                continue
            a = list(r["scores"].values())
            check(len(a)*6 == size and np.isclose(sum(v["parallel"] for v in a), r["parallel_sum"]),
                  "parallel projections")
            members.extend(a)
        check(np.allclose(adjusted([x["joint"] for x in members], size=size), [x["holm"] for x in members]),
              "site multiplicity")
    r = get(EXTRA/"pressure_check.json")["common"]
    check(np.allclose(adjusted([v["joint"] for v in r.values()], size=32), [v["holm"] for v in r.values()]),
          "blood pressure multiplicity")
    print("PAIRING, BALANCE, SITE AND POSITION CHECKS COMPLETE")


def tables_check():
    paper = WORK/"paper"
    t = tables()
    blocks = paper_blocks(t)
    for prefix, objects in (("table", t), ("plot", blocks)):
        for key, rows in objects.items():
            f = paper/(prefix+"_"+key+".csv")
            check(f.read_bytes() == as_csv(rows), "table replay "+key)
    from constraint_figure import rounded
    c = get(EXTRA/"body_refit_v2"/"result_1999.json")
    block = rounded(c["results"])
    check((paper/"plot_constraint.txt").read_bytes() == block, "constraint table replay")
    print("PLOT constraint", hashlib.sha256(block).hexdigest())
    for label in ["visit", "temporal", "contrast", "constraint"]:
        svg = paper/"figures"/(label+".svg")
        png = paper/"figures"/(label+".png")
        check(b"<text" in svg.read_bytes() and png.read_bytes().startswith(b"\x89PNG"), "figure "+label)
    print("TABLE ROWS", {key: len(v) for key, v in t.items()})
    # These are small, rounded summaries. Report fingerprints for local verification.
    for name, rows in blocks.items():
        print("PLOT", name, hashlib.sha256(as_csv(rows)).hexdigest())
    for role in ["reserved", "outside"]:
        pairs = [row["endpoint"] for row in t["contrasts"] if row["role"] == role and row["larger"]]
        fixed = [row for row in t["fixed"] if row["role"] == role]
        for panel in ["visit", "ordered", "selected"]:
            group = [r for r in fixed if r["panel"] == panel]
            first = sum(bool(r.get("replicated")) for r in group)
            global_n = sum(bool(r.get("agree")) and r["global_holm"] < .05 for r in group)
            print(role, panel, first, global_n, "of", len(group))
        print("SIMULTANEOUS SIGNED PAIRS", role, pairs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reproduction", action="store_true")
    p.add_argument("--skip-legacy", action="store_true")
    p.add_argument("--core-only", action="store_true", help="omit checks of later exploratory modules")
    args = p.parse_args()
    sources()
    lock_checks(args.reproduction)
    population_checks()
    atlas_checks()
    extra_checks(args.core_only)
    if not args.core_only:
        followup_checks()
        paired_checks()
    tables_check()
    if not args.skip_legacy:
        from legacy import SOURCE
        parent = STUDY.parent/"hpp_fiber_stability_20261205"
        check(sha(parent/"fiber_stability.py") == SOURCE, "historical program version")
        rr = get(WORK/"legacy"/"replay.json")
        check(len(rr["splits"]) == 3 and len(rr["summary"]) == 6, "historical design")
        if (parent/"fiber_stability_aggregate.json").exists():
            for key, row in get(parent/"fiber_stability_aggregate.json")["summary"].items():
                check(np.allclose(row["delta_by_split"], rr["summary"][key]["delta_by_split"],
                                  atol=1.e-7, rtol=0), "legacy gain reproduction")
    print("VERIFICATION COMPLETE", "core" if args.core_only else "extended")


if __name__ == "__main__":
    main()
