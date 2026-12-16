"""Build disclosure-limited numeric tables for drafting inside Pheno. Never write participant rows."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from inventory import STUDY, WORK, check, sha
from layers import CAND, EXTRA
from phenotypes import FUTURE, PANEL


def read(p):
    return json.loads(p.read_bytes())


def role_results(role):
    if role == "discovery":
        r = read(WORK/role/"fixed.json")
        r["selected"] = read(WORK/role/"selection.json")["selected"]
        return r
    return read(WORK/role/"replication.json")


def rows_fixed():
    for role in ["discovery", "reserved", "outside"]:
        r = role_results(role)
        for group, names, rows in [
            ("visit", PANEL, [r["visit"][k] for k in PANEL]),
            ("ordered", FUTURE, [r["ordered"][k] for k in FUTURE]),
            ("selected", CAND, r["selected"]),
        ]:
            for y, s in zip(names, rows, strict=True):
                x, m = s.get("x", "fiber"), s.get("m", "gut_fiber")
                z = dict(role=role, panel=group, exposure=x, mediator=m, endpoint=s.get("y", y), alias=y)
                if s["families"] >= 100 and "ab" in s:
                    z.update(n=s["n"], families=s["families"], status="estimated")
                    for k in ["a", "b", "ab", "direct", "total", "per_unit", "total_per_unit", "rho0", "pa", "pb",
                              "pc", "joint", "q", "holm", "global_holm", "stable_folds", "agree", "replicated"]:
                        z[k] = s.get(k)
                    for k in ["a", "b", "ab", "total", "direct", "unit"]:
                        z[k+"_lo"], z[k+"_hi"] = s.get("ci_"+k, [None, None])
                else:
                    z.update(status="insufficient support")
                yield z


def rows_pairs():
    for role in ["discovery", "reserved", "outside"]:
        r = role_results(role)
        for y in PANEL[3:]:
            s = r["pairs"].get(y)
            if s is None or s["families"] < 100:
                continue
            z = dict(role=role, endpoint=y)
            z.update({k: s[k] for k in ["n", "families", "target", "anchor", "gap"]})
            for k in ["gap_ci", "gap_sim", "minus_sim", "plus_sim"]:
                z[k+"_lo"], z[k+"_hi"] = s[k]
            z["both_signed"] = (max(z["minus_sim_hi"], z["plus_sim_hi"]) < 0. or
                                min(z["minus_sim_lo"], z["plus_sim_lo"]) > 0.)
            z["larger"] = z["both_signed"] and z["gap_sim_lo"] > 0.
            yield z


def rows_future():
    for role, p in read(EXTRA/"longitudinal.json")["results"].items():
        for module in ["future", "repeat", "links"]:
            for endpoint, by_model in p[module].items():
                for mode, z in by_model.items():
                    if mode == "timing" or z.get("families", 0) < 100:
                        continue
                    estimate = "ab" if "ab" in z else "beta"
                    low, high = z.get("ci_ab", z.get("ci", [None, None]))
                    yield dict(role=role, module=module, endpoint=endpoint, model=mode, n=z["n"],
                          families=z["families"], estimand=estimate, value=z[estimate], lo=low, hi=high,
                          a=z.get("a"), b=z.get("b"), total=z.get("total"), direct=z.get("direct"),
                          p=z.get("joint", z.get("p")), holm=z["holm"])


def rows_prediction():
    for role, p in read(EXTRA/"prediction.json")["results"].items():
        for y, z in p.items():
            if "score" not in z:
                continue
            r = dict(role=role, endpoint=y, exposure=z["x"], mediator=z["m"], n=z["n"], families=z["families"],
                     n_train=z["n_train"], baseline=z["r2"][0], with_m=z["r2"][1], interaction=z["r2"][2])
            for key in ["score", "interaction"]:
                r[key+"_gain"] = z[key]["gain"]
                r[key+"_lo"], r[key+"_hi"] = z[key]["ci"]
                r[key+"_sim_lo"], r[key+"_sim_hi"] = z[key]["simultaneous"]
            yield r


def rows_robust():
    for module in ["sensitivity", "flexible", "families", "diary_checked"]:
        data = read(EXTRA/(module+".json"))["results"]
        for role, r in data.items():
            if module == "sensitivity":
                entries = [(y, model, z) for y, settings in r.items() for model, z in settings.items() if "ab" in z]
            elif module == "flexible":
                entries = [(y, mode+"_"+fit, z) for mode, settings in r.items()
                           for y, members in settings.items() for fit, z in members.items()
                           if isinstance(z, dict) and "ab" in z]
            elif module == "families":
                entries = [(y, kind, dict(z[kind], n=z["n"], families=z["families"])) for y, z in r.items()
                           for kind in ["conditional", "unconditioned"] if kind in z]
            else:
                entries = [(y, mode+"_"+fit, dict(z, ab=z[fit], ci_ab=z.get(fit+"_ci", [None, None])))
                           for mode, settings in r.items() for y, z in settings.items() if "corrected" in z
                           for fit in ["naive", "corrected"]]
            for y, name, z in entries:
                if z.get("families", 0) < 100:
                    continue
                a, b = z.get("ci_ab", [None, None])
                yield dict(role=role, module=module, endpoint=y, model=name, families=z["families"],
                           n=z["n"], ab=z["ab"], lo=a, hi=b, a=z.get("a"), b=z.get("b"),
                           joint=z.get("joint"), holm=z.get("holm", z.get("holm_endpoints")),
                           reliability=z.get("reliability"), exposure=z.get("x"), mediator=z.get("m"))


def rows_transfer():
    for role, tests in read(EXTRA/"transfer.json")["results"].items():
        for x, by_y in tests.items():
            for y, t in by_y.items():
                if t["families"] < 100:
                    continue
                for mode in ["original", "baseline", "change"]:
                    z = t[mode]
                    yield dict(role=role, exposure=x, endpoint=y, model=mode, families=t["families"], n=t["n"],
                               estimand=("a" if y == "delta" else "ab"), value=z["value"], lo=z["ci"][0],
                               hi=z["ci"][1], a=z["a"], b=z.get("b"), p=z["p"], holm=z["holm"])


def tables():
    sources = dict(fixed=rows_fixed, contrasts=rows_pairs, temporal=rows_future, prediction=rows_prediction,
                   sensitivity=rows_robust, transfer=rows_transfer)
    result = {k: list(f()) for k, f in sources.items()}
    for name, rows in result.items():
        check(rows and all(r.get("families", 100) >= 100 for r in rows), "table disclosure "+name)
    check(len(result["fixed"]) == 72, "missing fixed comparisons")
    check({r["module"] for r in result["sensitivity"]} == {"sensitivity", "flexible", "families", "diary_checked"},
          "incomplete sensitivity tables")
    return result


def as_csv(rows):
    names = dict.fromkeys(k for r in rows for k in r.keys())
    out = io.StringIO()
    f = csv.DictWriter(out, fieldnames=names, lineterminator="\n")
    f.writeheader()
    f.writerows(rows)
    return out.getvalue().encode("utf8")


def one(rows, **values):
    r = [q for q in rows if all(q[k] == v for k, v in values.items())]
    check(len(r) == 1, "missing or duplicate estimate "+str(values))
    return r[0]


def paper_blocks(tables):
    rows = {k: [] for k in ["visit", "temporal", "contrast", "prediction", "changes"]}

    def add(k, group, name, r, a, lo, hi):
        check(r["families"] >= 100 and 0 < r["families"] <= r["n"], "support")
        check(lo < hi, "interval")
        rows[k].append(dict(group=group, endpoint=name, n=r["n"], estimate=f"{a:.4f}", lo=f"{lo:.4f}", hi=f"{hi:.4f}"))

    for role, group in [("reserved", "R"), ("outside", "O")]:
        for name in [*PANEL, "tag492", "sleepHR", "mag"]:
            z = one(tables["fixed"], role=role, panel="visit" if name in PANEL else "selected", alias=name)
            add("visit", group, name, z, z["ab"], z["ab_lo"], z["ab_hi"])
            r = one(tables["prediction"], role=role, endpoint=name)
            add("prediction", group, name, r, r["score_gain"], r["score_sim_lo"], r["score_sim_hi"])
        for name in PANEL[3:]:
            z = one(tables["contrasts"], role=role, endpoint=name)
            add("contrast", group, name, z, z["gap"], z["gap_sim_lo"], z["gap_sim_hi"])
    for model in ["complete", "adjusted", "change"]:
        for name in ["fatmass", "vat", "bmi", "waist", "sos", "sleepHR"]:
            r = one(tables["temporal"], role="all", endpoint=name, module="future", model=model)
            add("temporal", model, name, r, r["value"], r["lo"], r["hi"])
    for x in ["fiber", "upf"]:
        for mode in ["original", "baseline", "change"]:
            for name in ["delta", "fatmass", "meanCGM"]:
                r = one(tables["transfer"], role="holdouts", exposure=x, endpoint=name, model=mode)
                add("changes", x+"_"+mode, name, r, r["value"], r["lo"], r["hi"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", choices=["visit", "temporal", "contrast", "prediction", "changes", "signed"])
    ap.add_argument("--output", type=Path, default=WORK/"paper")
    args = ap.parse_args()
    t = tables()
    blocks = paper_blocks(t)
    if args.show:
        if args.show == "signed":
            for r in t["contrasts"]:
                if r["role"] == "discovery":
                    continue
                print("%-9s %-8s n%d F%d y%+.5f cgm%+.5f gap %.5f [%.5f,%.5f] minus [%.5f,%.5f] plus [%.5f,%.5f] %s" %
                      tuple(r[k] for k in ("role", "endpoint", "n", "families", "target", "anchor", "gap",
                            "gap_sim_lo", "gap_sim_hi", "minus_sim_lo", "minus_sim_hi",
                            "plus_sim_lo", "plus_sim_hi", "larger")))
        else:
            z = as_csv(blocks[args.show])
            print(z.decode(), end="")
            print("SHA256", hashlib.sha256(z).hexdigest())
        return
    ou = args.output.resolve()
    check(ou.is_relative_to(WORK.resolve()) and not ou.is_relative_to(STUDY), "use a private work subdirectory")
    files = {}
    for tier, label in [(t, "table"), (blocks, "plot")]:
        for k, rows in tier.items():
            files[label+"_"+k+".csv"] = as_csv(rows)
    digest = {key: hashlib.sha256(val).hexdigest() for key, val in files.items()}
    ou.mkdir(parents=True, exist_ok=True)
    for name, buf in files.items():
        path = ou/name
        if path.exists():
            check(path.read_bytes() == buf, "previous table differs, select another --output")
        else:
            with path.open("xb") as f:
                f.write(buf)
        check(sha(path) == digest[name], "writing error")
        print(name, len(buf.splitlines())-1, digest[name])
    print("EVIDENCE COMPLETE", sha(STUDY/"evidence.py"))


if __name__ == "__main__":
    main()
