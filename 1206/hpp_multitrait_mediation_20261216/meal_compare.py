"""Use archived meal definitions, the qualifying W14 connection and one analysis row per person."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from inventory import FAM, KEY, PID, RAW, STUDY, check, read, sha, write
from layers import EXTRA, joined, subset
from paths import adjusted, bootstrap, design, many

BASE = STUDY.parent/"hpp_meal_partition_20261206"
ROOT = EXTRA/"meals"
FILES = {"prepare_meals.py": "1d3850d38ef2aabd01b36c876fc7e7d2bf5cd79eec3cdf1a370ef6a4cb0ddd97",
         "hppmeal/cgm.py": "6232d8208f1a89d1f76476de72bfbbe735074bac984444157e879e3de5984fb7",
         "config/default.json": "7e3698d6200e48c9c4edc9c8a2869a29cb661a5e6e0c2cf08be2cafe080b03e4"}
DIETS = ["fiber", "upf"]
YS = ["fatmass", "meanCGM", "pre", "net", "post", "net_sd", "day_net"]
FOOD = ["hour_sin", "hour_cos", "log_energy", "log_gap", "carb", "protein", "fat", "fiber_density"]
DETAIL = ["meal_"+k for k in FOOD]+["log_meals", "log_meal_days"]
ROLES = ["reserved", "outside", "holdouts"]


def load_source(ref):
    files = {k: BASE/k if k == "prepare_meals.py" else ref/k for k in FILES}
    check(all(sha(files[k]) == v for k, v in FILES.items()), "archived meal files")
    def module(name, path):
        spec = spec_from_file_location(name, path)
        out = module_from_spec(spec)
        spec.loader.exec_module(out)
        return out
    old = module("meal_hpp_archived", files["prepare_meals.py"])
    cgm = module("meal_window_hpp", files["hppmeal/cgm.py"])
    cfg = json.loads(files["config/default.json"].read_bytes())
    check(all(cfg[key] == v for key, v in old.STAGE.items()), "meal protocol")
    return old, cgm, cfg


def reduce_person(rows):
    if not rows:
        return None
    t = pd.DataFrame(rows)
    check(len(t) >= 5 and t.day.nunique() >= 3 and t[PID].nunique() == 1, "not one qualified person")
    check(np.isfinite(t[[*FOOD, "net_mean", "baseline_glucose"]].to_numpy(float)).all(), "invalid meal")
    net = t.net_mean
    z = dict(meals=len(t), meal_days=t.day.nunique(), log_meals=np.log(len(t)), log_meal_days=np.log(t.day.nunique()),
             pre=t.baseline_glucose.mean(), net=net.mean(), post=(t.baseline_glucose+net).mean(), net_sd=net.std(),
             day_net=t.groupby("day").net_mean.mean().mean(), meal_begin=t.day.min(), meal_end=t.day.max())
    z.update({"meal_"+k: t[k].mean() for k in FOOD})
    z[PID] = t[PID].iloc[0]
    return z


def collect(d, source):
    old, cgm, cfg = source
    people = d.loc[d.role.isin(ROLES[:2])].dropna(
        subset=["connection_id", "meanCGM", "device", "gut_fiber", "gut_upf", *DIETS])
    cc = [*KEY, "connection_id", "cgm_time_series"]
    idx = read(RAW/"cgm/cgm.parquet", cc, people).dropna(subset=cc).drop_duplicates()
    idx["selected"] = idx.connection_id.astype("string")
    keep = people[KEY+["connection_id"]].reset_index(drop=True).rename(columns={"connection_id": "selected"})
    keep["selected"] = keep.selected.astype("string")
    index = idx.merge(keep, on=KEY+["selected"], validate="one_to_one")
    check(len(index) == len(people), "W14 CGM connection coverage")
    by = dict(tuple(index[cc].groupby(PID)))
    terms = [*KEY, "collection_timestamp", "food_id", "weight_g", *old.NUTRIENTS]
    food = read(RAW/"diet_logging/diet_logging_events.parquet", terms, people)
    food = food.merge(keep[KEY], on=KEY, validate="many_to_one").drop_duplicates(terms)
    jobs = ((pid, by[pid], t) for pid, t in food.groupby(PID, sort=True))
    worker = partial(old.link_person, root=RAW, cfg=cfg, cgm=cgm)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, (meals, _) in enumerate(pool.map(worker, jobs), 1):
            v = reduce_person(meals)
            if v is not None:
                rows.append(v)
            if j % 400 == 0:
                print("meal links", j, len(rows), flush=True)
    z = pd.DataFrame(rows)
    check(z[PID].is_unique and z[PID].isin(people.index).all(), "participants")
    return z


def assemble(data, ref):
    source = load_source(ref)
    folder = ROOT/"population.parquet"
    audit = ROOT/"population.json"
    if not audit.exists():
        z = collect(data, source)
        z.to_parquet(folder, index=False)
        write(audit, dict(sha256=sha(folder), code=sha(STUDY/"meal_compare.py"), files=FILES))
    r = json.loads(audit.read_bytes())
    check(r["sha256"] == sha(folder) and r["code"] == sha(STUDY/"meal_compare.py") and r["files"] == FILES,
          "population changed")
    t = data.join(pd.read_parquet(folder).set_index(PID, verify_integrity=True), how="inner")
    check(t.role.isin(ROLES[:2]).all() and t.meals.ge(5).all() and t.meal_days.ge(3).all(), "population")
    for role, v in t.groupby("role"):
        print(role, "meal participants", len(v), int(v.meals.sum()), flush=True)
    return t.dropna(subset=[*YS, *DETAIL, "fiber", "upf", "gut_fiber", "gut_upf", "device"])


def fit(d, role, seed, draws=4999):
    t, more = subset(d, role)
    nf = int(t[FAM].nunique())
    check(nf >= 100, "insufficient meal data")
    estimates, groups, cube = {}, [], []
    for x in DIETS:
        for label, cov in [("main", more), ("detail", more+DETAIL)]:
            u, q, v, g, _ = design(t, x, "gut_"+x, YS, device=True, extra=cov)
            check(u.index.equals(t.index), "different meals")
            r = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
            b = bootstrap(q, v, g, draws, seed)["ab"]
            stem = x+"_"+label
            groups.append(stem)
            cube.append(np.vstack([r["ab"], b]))
            for j, y in enumerate(YS):
                estimates[stem+"_"+y] = dict(a=float(r["a"]), b=float(r["b"][j]), ab=float(r["ab"][j]),
                                               ci=np.quantile(b[:, j], [.025, .975]).tolist(),
                                               joint=float(r["joint"][j]))
    for r, p in zip(estimates.values(), adjusted([r["joint"] for r in estimates.values()], size=28), strict=True):
        r["holm"] = float(p)
    all_y = np.stack(cube, 1)
    fat, glucose = all_y[:, :, :1], all_y[:, :, 1:]
    gap = np.abs(fat)-np.abs(glucose)
    signed = np.stack([fat-glucose, fat+glucose], axis=-1)
    b, pt = signed[1:], signed[0]
    se = b.std(0, ddof=1)
    crit = np.quantile(np.max(np.abs(b-pt)/np.maximum(se, 1.e-9), axis=(1, 2, 3)), .95)
    lower, upper = pt-crit*se, pt+crit*se
    check(pt.size == 48, "number of contrasts")
    comparisons = {}
    print(role, len(t), nf, int(t.meals.sum()), "meals, before stool", int(t.meal_end.lt(t.gut_date).sum()))
    for i, name in enumerate(groups):
        for j, y in enumerate(YS[1:]):
            lo, hi = lower[i, j], upper[i, j]
            comparisons[name+"_"+y] = dict(
                gap=float(gap[0, i, j]), ci=np.quantile(gap[1:, i, j], [.025, .975]).tolist(),
                minus=[float(lo[0]), float(hi[0])], plus=[float(lo[1]), float(hi[1])],
                larger=bool(gap[0, i, j] > 0 and (lo.min() > 0 or hi.max() < 0)))
        print("%-13s" % name, all_y[0, i].round(5), "larger",
              [y for y in YS[1:] if comparisons[name+"_"+y]["larger"]], flush=True)
        v = estimates[name+"_net"]
        h = comparisons[name+"_net"]
        print("   net [%+.4f,%+.4f] H%.3g vs fat gap%+.4f minus [%+.4f,%+.4f] plus [%+.4f,%+.4f]" % (
            *v["ci"], v["holm"], h["gap"], *h["minus"], *h["plus"]))
    return dict(n=len(t), families=nf, meals=int(t.meals.sum()), seed=seed, draws=draws, estimates=estimates,
                contrasts=comparisons, critical=float(crit), meals_before_stool=int(t.meal_end.lt(t.gut_date).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default=BASE/"reference", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    ROOT.mkdir(exist_ok=True)
    dest = EXTRA/"meal_compare.json"
    check(not dest.exists(), "meal comparison already present")
    z = assemble(joined(), args.reference)
    print("observed columns", YS)
    results = {k: fit(z, k, 92041+j) for j, k in enumerate(ROLES)}
    write(dest, dict(results=results, code=sha(STUDY/"meal_compare.py"), files=FILES,
                     people=sha(ROOT/"population.parquet"), elapsed=time.monotonic()-start))
    print("MEAL COMPARISON COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
