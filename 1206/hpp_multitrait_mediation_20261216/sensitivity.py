"""Stress-test the retained visit associations. Exploratory, keep all variants."""
import json
import time

import numpy as np

from features import load
from inventory import FAM, PID, STUDY, WORK, check, sha, write
from layers import BEHAV, EXTRA, MED, joined
from paths import adjusted, path
from prediction import DEVICE, ORDERS
from scores import fit_scores

TARGETS = ("meanCGM", "daySD", "dayCV", "bmi", "waist", "fatmass", "vat", "sos",
           "tag492", "sleepHR", "mag", "lyingDBP", "mfdfa")
OPTIONS = dict(eps_low=dict(eps=1.e-7), eps_high=dict(eps=1.e-5), prevalent=dict(support=.20),
               light=dict(penalty=.25), heavy=dict(penalty=4.))


def settings(d):
    """Perturb the definition of each score without reading Y during fitting."""
    data = load()
    ix = data.set_index(PID).index.get_indexer(d.index)
    check(min(ix) >= 0 and np.array_equal(data[PID].to_numpy()[ix], d.index), "profile position")
    for site in ["gut", "oral"]:
        with load(site+".npz") as z:
            check(np.array_equal(z["pid"], data[PID]), "feature order")
            a = z["ab"]
        for x in (["fiber", "upf"] if site == "gut" else ["fiber"]):
            m = site+"_"+x
            for name, kwargs in {"replay": {}, **OPTIONS}.items():
                v, _ = fit_scores(data, a, site, x, m, save=False, **kwargs)
                if name == "replay":
                    check(np.allclose(d[m], v[ix], equal_nan=True), "score replay " + m)
                else:
                    d[m+"_"+name] = v[ix]
        print("refit", site, flush=True)
    return d


def adjust(s, y, x, m):
    r = {}
    is_upf = x == "upf"
    other_x = "fiber" if is_upf else "upf"
    other_m = ("oral_" if m.startswith("oral_") else "gut_")+other_x
    block = "UPF_lower_pp" if is_upf else "density"
    site = m.split("_")[0]
    base = s.dropna(subset=[x, y, m] + (["device"] if y in DEVICE else [])).copy()
    clocks = base[site+"_lag"].between(1, 60)
    halves = base.loc[base.days.ge(6)]
    nut = ["events", "carb", "protein", "sodium", other_x]
    body = [] if y == "bmi" else ["bmi"]
    aug = base.dropna(subset=nut+body)
    h = base.loc[~base[FAM].duplicated(keep="first")]
    drug = ["rx_glucose", "rx_lipids", "rx_antibact", "rx_ppi"]
    light = base.loc[base[drug].sum(axis=1).eq(0)]
    lifestyle = base.loc[base[["ls0_na", "ls1_na", "ls3_na", "edu_na"]].sum(axis=1).eq(0)]

    def add(k, d=base, a=x, b=m, cov=(), raw=(), **opts):
        need = [a, b, *cov, *raw]
        t = d.dropna(subset=need)
        f = int(t[FAM].nunique())
        if f < 100:
            r[k] = dict(n=len(t), families=f, joint=1.)
            return
        mat = t[list(raw)].to_numpy(float) if raw else None
        r[k] = path(t, a, b, y, extra=cov, device=y in DEVICE, c_more=mat, **opts)
        r[k].update(x=a, m=b)

    add("main")
    add("rank", method="rank")
    add("unclipped", winsor=False)
    add("one_per_family", h)
    add("lag1to60", base.loc[clocks])
    add("diary10", base.loc[base.days.ge(10)])
    add("halves", halves)
    add("early", halves, a=block+"_early")
    add("late", halves, a=block+"_late")
    add("otherX", cov=[other_x])
    add("otherM", cov=[other_x, other_m])
    if is_upf:
        add("upper", a="upf_high")
    add("reports", raw=[*BEHAV, *MED], cov=["events"])
    add("ls_complete", lifestyle, raw=[*BEHAV, *MED], cov=["events"])
    add("no_flag", light)
    add("matched", aug)
    add("nutrients", aug, cov=nut)
    add("expanded", aug, cov=nut, raw=[*BEHAV, *MED])
    if body:
        add("conditional_bmi", aug, cov=nut+body, raw=[*BEHAV, *MED])
    add("shannon", b=site+"_shannon")
    add("historic", b="panel3")
    add("other_site", b=("gut" if site == "oral" else "oral")+"_"+x)
    for name in OPTIONS:
        add(name, b=m+"_"+name)
    return r


def main():
    start = time.monotonic()
    dest = EXTRA/"sensitivity.json"
    check(not dest.exists(), "sensitivity file exists")
    data = settings(joined())
    results = {}
    for role in ["reserved", "outside", "discovery"]:
        d = data.loc[data.role.eq(role)]
        r = results[role] = {}
        if role != "discovery":
            ref = json.loads((WORK/role/"replication.json").read_bytes())
            aliases = {**ref["visit"], **{y: v for (y, _, _), v in zip(ORDERS[8:], ref["selected"], strict=True)}}
        for y, x, m in ORDERS:
            if y not in TARGETS:
                continue
            z = r[y] = adjust(d, y, x, m)
            if "ab" not in z["main"]:
                print(role, y, "not supported")
                continue
            if role != "discovery":
                check(np.isclose(aliases[y]["ab"], z["main"]["ab"]), "visit replay " + y)
            print(role, y, *["%s %.4f" % (k, z[k]["ab"]) for k in [
                "main", "matched", "expanded", "conditional_bmi", "otherM", "shannon", "historic"]
                if "ab" in z.get(k, {})], flush=True)
        for k in {key for z in r.values() for key in z}:
            rows = [z[k] for z in r.values() if k in z]
            q = adjusted([t["joint"] for t in rows], size=len(TARGETS))
            for row, p in zip(rows, q, strict=True):
                row["holm_endpoints"] = float(p)
    write(dest, dict(results=results, seconds=time.monotonic()-start, code=sha(STUDY/"sensitivity.py")))
    print("SENSITIVITY COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
