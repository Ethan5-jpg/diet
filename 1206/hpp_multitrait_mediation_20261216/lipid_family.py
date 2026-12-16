"""Check one serum TAG annotation against other TAG profiles. Exploratory."""
import re
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri

from body_score import ROLES, XS, augment
from breadth import load_group
from inventory import FAM, STUDY, check, sha, write
from layers import BEHAV, EXTRA, MED, joined
from paths import adjusted, bootstrap, design, many
from transfer import abundance

PRIOR = {"49:2", "50:0", "51:1"}
GROUPS = ["otherTAG", "lowerTAG", "higherTAG"]
MAIN = ["tag492", "ln492", *GROUPS, "difference"]
Y = [*MAIN, "given_others"]
COV = ["bmi", "height", "waist", "protein", "carb", "sodium", "events"]
SCORES = ["original", "constrained"]


def targets(data):
    a = load_group("lipid", data)
    keep = [n for n in a if re.fullmatch(r"lipid:tag_\d+:\d+", n)]
    t = a[keep].rename(columns=lambda k: k.split("_")[-1])
    check(len(t.columns) == 78 and np.allclose(t["49:2"], data.tag492, equal_nan=True), "TAG validation")
    check(not (t < 0).any().any(), "invalid measurement")
    return t


def norm(a, training, ranked):
    if not ranked:
        x = np.log(a.where(a > 0))
        mean = x.loc[training].mean()
        sd = x.loc[training].std(ddof=1)
        check((sd > 0).all(), "log-scale dispersion")
        return (x-mean)/sd
    z = pd.DataFrame(index=a.index)
    for k in a:
        ref = np.sort(a.loc[training, k].dropna().to_numpy(float))
        v = a[k].to_numpy(float)
        n = np.searchsorted(ref, v, "left")+np.searchsorted(ref, v, "right")
        z[k] = ndtri((n+1)/(2.*(len(ref)+1.)))
    return z.where(a.notna())


def profiles(tag, training, cut=.80, ranked=False):
    check(tag.index.is_unique and training.index.equals(tag.index), "lipid alignment")
    tr = training & tag.notna().any(axis=1)
    adequate = tag.loc[tr].gt(0).mean()
    names = [k for k in tag if k not in PRIOR and adequate[k] >= cut]
    sizes = {k: tuple(map(int, k.split(":"))) for k in names}
    clusters = {GROUPS[0]: names, GROUPS[1]: [k for k, (c, u) in sizes.items() if c <= 50 and u <= 3],
                GROUPS[2]: [k for k, (c, u) in sizes.items() if c >= 54 and u >= 5]}
    check(min(map(len, clusters.values())) >= 3, "TAG group too small")
    z = norm(tag[names], tr, ranked)
    out = pd.DataFrame(index=tag.index)
    out["ln492"] = np.log(tag["49:2"].where(tag["49:2"] > 0))
    for k, members in clusters.items():
        use = z[members]
        out[k] = use.mean(axis=1).where(use.notna().mean(1) >= .80)
    out["difference"] = out.lowerTAG-out.higherTAG
    return out, clusters


def evaluate(t, x, m, cov, draws, seed):
    extra = [*COV, next(k for k in XS if k != x)] if cov else []
    if cov == "prior":
        extra += ["prior_logtg"]
    raw = t[BEHAV+MED].to_numpy(float) if cov else None
    results = {}
    for given in (False, True):
        ys = ["ln492"] if given else MAIN
        cols = extra+["otherTAG"] if given else extra
        u, q, v, g, _ = design(t, x, m, ys, extra=cols, c_more=raw)
        check(u.index.equals(t.index), "different participants")
        r = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
        b = bootstrap(q, v, g, draws, seed)["ab"] if draws else None
        for j, lab in enumerate(ys):
            name = "given_others" if given else lab
            results[name] = dict(n=len(t), families=int(g.max()+1), a=float(r["a"]), b=float(r["b"][j]),
                                 ab=float(r["ab"][j]), total=float(r["total"][j]), joint=float(r["joint"][j]))
            if draws:
                results[name]["ci"] = np.quantile(b[:, j], [.025, .975]).tolist()
    return results


def estimate(d, style, seed):
    results = {}
    for j, role in enumerate(ROLES):
        t = d.loc[d.role.eq(role)].dropna(subset=[*COV, *XS, *MAIN, *BEHAV, *MED])
        t = t.assign(prior_logtg=np.log(t.prior_tg.where(t.prior_tg > 0)))
        if style == "prior":
            t = t.dropna(subset=["prior_logtg"])
        f = int(t[FAM].nunique())
        rows = results[role] = {}
        if f < 100:
            print(style, role, "low support")
            continue
        print(style, role, len(t), f, "raw corr %.3f" % t.ln492.corr(t.otherTAG), flush=True)
        keys = ([("main", False), ("full", True)] if style == "primary" else
                [("prior", "prior")] if style == "prior" else [("full", True)])
        for x in XS:
            for name in SCORES:
                m = "gut_"+x if name == "original" else x+"_constrained"
                for mode, cov in keys:
                    prefix = x+"_"+name+"_"+mode+"_"
                    estimates = evaluate(t, x, m, cov, 2499 if style in ("primary", "prior") else 0, seed+j)
                    rows.update({prefix+k: r for k, r in estimates.items()})
    return results


def correct(r, count):
    keys = sorted(set().union(*(set(z) for z in r.values())))
    check(len(keys) <= count, "lipid comparisons")
    for data in r.values():
        check(len(data) in (0, count), "missing lipid comparisons")
        h = adjusted([row["joint"] for row in data.values()], size=count)
        for row, p in zip(data.values(), h, strict=True):
            row["holm"] = float(p)
    common = []
    for k in keys:
        a, b = (r[name].get(k) for name in ROLES)
        same = a and b and all(a[f]*b[f] > 0 for f in ["a", "b"])
        common.append(max(a["joint"], b["joint"]) if same else 1.)
    return dict(zip(keys, adjusted(common, size=count).tolist(), strict=True))


def main():
    dest = EXTRA/"lipid_family.json"
    check(not dest.exists(), "TAG check already present")
    start = time.monotonic()
    d = joined()
    tag = targets(d)
    ready = d.dropna(subset=["gut_fiber", "gut_upf", *XS])
    s, n = augment(ready, abundance(ready)[0])
    results = {}
    print("columns", Y)
    for j, (label, cut, rank) in enumerate([("primary", .80, False), ("prior", .80, False),
                                            ("rank", .80, True), ("dense", .90, False)]):
        h, groups = profiles(tag, d.role.eq("discovery"), cut, rank)
        print(label, "cluster sizes", [len(v) for v in groups.values()])
        r = estimate(s.join(h), label, 102525+10*j)
        common = correct(r, 56 if label == "primary" else 28)
        results[label] = dict(roles=r, common=common, groups=groups)
        for role in ROLES:
            for k in r[role]:
                if k.startswith("upf_") and k.endswith("_tag492"):
                    stem = k.removesuffix("tag492")
                    print(label, role[0], stem, np.round([r[role][stem+y]["ab"] for y in Y], 4),
                          [y for y in Y if common[stem+y] < .05], flush=True)
        print(label, "common", sum(v < .05 for v in common.values()))
    write(dest, dict(results=results, code=sha(STUDY/"lipid_family.py"), training=n,
                     elapsed=time.monotonic()-start))
    print("LIPID FAMILY COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
