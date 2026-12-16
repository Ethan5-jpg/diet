"""Discovery-defined lipid groups, fixed-weight class averages and profile ablations.

Exploratory extension after the full sweep. The complete-link cut and lipid class
checks are fixed in code before calculating the new evaluation comparisons.
    python -B profiles/lipid_sets.py
"""
from collections import defaultdict
import itertools
import os
from pathlib import Path

import sweep as s
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from inventory import FAM, WORK, check, sha, write
from lipid_family import norm, PRIOR
from paths import adjusted, clipped, zscore
from scores import confounders

CUT = .60
TARGET = WORK/"lipid_sets"
VARIANTS = ("all", "minus_prior", "minus_top", "minus_tag", "minus_fa", "minus_both",
            "tag_only", "fa_only", "split1", "split2")


def species(k):
    check(k.startswith("lipid:"), "lipid namespace")
    return k.split(":", 1)[1].split("_")[0]


def sets(train, cut=CUT):
    """Group positively correlated measurements within a class. Entirely blind to diet."""
    y = train.loc[train.notna().any(axis=1)]
    families = defaultdict(list)
    for k in sorted(y.columns):
        if y[k].notna().mean() >= .70 and y[k].count() >= 200 and y[k].nunique() >= 10:
            families[species(k)].append(k)
    groups = {}
    for key, cols in families.items():
        if len(cols) < 2:
            continue
        groups["mean_"+key] = tuple(cols)
        r = y[cols].corr(method="spearman", min_periods=200).fillna(0.).to_numpy()
        dist = np.clip(1-(r+r.T)/2, 0, 2)
        np.fill_diagonal(dist, 0.)
        lab = fcluster(linkage(squareform(dist), method="complete"), t=1.-cut, criterion="distance")
        idx = sorted(tuple(a for k,a in enumerate(cols) if lab[k] == i) for i in set(lab))
        for j, members in enumerate(idx):
            if 2 <= len(members) < len(cols):
                u = [cols.index(k) for k in members]
                check(np.min(r[np.ix_(u,u)]) >= cut-1.e-10, "positive rank-correlation threshold")
                groups[f"cluster_{key}_{j}"] = members
    return groups


def ranked_groups(train, obs, groups):
    """Normal scores relative to the discovery distribution. Zero is an observed value."""
    cols = sorted(set(itertools.chain.from_iterable(groups.values())))
    check(not len(train.index.intersection(obs.index)), "overlapping samples")
    a = pd.concat([train[cols],obs[cols]],axis=0,verify_integrity=True)
    transformed = norm(a, a.index.isin(train.index), ranked=True).loc[obs.index]
    out = {}
    for label, keys in groups.items():
        z = transformed[list(keys)]
        f = z.notna().mean(axis=1).to_numpy()
        m = z.mean(axis=1).to_numpy()
        out[label] = (np.where(f >= .80, m, np.nan), f)
    return out


def partition(names, coeff):
    """Split by alternating discovery loading within class. Never inspect evaluation values."""
    k = [species(n) for n in names]
    tag = np.array([c == "tag" for c in k])
    fa = np.array([c == "fa" for c in k])
    old = np.array([n.startswith("lipid:tag_") and n.rsplit("_", 1)[-1] in PRIOR for n in names])
    top = int(np.argmax(np.abs(coeff)))
    split = np.zeros(len(k), bool)
    for j,g in enumerate(sorted(set(k))):
        ix = sorted([i for i,c in enumerate(k) if c == g], key=lambda i:(-abs(coeff[i]), names[i]))
        split[ix[j%2::2]] = True
    groups = dict(all=np.ones(len(k), bool), minus_prior=~old, minus_top=np.arange(len(k)) != top,
                  minus_tag=~tag, minus_fa=~fa, minus_both=~(tag|fa), tag_only=tag, fa_only=fa,
                  split1=split, split2=~split)
    check(tuple(groups) == VARIANTS and all(u.any() for u in groups.values()), "empty class")
    return groups


def panel(d, raw, recipe):
    names, limits = recipe[:2]
    mat, cov = s.scale_apply(raw[list(names)].to_numpy(float), limits)
    kind = np.array([species(k) for k in names])
    finite = np.isfinite(raw[list(names)].to_numpy(float))
    coverage = np.column_stack([finite[:, a].mean(1) for a in (kind=="tag", kind=="fa",
                                                              ~np.isin(kind, ["tag","fa"]))])
    keep = (cov >= .80) & (coverage >= .60).all(1)
    check(d.index.equals(raw.index), "lipid ordering")
    return mat, coverage, keep


def fit_variants(d, train, x, recipe):
    check(d.role.eq("discovery").all(), "holdout in discovery")
    names, limits, full, _ = recipe
    selection = partition(names, full)
    v, frac, keep = panel(d, train, recipe)
    use = keep & d[[x,"gut_"+x]].notna().all(1).to_numpy()
    t = d.loc[use]
    check(t[FAM].nunique() >= 200, "discovery support")
    diet,m = zscore(clipped(t[[x,"gut_"+x]].to_numpy(float))).T
    c = np.column_stack([confounders(t,np.ones(len(t),bool)), t[s.FOLD].to_numpy(float), frac[use], diet])
    b = np.zeros((len(names),len(selection)))
    for j,k in enumerate(selection):
        ix = selection[k]
        b[ix,j] = s.ridge_direction(v[use][:,ix], m, c)
    check(np.linalg.norm(b,axis=0).min() > 1.e-10, "zero profile")
    return b, len(t), {k:int(ix.sum()) for k,ix in selection.items()}


def train_profiles(d, y):
    base = s.learn(d, y, ["lipid"])
    fits, info = {}, {}
    for x in s.X_NAMES:
        spec = base["lipid",x]
        b,n,counts = fit_variants(d,y,x,spec)
        fits[x]=(spec,b)
        info[x] = dict(n=n,counts=counts)
    return fits, info


def test_one(d, raw, tr, groups, fits):
    valid = s.common_rows(d)
    m, z = [], []
    for k,(v,frac) in ranked_groups(tr,raw,groups).items():
        use = valid & np.isfinite(v)
        m.extend(s.block(d.loc[use], v[use,None], ["lipid:"+k], False,s.X_NAMES,frac[use]))
    for x,(recipe,b) in fits.items():
        v,f,keep = panel(d,raw,recipe)
        use = valid & keep
        z.extend(s.block(d.loc[use], v[use]@b, ["lipid:"+k for k in VARIANTS],False,[x],f[use]))
    return [pd.DataFrame(a, columns=s.COLS+s.NUM) for a in [m,z]]


def combine(names, a, b, directed):
    r = s.combine(["lipid:"+k for k in names],a,b,profile=directed)
    # The extension has two test families. Only the stricter two-group statistic is used.
    r = r.drop(columns=[k for k in r if "meta" in k or k=="rep_all"])
    r["corrected"] = np.minimum(1.,2.*adjusted(r.rep))
    if directed:
        for suffix in ("r","o"):
            counts = r.groupby("x")["n_"+suffix].nunique()
            check(counts.max() <= 1, "different participants across lipid variants")
    return r


def data_load():
    check(s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"], "sweep version")
    d = s.joined()
    tr = d.loc[d.role.eq("discovery")]
    y = s.training_panel(tr).filter(regex="^lipid:")
    names = list(y)
    held, n, taxa = s.evaluation_scores(d)
    yy = s.assemble(held, names)[names]
    return tr, y, held, yy


def present(a, b, groups):
    for z in (a,b):
        check(np.allclose(z.corrected, np.minimum(1.,2.*adjusted(z.rep))), "correction")
        print("PANEL",len(z),int(z.available.sum()),"hits",int((z.corrected < .05).sum()))
        for (method, model), q in z.groupby(["method","model"]):
            print(method,model,"pass",int((q.corrected < .05).sum()))
            for row in q.loc[q.available].sort_values("rep").head(5).itertuples():
                print(row.x,row.endpoint[6:],"n%d/%d %+.5f %+.5f p%.3g" %
                      (row.n_r, row.n_o, row.ab_r, row.ab_o, row.corrected))
    for key, cols in groups.items():
        if "cluster_fa_" in key or key.endswith("_fa"):
            print(key, len(cols), [k[6:] for k in cols])


def main():
    os.umask(0o077)
    check(not TARGET.exists(), "use new workspace")
    tr,y,d,yy=data_load()
    groups=sets(y)
    fits,info=train_profiles(tr,y)
    check(all(len(spec[0])>5 for spec,_ in fits.values()), "features")
    print("GROUPS",len(groups),{k:len(v) for k,v in groups.items()},flush=True)
    print("PROFILE",info,flush=True)
    frames=[]
    for role in s.EVAL:
        use = d.role.eq(role)
        frames.append(test_one(d.loc[use],yy.loc[use],y,groups,fits))
    a=combine(groups,frames[0][0],frames[1][0],False)
    b=combine(VARIANTS,frames[0][1],frames[1][1],True)
    present(a,b,groups)
    TARGET.mkdir(mode=0o700)
    receipt=dict(source=sha(Path(__file__)),base=s.check_dirs(),groups=groups,profiles=info)
    for key,frame in [("classes",a),("ablation",b)]:
        p=TARGET/(key+".parquet")
        frame.to_parquet(p,index=False)
        receipt[key]=sha(p)
    write(TARGET/"checks.json",receipt)
    print("LIPIDS VERIFIED",sha(TARGET/"checks.json"))


if __name__ == "__main__":
    main()
