"""Attrition, paired adjustment contrasts and follow-up composition. Exploratory only."""
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from flexible import fold_ids
from inventory import FAM, STUDY, check, sha, write
from layers import BEHAV, EXTRA, MED, joined, subset
from longitudinal import AXES, ordered_frame
from paths import clipped, design, gram_fit, grouped, orthogonal
from scores import confounders

ENDPOINTS = ("fatmass", "ratio", "lean", "vat", "bmi", "waist", "sos", "sleepHR")
ROLES = ("holdouts", "all")


def composition(d):
    d = d.copy()
    for k in ("base_", "wave2_"):
        ok = (d[k+"lean_date"].eq(d[k+"fatmass_date"]) &
              d[k+"lean"].gt(0) & d[k+"fatmass"].gt(0))
        d[k+"ratio"] = np.log(d[k+"fatmass"].where(ok)/d[k+"lean"].where(ok))
        d[k+"ratio_date"] = d[k+"fatmass_date"].where(ok)
    return d


def fitted_prob(t, x, m, more, groups, seed):
    """Use baseline data only to model presence of a qualifying second phenotype."""
    f = fold_ids(groups, seed)
    pred = np.zeros(len(f))
    label = t.level.to_numpy(int)
    base = t[[x, m, "y0", "events", "gut_lag"]].to_numpy(float)
    raw = t[[*BEHAV, *MED, *more]].to_numpy(float)
    for j in range(5):
        tr = f != j
        c = confounders(t, tr)
        z = np.column_stack([c, clipped(base, tr), raw])
        w = StandardScaler().fit(z[tr]).transform(z)
        check(len(np.unique(label[tr])) == 2, "attrition support")
        model = LogisticRegression(C=.1, max_iter=1500, solver="lbfgs").fit(w[tr], label[tr])
        check(model.n_iter_.max() < 1500, "propensity convergence")
        pred[~tr] = model.predict_proba(w[~tr])[:, 1]
    check(np.all((pred > 0) & (pred < 1)), "invalid probabilities")
    return pred


def balance(t, x, m, more, seed):
    g = pd.factorize(t[FAM])[0]
    keep = t.level.to_numpy(bool)
    p = fitted_prob(t, x, m, more, g, seed)
    w = 1/np.maximum(.10, p[keep])
    f = confounders(t, np.ones(len(t), bool))
    a = np.column_stack([f, clipped(t[[x, m, "y0", "events", "gut_lag"]].to_numpy(float)),
                         t[[*BEHAV, *MED, *more]].to_numpy(float)])
    # Focus balance diagnostics on features with adequate variation.
    sd = a.std(0)
    a = (a[:, sd > .05]-a[:, sd > .05].mean(0))/sd[sd > .05]
    stats = dict(eligible=len(t), retained=int(keep.sum()), auc=float(roc_auc_score(keep, p)),
                 capped=float(np.mean(w == 10)), effective=float(w.sum()**2/(w@w)),
                 baseline_max_smd=float(np.abs(a[keep].mean(0)).max()),
                 weighted_max_smd=float(np.abs(np.average(a[keep], 0, weights=w)).max()),
                 propensity=np.quantile(p, [.01, .25, .5, .75, .99]).tolist())
    return w, stats


def samples(q, v, g, weight, draws, seed):
    c = np.column_stack([np.ones(len(v)), orthogonal(q-q.mean(0))*np.sqrt(len(v))])
    check(c.shape[1] == q.shape[1] and np.all(weight > 0), "weights and intercept")
    z = np.column_stack([c, v])
    groups, size = int(g.max()+1), z.shape[1]
    j, k = np.triu_indices(size)
    b = grouped(weight[:, None]*z[:, j]*z[:, k], g, groups)
    rng = np.random.default_rng(seed)
    pts = []
    for start in range(0, draws, 128):
        w = rng.multinomial(groups, np.ones(groups)/groups, size=min(128, draws-start))
        if start == 0:
            w = np.vstack([np.ones(groups), w])
        gram = np.zeros((len(w), size, size))
        gram[:, j, k] = gram[:, k, j] = w@b
        pts.append(gram_fit(gram, q.shape[1])["ab"])
    return np.vstack(pts)


def assessment(d, name, more, seed, draws):
    x, m = AXES.get(name, ("fiber", "gut_fiber"))
    t = ordered_frame(d, name)
    t = t.loc[t["start"] & t["last"].lt(t.gut_date)].dropna(subset=[x, m, "events", "gut_lag"])
    u = t.loc[t.level]
    if u[FAM].nunique() < 100 or t.loc[~t.level, FAM].nunique() < 100:
        return dict(status="low support")
    weight, stats = balance(t, x, m, more, seed)
    stats.update(families=int(u[FAM].nunique()), seed=seed, draws=draws)
    for label, w in [("complete", np.ones(len(u))), ("weighted", weight)]:
        rows = {}
        for adjust, outcomes in [(False, ["y2", "dy"]), (True, ["y2"])]:
            cov = [*more, "y0"] if adjust else more
            s, q, v, g, _ = design(u, x, m, outcomes, extra=cov)
            check(s.index.equals(u.index), "attrition analysis people")
            b = samples(q, v, g, w, draws, seed)
            if adjust:
                rows["adjusted"] = b[:, 0]
            else:
                rows["level"], rows["change"] = b.T
        rows["shift"] = rows["adjusted"]-rows["level"]
        stats[label] = {}
        alpha = .025/(len(ENDPOINTS)*2)
        for k, v in rows.items():
            stats[label][k] = dict(estimate=float(v[0]), ci=np.quantile(v[1:], [.025, .975]).tolist(),
                                    simultaneous=np.quantile(v[1:], [alpha, 1-alpha]).tolist())
    return stats


def main():
    start = time.monotonic()
    dest = EXTRA/"attrition.json"
    check(not dest.exists(), "already analysed")
    data = composition(joined())
    results = {}
    for j, role in enumerate(ROLES):
        d, more = subset(data, role)
        rows = results[role] = {}
        for i, name in enumerate(ENDPOINTS):
            z = rows[name] = assessment(d, name, more, 867810+j*50+i, 4999)
            if "weighted" not in z:
                print(role, name, z["status"])
                continue
            a, b = z["complete"], z["weighted"]
            print("%-8s %-9s %d/%d eff%.0f capped%.3f SMD%.3f->%.3f level%+.4f adj%+.4f ipw%+.4f [%+.4f,%+.4f] change%+.4f shift%+.4f [%+.4f,%+.4f]" % (
                role, name, z["retained"], z["eligible"], z["effective"], z["capped"], z["baseline_max_smd"],
                z["weighted_max_smd"], a["level"]["estimate"], a["adjusted"]["estimate"], b["adjusted"]["estimate"],
                *b["adjusted"]["ci"], b["change"]["estimate"], b["shift"]["estimate"],
                *b["shift"]["simultaneous"]), flush=True)
    write(dest, dict(results=results, elapsed=time.monotonic()-start, code=sha(STUDY/"attrition.py")))
    print("ATTRITION COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
