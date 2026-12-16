"""Calendar overlap diagnostic for prospectively measured phenotypes. Exploratory."""
import time

import numpy as np
import pandas as pd

from attrition import ENDPOINTS, ROLES, composition, fitted_prob, samples
from inventory import FAM, STUDY, check, sha, write
from layers import BEHAV, EXTRA, MED, joined, subset
from longitudinal import AXES, ordered_frame
from paths import clipped, design
from scores import confounders


def supported(t):
    """Require both observations and non-observations within each entry quarter."""
    period = t["first"].dt.to_period("Q")
    g = t.groupby(period)["level"]
    n, k = g.transform("size"), g.transform("sum")
    return (n >= 30) & (k >= 10) & ((n-k) >= 10) & (k/n).between(.10, .90)


def calibrate(t, weight):
    period = t["first"].dt.to_period("Q")
    want = period.value_counts()
    got = period[t.level]
    s = pd.Series(weight, index=got.index)
    w = s*got.map(want).astype(float)/s.groupby(got).transform("sum")
    check(np.allclose(w.groupby(got).sum().reindex(want.index), want), "quarter weighting")
    return w.to_numpy()


def diagnostics(t, x, m, more, ws):
    c = confounders(t, np.ones(len(t), bool))
    names = ["int", "age", "age2", "sex", "sex_age", "energy", "days", "year", "sin", "cos"]
    names += ["category"+str(i) for i in range(c.shape[1]-10)]
    cols = [x, m, "y0", "events", "gut_lag"]
    other = [*BEHAV, *MED, *more]
    nm = np.array(names+cols+other)
    v = np.column_stack([c, clipped(t[cols].to_numpy(float)), t[other].to_numpy(float)])
    sd = v.std(0)
    a = (v-v.mean(0))/np.where(sd > .05, sd, np.inf)
    diag = {}
    for key, w in ws.items():
        sm = np.average(a[t.level], axis=0, weights=w)
        diag[key] = dict(ess=float(w.sum()**2/(w@w)), max_weight=float(w.max()),
                         maximum=float(np.abs(sm).max()), year_smd=float(sm[7]),
                         largest=str(nm[np.argmax(np.abs(sm))]))
    return diag


def analyse(d, name, more, seed, draws):
    x, m = AXES.get(name, ("fiber", "gut_fiber"))
    a = ordered_frame(d, name)
    a = a.loc[a.start & a["last"].lt(a.gut_date)].dropna(subset=[x, m, "events", "gut_lag"])
    t = a.loc[supported(a)].copy()
    u = t.loc[t.level].copy()
    r = dict(original=len(a), observed=int(a.level.sum()), target=len(t), retained=len(u),
             families=int(u[FAM].nunique()), quarters=int(t["first"].dt.to_period("Q").nunique()))
    if min(r["families"], t.loc[~t.level, FAM].nunique()) < 100:
        return dict(**r, status="low support")
    p = fitted_prob(t, x, m, more, pd.factorize(t[FAM])[0], seed)
    ipw = 1./np.maximum(.10, p[t.level.to_numpy(bool)])
    weights = dict(same=np.ones(len(u)), calendar=calibrate(t, np.ones(len(u))), ipw=calibrate(t, ipw))
    r.update(balance=diagnostics(t, x, m, more, weights), seed=seed, draws=draws)
    for key, w in weights.items():
        rows = {}
        for adjust, outcomes in [(False, ["y0", "y2", "dy"]), (True, ["y2"])]:
            c = [*more, "y0"] if adjust else more
            s, q, v, g, _ = design(u, x, m, outcomes, extra=c)
            check(s.index.equals(u.index), "different subjects")
            b = samples(q, v, g, w, draws, seed+1000)
            if adjust:
                rows["adjusted"] = b[:, 0]
            else:
                rows["baseline"], rows["level"], rows["change"] = b.T
        rows["shift"] = rows["adjusted"]-rows["level"]
        alpha = .025/(len(ENDPOINTS)*len(weights))
        r[key] = {k: dict(estimate=float(v[0]), ci=np.quantile(v[1:], [.025, .975]).tolist(),
                          simultaneous=np.quantile(v[1:], [alpha, 1-alpha]).tolist())
                  for k, v in rows.items()}
    return r


def main():
    start = time.monotonic()
    dest = EXTRA/"calendar_support.json"
    check(not dest.exists(), "calendar support already analysed")
    data = composition(joined())
    out = {}
    for j, role in enumerate(ROLES):
        d, more = subset(data, role)
        out[role] = {}
        for k, name in enumerate(ENDPOINTS):
            t = out[role][name] = analyse(d, name, more, 600112+j*200+k, 4999)
            if "balance" not in t:
                print(role, name, "low support", flush=True)
                continue
            b, a = t["balance"], t["ipw"]
            print("%s %s n%d/%d Q%d ess%.0f yr%.2f smd%.2f->%.2f %s adj%+.4f B%+.4f L%+.4f A%+.4f [%+.4f,%+.4f] C%+.4f D%+.4f [%+.4f,%+.4f]" % (
                role, name, t["retained"], t["target"], t["quarters"], b["ipw"]["ess"], b["ipw"]["year_smd"],
                b["same"]["maximum"], b["ipw"]["maximum"], b["ipw"]["largest"], t["same"]["adjusted"]["estimate"],
                a["baseline"]["estimate"], a["level"]["estimate"], a["adjusted"]["estimate"], *a["adjusted"]["ci"],
                a["change"]["estimate"], a["shift"]["estimate"], *a["shift"]["simultaneous"]), flush=True)
    write(dest, dict(results=out, code=sha(STUDY/"calendar_support.py"), elapsed=time.monotonic()-start))
    print("CALENDAR SUPPORT COMPLETE", round(time.monotonic()-start, 1), sha(dest))


if __name__ == "__main__":
    main()
