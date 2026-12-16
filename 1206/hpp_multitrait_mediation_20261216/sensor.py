"""Recompute CGM halves and check scales, calendar and sensor comparability."""
import time

import numpy as np
import pandas as pd

from inventory import FAM, KEY, PID, STUDY, check, date, read, sha, shared, write
from layers import EXTRA, joined, subset
from paths import design, grouped, orthogonal

ROLES = ["reserved", "outside", "holdouts"]
G = "glucose_mean_mg_dL"


def halves(a):
    d = a.sort_values([PID, "date"])
    check(not d.duplicated([PID, "date"]).any() and d.date.notna().all(), "daily records")
    grp = d.groupby(PID)
    n = grp[G].transform("size")
    left, right = grp.cumcount() < n//2, grp.cumcount(ascending=False) < n//2
    check(not (left & right).any(), "days overlap")
    b = grp[G].agg(["mean", "size"])
    for label, mask in [("early", left), ("late", right)]:
        x = d.loc[mask & n.ge(6)].groupby(PID)[G].agg(["mean", "count"])
        check(x["count"].eq(b["size"].reindex(x.index)//2).all(), "unbalanced glucose blocks")
        b["glucose_"+label] = x["mean"]
    b["glucose_equal"] = (b.glucose_early + b.glucose_late) / 2
    return b


def assemble(d):
    t = d.loc[d.role.ne("discovery")].dropna(
        subset=["fiber", "gut_fiber", "device", "fatmass", "meanCGM", "connection_id"])
    flags = ["person_phenotype_selected_connection", "point_qc_verified", "cgm_day_eligible"]
    keys = [*KEY, "connection_id"]
    z = read(shared("cgm_visit_qualified_daily"), keys+["date", "unit", G]+flags, t)
    z = z.loc[z[flags].eq(True).all(1) & z.unit.eq("mg/dL")].copy()
    z["date"] = date(z.date)
    z["connection_id"] = z.connection_id.astype("string")
    x = t[keys].reset_index(drop=True).copy()
    x["connection_id"] = x.connection_id.astype("string")
    v = z.merge(x, on=keys, validate="many_to_one").dropna(subset=[G])
    b = halves(v).reindex(t.index)
    check(b["size"].ge(3).all() and np.allclose(b["mean"], t.meanCGM, atol=1.e-6), "glucose replay")
    return t.join(b.drop(columns=["mean", "size"]))


def solve(gram, p):
    """Return a*b for each of two outcomes in their marginal and residual units."""
    a, b, z = gram[:, :p, :p], gram[:, :p, p:], gram[:, p:, p:]
    cross = z - b.transpose(0, 2, 1) @ (np.linalg.pinv(a, hermitian=True, rcond=1.e-10) @ b)
    marginal = np.diagonal(z, axis1=1, axis2=2) - b[:, 0]**2/a[:, 0, :1]
    s0 = cross[:, 0, 1:2] / cross[:, 0, :1]
    s1 = (cross[:, 1, 2:] - s0*cross[:, 0, 2:])/(cross[:, 1, 1:2]-s0*cross[:, 0, 1:2])
    residual = np.diagonal(cross, axis1=1, axis2=2)
    check(np.all(marginal > 0.) and np.all(residual > 0.), "degenerate sample")
    effect = s0*s1*np.sqrt(marginal[:, :1])
    return np.stack([effect/np.sqrt(v[:, 2:]) for v in (marginal, residual)], axis=1)


def fit(d, y, more, calendar, draws, seed):
    t = d.dropna(subset=[y])
    f = int(t[FAM].nunique())
    if f < 100:
        return dict(status="low support")
    c = None
    if calendar:
        a = t["first"].dt.to_period("Q").astype(str)+" "+t.device.astype(str)
        c = pd.get_dummies(a, dtype=float).to_numpy()
    u, q, v, g, _ = design(t, "fiber", "gut_fiber", ["fatmass", y], extra=more, c_more=c, device=True)
    check(u.index.equals(t.index), "different rows")
    basis = np.column_stack([np.ones(len(u)), orthogonal(q-q.mean(0))*np.sqrt(len(u))])
    check(basis.shape[1] == q.shape[1], "intercept recovery")
    x = np.column_stack([basis, v])
    size = x.shape[1]
    i, j = np.triu_indices(size)
    rows = grouped(x[:, i]*x[:, j], g, f)
    rng = np.random.default_rng(seed)
    chunks = []
    for s in range(0, draws, 96):
        w = rng.multinomial(f, np.ones(f)/f, size=min(96, draws-s))
        if s == 0:
            w = np.vstack([np.ones(f), w])
        gram = np.zeros((len(w), size, size))
        gram[:, i, j] = gram[:, j, i] = w@rows
        chunks.append(solve(gram, basis.shape[1]))
    b = np.concatenate(chunks)
    z = dict(n=len(t), families=f, rank=q.shape[1], draws=draws, seed=seed)
    for k, name in enumerate(["marginal", "residual"]):
        gap = np.abs(b[:, k, 0])-np.abs(b[:, k, 1])
        z[name] = dict(fat=float(b[0, k, 0]), glucose=float(b[0, k, 1]), gap=float(gap[0]),
                       ci=np.quantile(gap[1:], [.025, .975]).tolist())
    return z


def run(d, role, seed):
    t, more = subset(d, role)
    aligned = (t.base_fatmass_date.lt(t.gut_date) & t.endCGM.lt(t.gut_date) &
               (t.base_fatmass_date-t.startCGM).dt.days.ge(-30) &
               (t.base_fatmass_date-t.endCGM).dt.days.le(30) &
               np.isclose(t.fatmass, t.base_fatmass, rtol=1.e-5))
    same = t.dropna(subset=["glucose_equal"])
    cases = [("main", t, "meanCGM", False), ("quarter", t, "meanCGM", True),
             ("aligned", t.loc[aligned], "meanCGM", True)]
    cases += [(k, same, "glucose_"+k, False) for k in ["early", "late", "equal"]]
    cases += [("device_"+str(dev), t.loc[t.device.eq(dev)], "meanCGM", False)
              for dev in sorted(d.device.unique())]
    result = {}
    check(same[FAM].nunique() >= 100, "halves support")
    rho = float(same.glucose_early.corr(same.glucose_late))
    print(role, "split days", len(same), "correlation", round(rho, 4))
    for key, x, y, match in cases:
        r = result[key] = fit(x, y, more, match, 4999, seed)
        if "marginal" not in r:
            print(role, key, "low support")
            continue
        print("%-9s %-23s n%4d" % (role, key, r["n"]), *[
            "%s %+.4f %+.4f gap%+.4f [%+.4f,%+.4f]" % (
                k[0], r[k]["fat"], r[k]["glucose"], r[k]["gap"], *r[k]["ci"])
            for k in ["marginal", "residual"]], flush=True)
    return dict(correlation=rho, results=result)


def main():
    start = time.monotonic()
    dest = EXTRA/"sensor.json"
    check(not dest.exists(), "device diagnostics already present")
    d = assemble(joined())
    z = {r: run(d, r, 801109+j) for j, r in enumerate(ROLES)}
    write(dest, dict(results=z, code=sha(STUDY/"sensor.py"), elapsed=time.monotonic()-start))
    print("SENSOR COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
