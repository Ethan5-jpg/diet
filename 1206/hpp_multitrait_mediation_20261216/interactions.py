"""Port the earlier CGM prediction comparisons to multiple phenotypes and gut-only support."""
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined
from paths import clipped
from prediction import DEVICE, ORDERS
from scores import clr, confounders
from transfer import abundance

PANELS = [(y, x) for y, x, _ in ORDERS if
          y in ["meanCGM", "daySD", "dayCV", "fatmass", "vat", "bmi", "waist", "sos", "mag", "tag492", "sleepHR"]]
PANELS += [("ratio", "fiber"), ("fatmass", "upf"), ("meanCGM", "upf")]
NAMES = ["gut_main", "pc", "pc_half", "panel", "panel_half", "blend", "six_days"]
ROLES = ["reserved", "outside"]


def scale(z, train):
    a = z[train]
    s = np.std(a, axis=0)
    check(s.min() > 1.e-9, "minimum spread")
    return (z-a.mean(0))/s


def linear(h, y, train):
    return h @ np.linalg.lstsq(h[train], y[train], rcond=1.e-10)[0]


def nuisance(t, ab, y, train, device):
    """Unpenalized host terms with or without a ridge penalty on the entire CLR block."""
    h = confounders(t, train, device)
    sel = np.flatnonzero((ab[train] > 0).mean(0) >= .10)
    check(len(sel) >= 10, "composition support")
    z = scale(clr(ab, sel), train)
    z -= linear(h, z, train)
    host = linear(h, y, train)
    a = z[train]
    gram = a.T@a
    gram.flat[::len(gram)+1] += train.sum()
    w = solve(gram, a.T@(y-host)[train], assume_a="pos")
    return host, host+z@w


def crossfit(t, ab, y, train, device):
    f = t.cv_fold.fillna(-1).to_numpy(int)
    check(set(f[train]) == set(range(5)) and np.all(f[~train] == -1), "development fold coding")
    check(t.assign(block=f).groupby(FAM).block.nunique().max() == 1, "a family spans folds")
    cf = np.full((len(t), y.shape[1], 2), np.nan)
    for fold in range(5):
        held = f == fold
        learn = train & ~held
        h, u = nuisance(t, ab, y, learn, device)
        cf[held] = np.stack([h[held], u[held]], axis=2)
    h, u = nuisance(t, ab, y, train, device)
    cf[~train] = np.stack([h[~train], u[~train]], axis=2)
    check(np.isfinite(cf).all(), "cross-fitted predictions")
    return cf


def correction(z, d, e, train):
    """Protect both common dose directions against the additional interaction terms."""
    v = z-linear(d, z, train)
    check(np.max(np.abs(d[train].T@v[train])) < 1.e-6, "not orthogonal to dietary main effects")
    a = v[train]
    g = a.T@a
    g.flat[::len(g)+1] += .55*train.sum()*np.maximum(1.e-9, np.mean(a*a, 0))
    return v @ solve(g, a.T@e[train], assume_a="pos")


def models(t, ab, x, endpoint):
    train = t.role.eq("discovery").to_numpy()
    test = ~train
    check(t[FAM].nunique() > 100 and train.sum() > 200, "training support")
    check(not set(t.loc[train, FAM]) & set(t.loc[test, FAM]), "family overlap")
    raw = t[[endpoint, x]].to_numpy(float)
    v = scale(clipped(raw, train), train)
    y = v[:, 0].copy()
    # From here the test phenotypes are kept apart for scoring.
    response = np.column_stack([y, v[:, 1], scale(v[:, 1]**2, train)])
    response[test, 0] = np.nan
    p = crossfit(t, ab, response, train, endpoint in DEVICE)
    base = []
    for j in (0, 1):
        r = response - p[:, :, j]
        d = r[:, 1:]
        yhat = p[:, 0, j]+linear(d, r[:, 0], train)
        base.append(yhat)
    err = response[:, 0]-base[1]
    sel = np.flatnonzero((ab[train] > 0).mean(0) >= .10)
    z = scale(clr(ab, sel), train)
    _, w = np.linalg.eigh(z[train].T@z[train])
    pcs = scale(z@w[:, -10:], train)
    panel = scale(t[["panel3", "gut_shannon"]].to_numpy(float), train)
    pc = correction(pcs*d[:, [0]], d, err, train)
    small = correction(np.column_stack([panel*d[:, [0]], panel*d[:, [1]]]), d, err, train)
    blend = .25*(pc+small)
    gate = blend*t.days.ge(6).to_numpy()
    gate -= linear(d, gate, train)
    full = base[1]
    pred = np.column_stack([base[0], full, full+pc, full+.5*pc, full+small, full+.5*small, full+blend, full+gate])
    check(np.isfinite(pred[test]).all(), "missing predictions")
    return t.loc[test], y[test], pred[test], int(train.sum())


def errors(y, pred, g, n):
    mat = np.column_stack([np.ones(len(y)), y, y*y, (y[:, None]-pred)**2])
    out = np.zeros((n, mat.shape[1]))
    np.add.at(out, g, mat)
    return out


def effects(s):
    """Test-set R-squared in percentage points. The first comparison adds all gut features."""
    var = s[..., 2]-s[..., 1]**2/s[..., 0]
    check(np.min(var) > 1.e-9, "test variance")
    r = 100.*(1.-s[..., 3:]/var[..., None])
    diff = r[..., 1:]-r[..., [0]+[1]*(len(NAMES)-1)]
    return r, diff


def intervals(components, draws, seed):
    z = np.stack(components, axis=1)
    r, point = effects(z.sum(0))
    rng = np.random.default_rng(seed)
    pieces = []
    g = z.shape[0]
    for i in range(0, draws, 128):
        weights = rng.multinomial(g, np.full(g, 1./g), size=min(128, draws-i))
        s = (weights@z.reshape(g, -1)).reshape(-1, *z.shape[1:])
        pieces.append(effects(s)[1])
    b = np.concatenate(pieces)
    sd = b.std(axis=0, ddof=1)
    critical = np.quantile(np.max(np.abs(b-point)/np.maximum(sd, 1.e-10), axis=(1, 2)), .95)
    lo, hi = np.quantile(b, [.025, .975], axis=0)
    return r, point, lo, hi, point-critical*sd, point+critical*sd, float(critical)


def main():
    start = time.monotonic()
    dest = EXTRA/"interactions.json"
    check(not dest.exists(), "results present")
    d = joined().dropna(subset=["gut_fiber", "gut_upf", "panel3", "gut_shannon"])
    d["ratio"] = np.log(d.fatmass.where(d.fatmass > 0)/d.lean.where(d.lean > 0))
    a, _ = abundance(d)
    families = {role: pd.Index(d.loc[d.role.eq(role), FAM].unique()) for role in ROLES}
    rows = {k: {} for k in ROLES}
    by = {k: [] for k in ROLES}
    for y, x in PANELS:
        cols = [y, x]+(["device"] if y in DEVICE else [])
        ok = d[cols].notna().all(axis=1).to_numpy()
        test, actual, pred, n_train = models(d.loc[ok], a[ok], x, y)
        print(y, x, n_train, len(test), round(time.monotonic()-start, 1), flush=True)
        for role in ROLES:
            sub = test.role.eq(role).to_numpy()
            g = families[role].get_indexer(test.loc[sub, FAM])
            check(g.min() >= 0 and len(np.unique(g)) >= 100, "held support")
            key = x+"_"+y
            rows[role][key] = dict(n=int(sub.sum()), n_train=n_train, families=int(len(np.unique(g))))
            by[role].append(errors(actual[sub], pred[sub], g, len(families[role])))
    draws = 9999
    for i, role in enumerate(ROLES):
        r, point, lo, hi, low, high, crit = intervals(by[role], draws, 855212+i)
        print(role, "max-t critical", round(crit, 3), "tests", point.size)
        for j, (key, row) in enumerate(rows[role].items()):
            row.update(r2=r[j].tolist(), critical=crit, tests=int(point.size))
            for k, name in enumerate(NAMES):
                row[name] = dict(gain=float(point[j, k]), ci=[float(lo[j, k]), float(hi[j, k])],
                                 simultaneous=[float(low[j, k]), float(high[j, k])])
            print("%-9s %-16s n%4d main %+.3f [%+.3f,%+.3f] add" % (
                role, key, row["n"], point[j, 0], low[j, 0], high[j, 0]), point[j, 1:].round(3),
                "int-supported", int((low[j, 1:] > 0).sum()), flush=True)
    write(dest, dict(results=rows, draws=draws, elapsed=time.monotonic()-start,
                     code=sha(STUDY/"interactions.py")))
    print("INTERACTIONS COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
