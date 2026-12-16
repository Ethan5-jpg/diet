"""Exploratory simultaneous rank bounds for the eight locked index phenotypes."""
import argparse
import hashlib
import io
from itertools import product
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
from compare_runs import compare
from inventory import STUDY, WORK, check, sha, write, FAM
from layers import BEHAV, MED, joined
from paired_adjustment import ENRICH
from paths import design, many, bootstrap
from phenotypes import PANEL
from workflow import sources

PARENT = "d56aab9907dd4e504816ca60730cf2ead0be95411748389f8963279f0101c0b6"
ROLES = ("reserved", "outside")
MODELS = ("primary", "expanded")
OUT = Path("panel_ranks")/"estimates.json"
DRAWS = 9999


def gap_bounds(diff, total):
    """Image of a signed-contrast rectangle under |x|-|y|, including its kinks."""
    def knots(low, high):
        check(np.isfinite([low, high]).all() and low <= high, "signed bounds")
        return (low, high, 0.) if low <= 0 <= high else (low, high)

    # For d=x-y, t=x+y the function is sign(d*t)*min(abs(d),abs(t)).
    # On each quadrant it is coordinatewise monotone. Include both axes.
    z = [float(np.sign(d)*np.sign(t)*min(abs(d), abs(t)))
         for d, t in product(knots(*diff), knots(*total))]
    return [min(z), max(z)]


def closure(wins):
    """Strict partial order. Row i, col j means i definitely exceeds j."""
    z = np.array(wins, bool, copy=True)
    check(z.ndim == 2 and z.shape[0] == z.shape[1], "square matrix")
    for k in range(len(z)):
        z |= z[:, k, None] & z[None, k, :]
    check(not np.diag(z).any(), "ranking cycle")
    bounds = np.column_stack((1 + z.sum(axis=0), len(z) - z.sum(axis=1)))
    return z, bounds


def inference(cube, level=.975):
    """Use the same family resamples across the eight outcomes and both models."""
    n, p = cube.shape[1:]
    check(np.isfinite(cube).all() and cube.shape[0] >= 100 and p >= 2 and 0 < level < 1,
          "finite bootstrap and valid dimensions")
    i, j = np.triu_indices(p, 1)
    cs = np.stack((cube[:, :, i]-cube[:, :, j], cube[:, :, i]+cube[:, :, j]), axis=-1)
    sd = cs[1:].std(axis=0, ddof=1)
    check(np.all(sd > 1.e-12), "degenerate contrast")
    dev = np.abs(cs[1:]-cs[0])/sd
    crit = float(np.quantile(dev.max(axis=(1, 2, 3)), level))
    intervals = np.stack((cs[0]-crit*sd, cs[0]+crit*sd), axis=-1)
    results = []
    for slot in range(n):
        wins = np.zeros((p, p), bool)
        contrasts = []
        values = cube[0, slot, :]
        for r, (a, b) in enumerate(zip(i, j, strict=True)):
            minus, plus = intervals[slot, r].tolist()
            low, high = gap_bounds(minus, plus)
            diff = float(abs(values[a])-abs(values[b]))
            check(low-1.e-12 <= diff <= high+1.e-12, "gap bounds")
            wins[a, b], wins[b, a] = low > 0., high < 0.
            contrasts.append(dict(i=int(a), j=int(b), minus=minus, plus=plus,
                                  gap=diff, projected=[low, high]))
        ordered, ranks = closure(wins)
        check(np.all(np.abs(values)[np.where(ordered)[0]] >
                     np.abs(values)[np.where(ordered)[1]]), "order mismatches point estimates")
        results.append(dict(contrasts=contrasts, edges=wins.tolist(),
                            order=ordered.tolist(), ranks=ranks.tolist()))
    return crit, results


def common(d):
    d = d.loc[d.height.gt(0)].copy()
    d["ln_height"] = np.log(d.height)
    return d.dropna(subset=[*PANEL, "device", "fiber", "gut_fiber", *ENRICH, *BEHAV, *MED, FAM])


def analyze(base, seed, draws=DRAWS):
    t = common(base)
    ng = int(t[FAM].nunique())
    if ng < 100:
        return dict(status="insufficient")
    points, stack = [], []
    for k in MODELS:
        add = k == "expanded"
        raw = t[BEHAV+MED].to_numpy(float) if add else None
        s, q, v, g, _ = design(t, "fiber", "gut_fiber", list(PANEL), device=True,
                               extra=ENRICH if add else (), c_more=raw)
        check(t.index.equals(s.index) and int(g.max()+1) == ng, "same rows")
        if add:
            check(np.array_equal(v0, v) and np.array_equal(g0, g), "paired bootstrap")
        else:
            v0, g0 = v, g
        z = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
        bt = bootstrap(q, v, g, draws, seed)
        check(np.allclose(bt["a"]*bt["b"], bt["ab"], rtol=1.e-9, atol=1.e-12), "path product")
        stack.append(np.vstack([z["ab"], bt["ab"]]))
        points.append(dict(a=float(z["a"]), b=z["b"].tolist(), ab=z["ab"].tolist(),
                           pointwise=np.quantile(bt["ab"], [.025, .975], axis=0).T.tolist()))
    c, sets = inference(np.stack(stack, axis=1))
    for item, stats in zip(sets, points, strict=True):
        item.update(stats)
    return dict(status="estimated", n=len(t), families=ng, critical=c, seed=seed, draws=draws,
                tests=2*sum(len(x["contrasts"]) for x in sets), models=dict(zip(MODELS, sets, strict=True)))


def short_text(result):
    """Tabulate only the two groups and common estimates at five-decimal precision."""
    rows = []
    for role in ROLES:
        r = result["by_role"][role]
        if r["status"] != "estimated":
            rows.append(role+" insufficient")
            continue
        check(r["families"] >= 100, "small group")
        rows.append(f"{role[0]} {r['n']} {r['families']} {r['critical']:.5f} {r['tests']}")
        for key in MODELS:
            m = r["models"][key]
            rows.append(f"{key} {m['a']:.5f}")
            for j, (value, ranks) in enumerate(zip(m["ab"], m["ranks"], strict=True)):
                rows.append(f"{PANEL[j]} {value:.5f} {ranks[0]} {ranks[1]}")
            item = next(s for s in m["contrasts"] if s["i"] == 0 and s["j"] == 6)
            low, high = item["projected"]
            rows.append(f"fat_minus_mean {-item['gap']:.5f} {-high:.5f} {-low:.5f}")
    return ("\n".join(rows)+"\n").encode("ascii")


def verify():
    check(sha(STUDY/"sha256.json") == PARENT, "parent source manifest")
    sources()
    digests = json.loads((HERE/"sha256.json").read_bytes())
    check(set(digests) == {"README.md", "ranks.py", "test_ranks.py"}, "extension manifest")
    for f, h in digests.items():
        check(not (HERE/f).is_symlink() and sha(HERE/f) == h, "extension source "+f)
    print("RANK SOURCES VERIFIED", sha(HERE/"sha256.json"))


def run():
    data = joined()
    result = {role: analyze(data.loc[data.role.eq(role)], 221209+j) for j, role in enumerate(ROLES)}
    shared = {}
    if all(r["status"] == "estimated" for r in result.values()):
        for name in MODELS:
            a, b = [np.asarray(w["models"][name]["order"]) for w in result.values()]
            shared[name] = [[PANEL[i], PANEL[j]] for i, j in zip(*np.nonzero(a & b))]
    return dict(panel=list(PANEL), by_role=result, common=shared,
                parent=PARENT, source=sha(HERE/"sha256.json"))


def archive(tag, path, tab):
    check(tag.isalnum(), "archive tag")
    target = STUDY/("results_ranks_"+tag+"_TRE_ONLY.zip")
    check(not target.exists(), "existing archive")
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("estimates.json", path.read_bytes())
        z.writestr("summary.txt", tab)
        z.writestr("sha256.json", (HERE/"sha256.json").read_bytes())
    with ZipFile(buf) as z:
        check(z.testzip() is None and z.read("summary.txt") == tab, "archive validation")
    target.write_bytes(buf.getvalue())
    check(sha(target) == hashlib.sha256(buf.getvalue()).hexdigest(), "archive transfer")
    print("ARCHIVE", target.name, target.stat().st_size, sha(target))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--read", action="store_true", help="Use an existing result under this W")
    args = parser.parse_args()
    verify()
    if args.verify:
        return
    p = WORK/OUT
    if not args.read:
        check(not p.exists(), "result already exists")
        z = run()
        p.parent.mkdir(exist_ok=True)
        write(p, z)
    z = json.loads(p.read_bytes())
    check(z["parent"] == PARENT and z["source"] == sha(HERE/"sha256.json"), "result version")
    tab = short_text(z)
    if args.compare:
        ref = args.compare/OUT
        check(ref.resolve() != p.resolve(), "need different runs")
        prior = json.loads(ref.read_bytes())
        n = compare(prior, z)
        check(short_text(prior) == tab, "rounded tabulation differs")
        print("MATCH", n, "numeric or decision entries, byte-identical", sha(p) == sha(ref))
    for key, winners in z["common"].items():
        print("COMMON", key, winners)
    if args.archive:
        archive(args.archive, p, tab)
    print("TABLE", hashlib.sha256(tab).hexdigest())
    print(tab.decode("ascii"), end="")
    print("RANKS COMPLETE", sha(p))


if __name__ == "__main__":
    main()
