"""Follow-up fat mass under four baseline adjustments on the same records."""
import argparse
import hashlib
import io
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
from inventory import FAM, STUDY, WORK, check, sha, write
from layers import EXTRA, joined, subset
from longitudinal import ordered_frame
from paths import bootstrap, design, many, path
from workflow import sources

PARENT = "d56aab9907dd4e504816ca60730cf2ead0be95411748389f8963279f0101c0b6"
PROXY = ["base_bmi", "base_waist"]
X, M = "fiber", "gut_fiber"
OUT = Path("prior_dxa")/"estimates.json"
DRAWS = 9999
NAMES = ("pooled", "evaluation", "strict")
FOCUS = ("swap", "add", "earlier")


def eligible(t):
    """Replay the time-ordered body-measure comparison before requiring a previous scan."""
    d = ordered_frame(t, "fatmass")
    ok = d.level & d.base_bmi_date.le(d["first"]) & d.base_waist_date.le(d["first"])
    return d.loc[ok].dropna(subset=[X, M, FAM, "y2", *PROXY]).copy()


def check_prior(d, more, ref):
    for name, cols in [("sameBody", []), ("body", PROXY)]:
        old = ref[name]
        p = path(d, X, M, "y2", extra=[*more, *cols])
        check(p["n"] == old["n"] and old["families"] == p["families"]
              and np.isclose(p["ab"], old["ab"], rtol=1.e-9, atol=1.e-12), "previous analysis "+name)


def summarize(values, simultaneous=False):
    x = np.asarray(values)
    check(x.ndim == 1 and np.isfinite(x).all(), "invalid estimate")
    out = dict(value=float(x[0]), ci=np.quantile(x[1:], [.025, .975]).tolist())
    if simultaneous:
        a = .025/(len(FOCUS)*len(NAMES))
        out["joint"] = np.quantile(x[1:], [a, 1.-a]).tolist()
    return out


def estimate(t, more, seed, draws=DRAWS, paired=True):
    ng = int(t[FAM].nunique())
    if ng < 100:
        return {"status": "insufficient"}
    names = ("a", "b", "ab")
    group = None

    def fit(add, outcome="y2", m=M):
        nonlocal group
        u, q, v, g, _ = design(t, X, m, outcome, extra=[*more, *add])
        check(t.index.equals(u.index), "incomplete paired rows")
        if group is None:
            group = g
        check(np.array_equal(group, g), "families differ")
        point = many(q, *v.T, g)
        boot = bootstrap(q, v, g, draws, seed)
        return [np.r_[np.asarray(point[k]).item(), boot[k][:, 0]] for k in names]

    au, bu, unadj = fit([])
    ap, bp, proxy = fit(PROXY)
    vals = dict(reference=unadj, proxy=proxy, a_reference=au, b_reference=bu, a_proxy=ap, b_proxy=bp)
    if paired:
        check(t.start.all() and t.y0.notna().all(), "eligible prior DXA")
        ad, bd, scan = fit(["y0"])
        af, bf, combined = fit([*PROXY, "y0"])
        a0, h, earlier = fit(PROXY, outcome="y0")
        _, gamma, _ = fit([*PROXY, M], m="y0")
        via_b = earlier*gamma
        via_a = (ap-af)*bf
        for first, second in [(ap, a0), (bp-bf, h*gamma), (proxy-combined, via_b+via_a)]:
            check(np.allclose(first, second, atol=2.e-8, rtol=2.e-8), "omitted variable identity")
        vals.update(scan=scan, combined=combined, swap=scan-proxy, add=combined-proxy,
                    earlier=earlier, gamma=gamma, via_b=via_b, via_a=via_a, h=h,
                    a_scan=ad, b_scan=bd, a_combined=af, b_combined=bf)
    return dict(status="estimated", n=len(t), families=ng, seed=seed, draws=draws,
                results={k: summarize(v, k in FOCUS) for k, v in vals.items()})


def run():
    data = joined()
    old = json.loads((EXTRA/"longitudinal.json").read_bytes())["results"]
    panels = {}
    for j, (role, name) in enumerate(zip(["all", "holdouts"], NAMES[:2], strict=True)):
        d, more = subset(data, role)
        ref = old[role]["future"]["fatmass"]
        t = eligible(d)
        check_prior(t, more, ref)
        paired = t.loc[t.start]
        unpaired = t.loc[~t.start]
        check(len(paired) + len(unpaired) == len(t), "complete membership")
        panels[name] = estimate(paired, more, 125600+j)
        panels[name+"_without"] = estimate(unpaired, more, 125700+j, paired=False)
        if role == "all":
            panels["strict"] = estimate(paired.loc[paired.early], more, 125602)
    return dict(panels=panels, parent=PARENT, source=sha(HERE/"sha256.json"))


def short_text(z):
    """Small aggregate table. No labels or output from low-support subgroups."""
    rows = []
    for name in (*NAMES, "pooled_without", "evaluation_without"):
        r = z["panels"][name]
        if r["status"] != "estimated":
            rows.append(name+" insufficient")
            continue
        check(r["families"] >= 100, "family threshold")
        rows.append(f"{name} {r['n']} {r['families']}")
        out = r["results"]
        for key in ("reference", "proxy", "scan", "combined", *FOCUS):
            if key in out:
                e = out[key]
                vals = [e["value"], *e["ci"], *e.get("joint", [])]
                rows.append(key+" "+" ".join(f"{x:.5f}" for x in vals))
        if "gamma" in out:
            rows.append("parts "+" ".join(f"{out[k]['value']:.5f}" for k in ["gamma", "via_b", "via_a"]))
    return ("\n".join(rows)+"\n").encode("ascii")


def verify():
    check(sha(STUDY/"sha256.json") == PARENT, "parent source manifest")
    sources()
    digests = json.loads((HERE/"sha256.json").read_bytes())
    check(set(digests) == {"README.md", "earlier.py", "test_earlier.py"}, "extension manifest")
    for f, h in digests.items():
        check(not (HERE/f).is_symlink() and sha(HERE/f) == h, "extension source "+f)
    print("BASELINE SOURCES VERIFIED", sha(HERE/"sha256.json"))


def archive(tag, path, tab):
    check(tag.isalnum(), "archive tag")
    target = STUDY/("results_prior_dxa_"+tag+"_TRE_ONLY.zip")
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
    if args.archive:
        archive(args.archive, p, tab)
    print("TABLE", hashlib.sha256(tab).hexdigest())
    print(tab.decode("ascii"), end="")
    print("BASELINE COMPLETE", sha(p))


if __name__ == "__main__":
    main()
