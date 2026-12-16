"""Quality filters for liver ultrasound. Report the entire grid, including weak or sparse cells."""
import time

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined, subset
from liver_check import BODY, add_qboxes, quality
from longitudinal import ordered_frame
from paths import adjusted, path


def grid(d, more, seed):
    s = ordered_frame(d, "sos")
    t = s.loc[s.start & s.level].dropna(subset=BODY)
    complete, reference = quality(t)
    keep = complete & t.tech_n0.eq(3) & t.tech_n2.eq(3)
    variants = {"before_filter": t.y0.notna(), "readable": keep}
    for threshold in [0, 85, 90, 95]:
        for maximum in [15, 20, 25, 1.e6]:
            mask = keep & t.quality0.ge(threshold) & t.quality2.ge(threshold)
            mask &= t.sd0.le(maximum) & t.sd2.le(maximum)
            if threshold == 90 and maximum == 20:
                check(mask.equals(reference), "earlier criterion changed")
            name = "stab%d_sd%s" % (threshold, str(maximum) if maximum < 1.e6 else "all")
            variants[name] = mask
    variants["other_readable"] = keep & ~reference
    variants["baseline_only"] = t.nread0.eq(3) & t.tech_n0.eq(3) & t.quality0.ge(90) & t.sd0.le(20)
    results = {}
    for key, mask in variants.items():
        z = t.loc[mask]
        families = int(z[FAM].nunique())
        r = results[key] = dict(n=len(z), families=families)
        if families < 100:
            continue
        r["adjusted"] = path(z, "fiber", "gut_fiber", "y2", extra=[*more, *BODY, "y0"])
        r["change"] = path(z, "fiber", "gut_fiber", "dy", extra=[*more, *BODY],
                           draws=2499 if key in ("before_filter", "stab90_sd20", "baseline_only") else 0,
                           seed=seed)
    for task in ("adjusted", "change"):
        q = adjusted([r.get(task, {}).get("joint", 1.) for r in results.values()])
        for r, p in zip(results.values(), q, strict=True):
            if task in r:
                r[task]["holm"] = float(p)
    return results


def main():
    dest = EXTRA/"liver_grid.json"
    check(not dest.exists(), "existing grid")
    start = time.monotonic()
    d = add_qboxes(joined())
    results = {}
    for i, role in enumerate(["discovery", "reserved", "holdouts", "all"]):
        s, more = subset(d, role)
        r = results[role] = grid(s, more, 20265190+i)
        for k, z in r.items():
            if "adjusted" in z:
                print(role, k, z["n"], "adjusted %+.4f H%.3g change %+.4f H%.3g" % (
                    z["adjusted"]["ab"], z["adjusted"]["holm"], z["change"]["ab"], z["change"]["holm"]))
    write(dest, dict(results=results, code=sha(STUDY/"liver_grid.py"), seconds=time.monotonic()-start))
    print("GRID COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
