"""A diagnostic plot of the two stages and the change in product after retraining."""
from hashlib import sha256
import json

import matplotlib.pyplot as plt
import numpy as np

from figures import COL, INK, LIGHT, LINE, MUTED, W, bar, caption, fmt, label, marker, page, stroke
from inventory import WORK, check
from layers import EXTRA

GROUPS = [("reserved", "Reserved families"), ("outside", "Off-roster families")]
COLUMNS = ["a", "a_locked", "ab", "ab_locked", "shift"]


def rounded(result):
    lines = []
    for role, _ in GROUPS:
        r = result[role]["fiber_fatmass"]
        for name in COLUMNS:
            v = r[name]
            line = [role, name]+[f"{x:.5f}" for x in [v["point"], *v["boot"]]]
            lines.append(" ".join(line))
    return ("\n".join(lines)+"\n").encode("ascii")


def parse(data):
    table = {}
    for s in data.decode("ascii").splitlines():
        role, key, *values = s.split()
        vals = [float(x) for x in values]
        check(len(vals) == 4 and np.isfinite(vals).all() and vals[1] <= vals[2] <= vals[3], "plot inputs")
        check((role, key) not in table and role in dict(GROUPS) and key in COLUMNS, "plot key")
        table[role, key] = vals
    check(len(table) == 10, "diagnostic rows")
    for k, _ in GROUPS:
        check(abs(table[k, "ab_locked"][0]-table[k, "ab"][0]-table[k, "shift"][0]) < .00002, "plot shift")
    return table


def draw(table):
    f, ax = page(282)
    left, right = 143, 337
    sections = [
        ("A    Fibre density to gut score", [("a", "Ordinary"), ("a_locked", "Constrained")],
         (.30, .60), [.30, .40, .50, .60]),
        ("B    Indirect association with total fat mass", [("ab", "Ordinary"), ("ab_locked", "Constrained")],
         (-.18, .04), [-.15, -.10, -.05, 0.]),
        ("C    Difference in indirect associations", [("shift", "Constrained – ordinary")],
         (-.01, .13), [0., .04, .08, .12])]
    label(ax, 10, 16, "Training rule", 10, bold=True)
    label(ax, (left+right)/2, 16, "Standardized estimate", 9.7, "center", True)
    for i, (_, text) in enumerate(GROUPS):
        x = 413+139*i
        marker(ax, x-42, 10, i)
        label(ax, x-33, 10, text, 9.6, bold=True, color=COL[i])
        label(ax, x, 22, "Estimate [central 95%]", 8.6, "center", color=MUTED)
    y = 30
    stroke(ax, 10, W-10, y, LINE, .8)
    for title, rows, (low, high), ticks in sections:
        def scale(a):
            check(low <= a <= high, "interval outside axis")
            return left+(a-low)/(high-low)*(right-left)
        label(ax, 10, y+10, title, 10., bold=True)
        y += 18
        floor = y+23*len(rows)
        for tick in ticks:
            x = scale(tick)
            ax.vlines(x, y, floor, lw=.75 if not tick else .45, colors=LINE if not tick else LIGHT, zorder=0)
            label(ax, x, floor+8, fmt(tick, 2) if tick else "0", 8.3, "center", color=MUTED)
        for key, text in rows:
            label(ax, 10, y+11.5, text, 9.4)
            for i, (role, _) in enumerate(GROUPS):
                v, a, med, b = table[role, key]
                yy = y+7.6+i*7.8
                bar(ax, scale(v), yy, scale(a), scale(b), i)
                ax.vlines(scale(med), yy-2.8, yy+2.8, colors=INK, lw=.85, zorder=4)
                label(ax, 413+139*i, y+11.5, f"{fmt(v, 5)} [{fmt(a, 5)}, {fmt(b, 5)}]", 8.95, "center")
            y += 23
            stroke(ax, 10, W-10, y)
        stroke(ax, left, right, y, LINE)
        y += 14
    caption(ax, y+5, [
        "The constrained score had zero linear covariance with BMI, waist circumference and height after covariate adjustment in the training set.",
        "Points show original estimates. Lines span the middle 95% of 1,999 family resamples. Short dark marks indicate bootstrap medians.",
        "Each resample repeats feature selection, model fitting and evaluation. Ranges describe stability and are unadjusted for model selection.",
    ])
    return f


def render(data, folder):
    plot = draw(parse(data))
    plot.canvas.draw()
    renderer = plot.canvas.get_renderer()
    texts = plot.axes[0].texts
    boxes = [t.get_window_extent(renderer) for t in texts]
    for i, box in enumerate(boxes):
        check(all(plot.bbox.contains(x, y) for x, y in box.get_points()), "clipped "+texts[i].get_text())
        for j, other in enumerate(boxes[:i]):
            check(not box.overlaps(other), "overlap "+texts[i].get_text()+" and "+texts[j].get_text())
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "svg"]:
        plot.savefig(folder/("constraint."+ext), dpi=330, metadata={"Date": None} if ext == "svg" else {})
    plt.close(plot)
    print("CONSTRAINT PLOT", sha256(data).hexdigest())


def main():
    r = json.loads((EXTRA/"body_refit_v2"/"result_1999.json").read_bytes())
    check(r["draws"] == 1999, "full refit required")
    data = rounded(r["results"])
    target = WORK/"paper"
    target.mkdir(exist_ok=True)
    f = target/"plot_constraint.txt"
    if not f.exists():
        f.write_bytes(data)
    check(f.read_bytes() == data, "plot table differs")
    render(data, target/"figures")


if __name__ == "__main__":
    main()
