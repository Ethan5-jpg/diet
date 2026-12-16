"""Draw manuscript forests from the disclosure-limited evidence tables inside Pheno."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

FONTS = {x.name for x in font_manager.fontManager.ttflist}
FONT = next(f for f in ["Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"] if f in FONTS)
plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.unicode_minus": True,
                     "svg.fonttype": "none", "svg.hashsalt": "hpp-20261216", "pdf.fonttype": 42})
INK, MUTED, LINE, LIGHT = "#132f42", "#425968", "#99acb5", "#e3e9ec"
COL = ["#00699e", "#b54709", "#087968"]
SYMBOL = ["o", "s", "D"]
W = 628
NAMES = {
    "meanCGM": "Mean CGM glucose", "daySD": "Within-day glucose SD", "dayCV": "Within-day glucose CV",
    "fatmass": "Total fat mass", "vat": "Visceral fat volume", "waist": "Waist circumference",
    "bmi": "BMI", "sos": "Liver speed of sound", "mag": "Glucose MAG",
    "tag492": "Serum TAG 49:2", "sleepHR": "Sleeping heart rate",
}
BODY = ["fatmass", "vat", "bmi", "waist", "sos"]
FIBRE = BODY+["meanCGM", "daySD", "dayCV"]
UPF = ["tag492", "sleepHR", "mag"]
SAMPLES = [("R", "Reserved families"), ("O", "Off-roster families")]


def parse(handle):
    result = {}
    for row in csv.DictReader(handle):
        key = row["group"], row["endpoint"]
        v = tuple(float(row[k]) for k in ["estimate", "lo", "hi"])
        if (key in result or int(row["n"]) < 100 or key[1] not in NAMES | {"delta": ""}
                or not np.isfinite(v).all() or v[1] >= v[2]):
            raise ValueError("invalid summary "+str(key))
        result[key] = (int(row["n"]), *v)
    return result


def page(height):
    f = plt.figure(figsize=(W/72., height/72.), facecolor="white")
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    return f, ax


def label(ax, x, y, s, size=9., align="left", bold=False, color=INK):
    return ax.text(x, y, s, va="center", ha=align, fontsize=size, color=color,
                   weight="bold" if bold else "normal")


def stroke(ax, x, end, y, color=LIGHT, lw=.55):
    ax.plot([x, end], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=0)


def fmt(v, n=4):
    return f"{v:.{n}f}".replace("-", "−")


def marker(ax, x, y, i):
    ax.plot(x, y, SYMBOL[i], ms=4.5, mfc=COL[i], mec="white", mew=.45, zorder=3)


def bar(ax, x, y, lo, hi, i):
    ax.plot([lo, hi], [y, y], color=COL[i], lw=1.12, solid_capstyle="round")
    ax.vlines([lo, hi], y-1.7, y+1.7, colors=COL[i], lw=.73)
    marker(ax, x, y, i)


def forest(ax, table, top, sections, groups, scale, ticks, measure, level="95% CI", row=23., precision=4):
    """Two aligned series. Group-specific n and numeric intervals share the forest row."""
    left, right, mid = 132, 329, 345
    if len(groups) != 2:
        raise ValueError("two series required")

    def coord(a):
        if not scale[0] <= a <= scale[1]:
            raise ValueError("range too narrow for interval")
        return left+(right-left)*(a-scale[0])/(scale[1]-scale[0])

    label(ax, 10, top+13, "Phenotype", 10, bold=True)
    label(ax, (left+right)/2, top+13, measure, 9.6, "center", True)
    for i, (_, title) in enumerate(groups):
        x = mid+139*i
        marker(ax, x+19, top+7, i)
        label(ax, x+28, top+7, title, 9.5, bold=True, color=COL[i])
        label(ax, x+14, top+20, "n", 8.6, "center", color=MUTED)
        label(ax, x+78, top+20, "Estimate ["+level+"]", 8.6, "center", color=MUTED)
    stroke(ax, 10, W-10, top+28, LINE, .8)
    point = top+28
    for title, names in sections:
        if title:
            label(ax, 10, point+10, title, 10.2, bold=True)
            point += 20
        stop = point+row*len(names)
        for t in ticks:
            ax.plot([coord(t)]*2, [point, stop], lw=.78 if t == 0 else .42, color=LINE if t == 0 else LIGHT, zorder=0)
        for k in names:
            y = point + row/2
            label(ax, 10, y, NAMES[k], 9.5)
            for i, (g, _) in enumerate(groups):
                n, est, lo, hi = table[g, k]
                bar(ax, coord(est), y+(i-.5)*7.9, coord(lo), coord(hi), i)
                label(ax, mid+23+i*139, y, f"{n:,}", 8.85, "right")
                interval = f"{fmt(est, precision)} [{fmt(lo, precision)}, {fmt(hi, precision)}]"
                label(ax, mid+31+i*139, y, interval, 8.55)
            point += row
            stroke(ax, 10, W-10, point)
    stroke(ax, left, right, point, LINE)
    for t in ticks:
        label(ax, coord(t), point+9, "0" if not t else fmt(t, 2 if abs(t) < .1 else 1), 8.6, "center", color=MUTED)
    return point+22


def caption(ax, y, lines):
    for line in lines:
        label(ax, 10, y, line, 8.7, color=MUTED)
        y += 11.4


def visit(table):
    f, ax = page(388)
    y = forest(ax, table, 6, [("A    Fibre density", FIBRE), ("B    Ultra-processed food energy share (lower bound)", UPF)],
               SAMPLES, (-.18, .15), [-.1, 0., .1], "Indirect association (SD)")
    caption(ax, y+2, [
        "Each estimate is the product of two regression coefficients, in outcome SD per dietary SD, via the corresponding gut microbiome score.",
        "Whiskers show pointwise 95% family bootstrap intervals with fixed scores. Both groups are internal to HPP. Timing varies within the visit.",
        "CGM, continuous glucose monitoring. CV, coefficient of variation. MAG, mean absolute glucose change per hour. TAG, triacylglycerol.",
    ])
    return f


def contrast(table):
    f, ax = page(213)
    y = forest(ax, table, 5, [("", BODY)], SAMPLES, (-.065, .205), [-.05, 0., .1, .2],
               "Difference in magnitude (SD)", level="99% CI", row=24)
    caption(ax, y+3, [
        "Both outcomes were measured in the same people. Positive values indicate a larger absolute indirect association than for mean CGM glucose.",
        "The fibre model includes CGM device type for both outcomes. Intervals use Bonferroni correction over five paired comparisons per group.",
    ])
    return f


def temporal(table):
    names = [*BODY, "sleepHR"]
    if any(len({table[g, name][0] for g in ("complete", "adjusted", "change")}) != 1 for name in names):
        raise ValueError("the three analyses require identical complete cases")
    f, ax = page(270)
    groups = [("complete", "Follow-up level"), ("adjusted", "Baseline adjusted"), ("change", "Raw change")]
    first, width = 166, 153
    top, step = 37, 27
    bottom = top+len(names)*step
    label(ax, 10, 22, "Phenotype", 10, bold=True)
    label(ax, 138, 22, "n", 9.5, "center", True)
    stroke(ax, 10, W-10, top, LINE, .8)
    for i, (g, title) in enumerate(groups):
        centre = first+width*(i+.5)
        label(ax, centre, 11, title, 10, "center", True, COL[i])
        label(ax, centre, 25, "Indirect association [95% CI]", 8.6, "center", color=MUTED)

        def coord(v):
            if abs(v) > .20:
                raise ValueError("temporal estimate outside bounds")
            return centre+(width-29)*v/.40

        for t in [-.2, -.1, 0., .1, .2]:
            ax.plot([coord(t)]*2, [top, bottom], color=LINE if t == 0 else LIGHT, lw=.8 if t == 0 else .45, zorder=0)
            label(ax, coord(t), bottom+9, fmt(t, 1) if t else "0", 8.5, "center", color=MUTED)
        for j, name in enumerate(names):
            n, est, lo, hi = table[g, name]
            y = top+(j+.5)*step
            if i == 0:
                label(ax, 10, y, NAMES[name], 9.5)
                label(ax, 149, y, f"{n:,}", 9., "right")
                stroke(ax, 10, W-10, y+step/2)
            bar(ax, coord(est), y-5, coord(lo), coord(hi), i)
            text = label(ax, centre, y+5.7, f"{fmt(est)} [{fmt(lo)}, {fmt(hi)}]", 8.7, "center")
            text.set_bbox(dict(facecolor="white", edgecolor="none", pad=.22))
    caption(ax, bottom+27, [
        "The same participants contribute to all three models in a row. Gut sampling followed the diet diary and preceded follow-up by 90–1,095 days.",
        "Models use fibre density except for sleeping heart rate, which uses ultra-processed food energy share. Each includes the matching gut score.",
        "Time points and changes are standardized separately. Pointwise 95% family bootstrap intervals pool the three HPP groups with role controls.",
    ])
    return f


PLOTS = {"visit": visit, "contrast": contrast, "temporal": temporal}


def render(name, handle, out):
    table = parse(handle)
    f = PLOTS[name](table)
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    texts = [item.get_window_extent(renderer=renderer) for item in f.axes[0].texts]
    for i, box in enumerate(texts):
        if not all(f.bbox.contains(x, y) for x, y in box.get_points()):
            raise ValueError("clipped text "+f.axes[0].texts[i].get_text())
        for j in range(i):
            if box.overlaps(texts[j]):
                raise ValueError("text collision: "+repr([f.axes[0].texts[k].get_text() for k in [j, i]]))
    for ext in ["png", "svg"]:
        f.savefig(out/(name+"."+ext), dpi=330, metadata={"Date": None} if ext == "svg" else {})
    plt.close(f)
    print("rendered", name, FONT, len(table))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paper", type=Path, help="private folder populated by evidence.py")
    args = p.parse_args()
    out = args.paper/"figures"
    out.mkdir(exist_ok=True)
    for name in PLOTS:
        with (args.paper/("plot_"+name+".csv")).open(encoding="utf8", newline="") as f:
            render(name, f, out)


if __name__ == "__main__":
    main()
