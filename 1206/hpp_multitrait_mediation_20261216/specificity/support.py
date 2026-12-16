"""Rebuild paper tables, check aggregate numbers and archive the specificity extension.

Run from the parent source directory, after specificity/specificity.py:
    python -B specificity/support.py --archive original
For an independent replay use a new W and a different tag.
"""
import argparse
import hashlib
import json
import io
from pathlib import Path
import os
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evidence import rows_fixed
from figures import W, INK, MUTED, LIGHT, LINE, COL, bar, caption, fmt, label, marker, page, stroke
import integrity
from inventory import STUDY, WORK, check, sha
from specificity import OUT, verify

SLOTS = ("fatmass", "fatmass_pair", "meanCGM_pair", "tag492")
TITLES = ["Fat mass, all", "Fat mass, paired", "Mean glucose, paired", "Serum TAG 49:2"]
DIETS = ["fiber", "upf"]
GROUPS = ["r", "o"]


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def text_rows(lines):
    return ("\n".join(lines)+"\n").encode("ascii")


def locked(rows):
    """Group and row hashes assist independent checks without displaying small counts."""
    parts = []
    for r in rows:
        if r["role"] == "discovery":
            continue
        line = [r["role"][0], r["panel"], r["alias"]]
        if r["status"] == "estimated":
            check(r["families"] >= 100, "count threshold")
            line += [str(r["n"])] + [f'{r[k]:.5f}' for k in ("ab", "ab_lo", "ab_hi")]
            line += [f'{r[k]:.3g}' for k in ("holm", "global_holm")]
        parts.append(" ".join(line))
    check(len(parts) == 48, "all fixed slots")
    return text_rows(parts)


def metrics(s):
    def row(key, n, values):
        check(n >= 100, "support")
        return " ".join([key, str(n)]+[f"{v:.5f}" for v in values])
    lines = []
    for slot in SLOTS:
        for role in GROUPS:
            key = role+"_"+slot
            d = s["estimates"][key]
            check(d["families"] >= 100, "small group")
            values = []
            for k in ["a", "ab"]:
                r = d[k]
                values.extend([r["usual"], r["target"], r["mean"], r["diff"], *r["simultaneous"]])
            lines.append(row(key, d["n"], values))
    for key in DIETS:
        d = s["changes"][key]
        check(d["families"] >= 100, "change support")
        vals = []
        for kind in ["du", "dv"]:
            vals.extend([d[kind]["a"], *d[kind]["interval"]])
        lines.append(row(key, d["n"], [*vals, d["diff"], *d["simultaneous"]]))
    return text_rows(lines)


def parse(data):
    parts = {}
    keys = [r+"_"+k for k in SLOTS for r in GROUPS]+DIETS
    for key, row in zip(keys, data.decode("ascii").splitlines(), strict=True):
        name, n, *v = row.split()
        y = np.array(v, float)
        delta = key in DIETS
        check(name == key and int(n) >= 100 and np.isfinite(y).all(), "input")
        check(len(y) == (9 if delta else 12), "column count")
        if delta:
            check(abs(y[3]-y[0]-y[6]) < 2.e-5 and all(y[i+1] < y[i+2] for i in [0, 3, 6]), "change")
        else:
            for j in [0, 6]:
                check(abs(y[j+1]-y[j+2]-y[j+3]) < 2.e-5 and y[j+4] < y[j+5], "contrast")
        parts[key] = (int(n), y)
    for r in GROUPS:
        f, a = parts[r+"_fatmass_pair"]
        g, b = parts[r+"_meanCGM_pair"]
        check(f == g and np.array_equal(a[:6], b[:6]), "same participants and first stage")
    return parts


def draw(table):
    f, ax = page(316)
    left, right = 168, 373
    mid = (left+right)/2

    def axis(bounds, ticks, start, bottom):
        def coord(v):
            check(bounds[0] <= v <= bounds[1], "range")
            return left+(v-bounds[0])*(right-left)/(bounds[1]-bounds[0])
        for val in ticks:
            x = coord(val)
            ax.vlines(x, start, bottom, lw=.75 if val == 0 else .5, colors=LINE if val == 0 else LIGHT, zorder=0)
            label(ax, x, bottom+8, fmt(val, 2) if val else "0", 9, "center", color=MUTED)
        stroke(ax, left, right, bottom, LINE)
        return coord
    label(ax, 9, 11, "A    Indirect associations relative to matched reference scores", 11.4, bold=True)
    marker(ax, 373, 11, 0)
    label(ax, 381, 11, "Reserved families", 10, bold=True, color=COL[0])
    marker(ax, 486, 11, 1)
    label(ax, 494, 11, "Off-roster families", 10, bold=True, color=COL[1])
    label(ax, 9, 30, "Outcome", 9.6, bold=True)
    label(ax, 153, 30, "n", 9.6, "right", True)
    label(ax, mid, 30, "Constrained minus reference mean", 9.5, "center", True)
    for x, h in [(411, "Constrained"), (467, "Reference"), (556, "Difference [interval]")]:
        label(ax, x, 30, h, 8.5 if x == 563 else 9.1, "center", True)
    stroke(ax, 9, W-9, 39, LINE)
    x = axis((-.03, .12), [0., .03, .06, .09, .12], 39, 159)
    for j, slot in enumerate(SLOTS):
        y = 39+j*30
        label(ax, 9, y+15, TITLES[j], 9.8)
        for i, role in enumerate(GROUPS):
            n, vals = table[role+"_"+slot]
            v, ref, d, low, high = vals[7:]
            pos = y+8+i*14
            bar(ax, x(d), pos, x(low), x(high), i)
            label(ax, 153, pos, f"{n:,}", 9.5, "right", color=COL[i])
            for at, a in [(411, v), (467, ref)]:
                label(ax, at, pos, fmt(a, 3), 9.5, "center")
            label(ax, 556, pos, f"{fmt(d,4)} [{fmt(low,4)}, {fmt(high,4)}]", 8.9, "center")
        stroke(ax, 9, W-9, y+30)
    label(ax, 9, 188, "B    Within-person change in diet and change in gut score", 11.4, bold=True)
    for at, s in [(9, "Exposure"), (153, "n"), (mid, "Standardized slope"), (431, "Ordinary [95%]"), (555, "Constrained [95%]")]:
        label(ax, at, 206, s, 9.7, "left" if at == 9 else "right" if at == 153 else "center", True)
    stroke(ax, 9, W-9, 215, LINE)
    x = axis((-.02, .40), [0., .10, .20, .30, .40], 215, 265)
    for j, key in enumerate(DIETS):
        n, values = table[key]
        y = 215+j*25
        label(ax, 9, y+12.5, ["Fibre density", "UPF share, lower bound"][j], 10)
        label(ax, 153, y+12.5, str(n), 9.5, "right")
        for i in range(2):
            est, lo, hi = values[i*3:i*3+3]
            at = y+7.5+i*10
            color = MUTED if i == 0 else COL[2]
            ax.plot([x(lo), x(hi)], [at, at], lw=1.15, color=color)
            ax.plot(x(est), at, ["o", "D"][i], color=color, mfc="white" if not i else color, ms=4.1)
            label(ax, [431, 555][i], y+12.5, f"{fmt(est,3)} [{fmt(lo,3)}, {fmt(hi,3)}]", 9.6, "center", color=color)
        stroke(ax, 9, W-9, y+25)
    caption(ax, 285, [
        "A. The first three rows use fibre density. The last uses ultra-processed food (UPF) energy share. Reference values average 200 products.",
        "Intervals cover eight contrasts. B. Both groups are pooled. Open circles denote ordinary scores and diamonds denote constrained scores.",
        "Intervals in B are pointwise. Estimates condition on training weights. Both diet and gut composition were measured twice in panel B.",
    ])
    return f


def render(data, folder):
    f = draw(parse(data))
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    texts = f.axes[0].texts
    boxes = [t.get_window_extent(renderer) for t in texts]
    for i, box in enumerate(boxes):
        check(all(f.bbox.contains(x, y) for x, y in box.get_points()), "clipped "+texts[i].get_text())
        for j, other in enumerate(boxes[:i]):
            check(not box.overlaps(other), "overlap "+texts[i].get_text()+" and "+texts[j].get_text())
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "svg"]:
        f.savefig(folder/("specificity."+ext), dpi=330, metadata={"Date": None} if ext == "svg" else {})
    plt.close(f)


def report(files):
    for name, data in files.items():
        lines = data.splitlines()
        print(name, fingerprint(data))
        for i in range(0, len(lines), 8):
            print(i+1, " ".join(fingerprint(row)[:8] for row in lines[i:i+8]))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="new alphanumeric label for an internal archive")
    args = parser.parse_args()
    verify()
    r = json.loads((WORK/OUT).read_bytes())
    check(r["source"] == integrity.verify(ROOT) and r["draws"] == 4999, "extension version")
    files = {"locked.txt": locked(rows_fixed()), "benchmark.txt": metrics(r)}
    report(files)
    target = (WORK/OUT).parent
    for name, data in files.items():
        t = target/name
        if not t.exists():
            t.write_bytes(data)
        check(t.read_bytes() == data, "existing table discrepancy")
    render(files["benchmark.txt"], target/"figures")
    if args.archive:
        check(args.archive.isalnum(), "archive tag")
        name = "results_specificity_"+args.archive+"_TRE_ONLY.zip"
        out = integrity.archive_dir(WORK)/name
        assets = ["summary.json", *files, "figures/specificity.png", "figures/specificity.svg"]
        buffer = io.BytesIO()
        with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as z:
            for f in assets:
                z.write(target/f, f)
            z.writestr("support.sha256", sha(Path(__file__))+"\n")
        data = buffer.getvalue()
        with ZipFile(io.BytesIO(data)) as z:
            check(z.testzip() is None, "invalid in-memory archive")
        # The study mount supports sequential writes only.
        with out.open("xb") as f:
            check(f.write(data) == len(data), "short archive write")
        check(fingerprint(data) == sha(out), "copy verification")
        with ZipFile(io.BytesIO(out.read_bytes())) as z:
            check(z.testzip() is None and all(z.read(f) == (target/f).read_bytes() for f in assets), "archive")
        print("ARCHIVED", out.name, out.stat().st_size, sha(out))


if __name__ == "__main__":
    main()
