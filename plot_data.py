#!/usr/bin/env python3
"""
plot_thermo.py - plot thermo quantities for all replicas of each system.

Run from the project directory:  python plot_thermo.py
Output:  results/N<atoms>/<quantity>.svg   (e.g. results/N100/kinetic_energy.svg)

Style: 10 saturated colours; replicas 0-9 solid, replicas 10-19 dashed
(same 10 colours again).
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# thermo column name -> (file name, y-axis label)
QUANTITIES = {
    "KinEng": ("kinetic_energy",   "Kinetic energy"),
    "PotEng": ("potential_energy", "Potential energy"),
    "TotEng": ("total_energy",     "Total energy"),
    "Temp":   ("temperature",      "Temperature"),
    "Press":  ("pressure",         "Pressure"),
    "S/CPU":  ("steps_per_cpu_s",  "S/CPU (steps per s)"),
}

OUTDIR = "results"
SHOW_MEAN = True     # black mean line over all replicas
SMOOTH = 10          # rolling-mean window in thermo points (0 = raw data)
LW = 1.1             # replica line width

# 10 saturated, clearly different colours (no black: reserved for the mean)
COLORS = [
    "#e41a1c",  # red
    "#1f3fff",  # blue
    "#2ca02c",  # green
    "#ff7f00",  # orange
    "#8e24aa",  # purple
    "#00bcd4",  # cyan
    "#ff1fb4",  # magenta
    "#8c510a",  # brown
    "#d4a000",  # gold
    "#9acd00",  # lime
]
DASH = (0, (5, 2))   # dash pattern for replicas 10-19


def style_for(i):
    """Colour cycles every 10 replicas; second 10 are dashed."""
    return COLORS[i % 10], ("-" if (i // 10) % 2 == 0 else DASH)


def smooth(y, w):
    """Centered rolling mean; raw values kept at the edges."""
    if w is None or w < 2 or len(y) < w:
        return y
    ys = np.convolve(y, np.ones(w) / w, mode="same")
    h = w // 2
    ys[:h], ys[-h:] = y[:h], y[-h:]
    return ys


def parse_log(path):
    """Return dict: column name -> np.array, all runs of the log concatenated."""
    cols, rows = None, []
    last_step = None
    in_block = False
    with open(path, errors="replace") as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "Step" and "Temp" in tok:
                cols = tok
                in_block = True
                continue
            if in_block:
                if tok[0] == "Loop":              # end of this run
                    in_block = False
                    continue
                if len(tok) != len(cols):         # warnings etc.
                    continue
                try:
                    vals = [float(x) for x in tok]
                except ValueError:
                    continue
                step = vals[0]
                # first row of a run repeats the last step of the previous run
                if last_step is not None and step == last_step:
                    continue
                last_step = step
                rows.append(vals)
    if not rows:
        return None
    data = np.array(rows)
    return {c: data[:, i] for i, c in enumerate(cols)}


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def main():
    systems = sorted(
        # [d for d in glob.glob("N*") if os.path.isdir(d) and re.fullmatch(r"N\d+", d)],
        [d for d in glob.glob("N*")],
        key=natural_key,
    )
    if not systems:
        sys.exit("No N* directories found. Run from the project directory.")

    for sysdir in systems:
        logs = sorted(glob.glob(os.path.join(sysdir, "rep_*", "log.lammps")))
        # logs = sorted(glob.glob(os.path.join(sysdir, "rep_*", "log.lammps")))
        reps = {}
        for lg in logs:
            d = parse_log(lg)
            if d is not None:
                reps[os.path.basename(os.path.dirname(lg))] = d
        if not reps:
            print(f"{sysdir}: no thermo data, skipping")
            continue

        outdir = os.path.join(OUTDIR, sysdir)
        os.makedirs(outdir, exist_ok=True)

        for col, (fname, label) in QUANTITIES.items():
            fig, ax = plt.subplots(figsize=(11, 5.5))
            curves = []
            for i, (rep, d) in enumerate(sorted(reps.items())):
                if col not in d:
                    continue
                x, y = d["Step"] / 1e6, d[col]
                if col == "S/CPU":                # drop the 0 at start of each run
                    m = y > 0
                    x, y = x[m], y[m]
                y = smooth(y, SMOOTH)
                color, ls = style_for(i)
                ax.plot(x, y, lw=LW, color=color, ls=ls, label=rep)
                curves.append((x, y))

            if not curves:
                plt.close(fig)
                continue

            if SHOW_MEAN and len(curves) > 1:
                grid = max(curves, key=lambda c: len(c[0]))[0]
                mean = np.mean([np.interp(grid, x, y) for x, y in curves], axis=0)
                ax.plot(grid, mean, color="k", lw=2.2, label="mean")

            ax.set_xlabel("Step (millions)")
            ax.set_ylabel(label)
            sm = f", smoothed over {SMOOTH} pts" if SMOOTH and SMOOTH > 1 else ""
            ax.set_title(f"{sysdir}: {label} ({len(reps)} replicas{sm})")
            ax.grid(alpha=0.3)
            ax.legend(ncol=2, fontsize=7, loc="center left",
                      bbox_to_anchor=(1.01, 0.5), frameon=False,
                      handlelength=3.5)
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, f"{fname}.svg"))
            plt.close(fig)

        print(f"{sysdir}: {len(reps)} replicas -> {outdir}/")


if __name__ == "__main__":
    main()