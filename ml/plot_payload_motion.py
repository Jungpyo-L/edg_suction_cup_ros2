#!/usr/bin/env python3
"""Pressure time series from payload_motion_experiment.py runs.

    python3 ml/plot_payload_motion.py ~/EDG_Experiment/*/DataLog_*Payload_motion*.mat
    python3 ml/plot_payload_motion.py run.mat --out data/ml/figs/2026-12-04

For each run (one object mass) it writes:
  <run>_overview.png       the whole run: every chamber, the arm's speed, and
                           each move's name, to see drift and any seal loss
  <run>_<move>.png         one figure per move (x+ ... z-, sq+/sq- square, ci+/ci- circle, rx+ ... rz-):
                           a grid of speed (rows) x acceleration (columns),
                           each cell the chambers' pressure change during the
                           move with the arm's speed below it
and prints a table of the largest pressure change in each move.

Pressure is shown as the change from the 0.5 s before the move started, so
small dynamic changes are visible on top of the vacuum level. Every cell of a
figure shares its y range, so cells compare directly. Grey bands mark where the
commanded speed is changing (speed-up and slow-down); the arm moves out, holds,
and comes back within each cell.
"""

import argparse
import os
import re
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from curvature_classifier import column, read_table

MOVE_NAMES = ("x+", "x-", "y+", "y-", "z+", "z-",
              "sq+", "sq-", "ci+", "ci-",
              "rx+", "rx-", "ry+", "ry-", "rz+", "rz-")
ROTATION = 1   # move_table kind for tilts/twists; 0 linear, 2 square, 3 circle
# Categorical slots 1-4 of the reference palette, fixed order: chamber 1 is
# always blue whatever the run.
CHAMBER_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT = "#1f1f1f"
TEXT_2 = "#6b6b6b"
GRID = "#e6e6e6"
BAND = "#ececec"
SPEED_COLOR = "#6b6b6b"
PRE = 0.5      # s of baseline before each move
POST = 1.0     # s shown after each move returns


def load(path):
    mat = loadmat(path, squeeze_me=True)
    pressure = read_table(mat, "SensorPacket")
    if pressure is None:
        raise ValueError("no /SensorPacket logged")
    columns, data = pressure
    chambers = sorted((int(m.group(1)), i) for i, name in enumerate(columns)
                      for m in [re.search(r"data\[(\d+)\]$", name)] if m)
    try:
        n = int(np.nanmedian(column(pressure, lambda c: c.endswith(".ch"), "ch")))
        chambers = chambers[:n]
    except KeyError:
        pass
    moves = np.atleast_2d(mat.get("move_table", np.zeros((0, 10))))
    trace = np.atleast_2d(mat.get("tcp_trace", np.zeros((0, 19))))
    if moves.size == 0 or moves.shape[1] != 10:
        raise ValueError("no move_table: not a payload_motion_experiment run")
    mass = float(mat.get("mass", np.nan))
    return dict(
        path=path,
        name=os.path.splitext(os.path.basename(path))[0],
        mass=mass,
        label=str(mat.get("label", "")).strip(),
        p_t=data[:, 0],
        p=np.column_stack([data[:, i] for _, i in chambers]),
        moves=moves,
        tcp=trace,
    )


def speed_of(run, kind):
    """(time, commanded speed) for one move kind: linear in mm/s, rotation in
    deg/s. The commanded speed is smooth, unlike the measured one."""
    tcp = run["tcp"]
    if tcp.size == 0:
        return np.zeros(0), np.zeros(0)
    if kind != ROTATION:
        return tcp[:, 0], np.linalg.norm(tcp[:, 13:16], axis=1) * 1e3
    return tcp[:, 0], np.degrees(np.linalg.norm(tcp[:, 16:19], axis=1))


def ramps(t, v):
    """Spans where the commanded speed is changing."""
    if len(t) < 3:
        return []
    dv = np.abs(np.gradient(v, t))
    changing = dv > 0.05 * max(np.nanmax(dv), 1e-9)
    spans, start = [], None
    for ti, on in zip(t, changing):
        if on and start is None:
            start = ti
        elif not on and start is not None:
            spans.append((start, ti))
            start = None
    if start is not None:
        spans.append((start, t[-1]))
    return spans


def move_name(row):
    kind, axis, sign = int(row[1]), int(row[2]), row[3]
    end = "+" if sign > 0 else "-"
    if kind == 2:
        return "sq" + end
    if kind == 3:
        return "ci" + end
    return ("r" if kind == ROTATION else "") + "xyz"[axis] + end


def cut(run, row):
    """Pressure change (Pa) and time from out-start for one move."""
    t0, t_end = row[6], row[9]
    window = (run["p_t"] >= t0 - PRE) & (run["p_t"] <= t_end + POST)
    before = (run["p_t"] >= t0 - PRE) & (run["p_t"] < t0)
    if not window.any() or not before.any():
        return None
    base = np.median(run["p"][before], axis=0)
    return run["p_t"][window] - t0, run["p"][window] - base


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=7, length=2)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def title_of(run):
    text = "%g g" % run["mass"] if np.isfinite(run["mass"]) else run["name"]
    if run["label"]:
        text += " (%s)" % run["label"]
    return text


def overview(run, out, plt):
    fig, (ax_p, ax_v) = plt.subplots(
        2, 1, figsize=(14, 5.5), sharex=True,
        gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08))
    t0 = run["p_t"][0]
    for c in range(run["p"].shape[1]):
        ax_p.plot(run["p_t"] - t0, run["p"][:, c] / 1e3, lw=1.0,
                  color=CHAMBER_COLORS[c % 4], label="chamber %d" % (c + 1))
    t, v = speed_of(run, 0)
    tr, w = speed_of(run, 1)
    if len(t):
        ax_v.plot(t - t0, v, lw=1.0, color=SPEED_COLOR, label="linear (mm/s)")
        ax_v.plot(tr - t0, w, lw=1.0, color=SPEED_COLOR, ls=":",
                  label="rotation (deg/s)")
    for row in run["moves"]:
        ax_p.text(row[6] - t0, 1.0, move_name(row), transform=ax_p.get_xaxis_transform(),
                  fontsize=6, color=TEXT_2, ha="left", va="bottom", rotation=90)
    for ax in (ax_p, ax_v):
        style(ax)
    ax_p.set_ylabel("pressure (kPa abs)", color=TEXT, fontsize=8)
    ax_v.set_ylabel("commanded\nspeed", color=TEXT, fontsize=8)
    ax_v.set_xlabel("time in run (s)", color=TEXT, fontsize=8)
    ax_p.legend(loc="lower left", fontsize=7, frameon=False,
                ncol=run["p"].shape[1])
    ax_v.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
    fig.suptitle("%s: whole run" % title_of(run), color=TEXT, fontsize=10,
                 x=0.01, ha="left", y=0.99)
    path = os.path.join(out, "%s_overview.png" % run["name"])
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def direction_figure(run, name, rows, out, plt):
    """Grid of speed (rows) x acceleration (columns) for one move direction."""
    kind = int(rows[0][1])
    speeds = sorted(set(round(r[4], 6) for r in rows))
    accs = sorted(set(round(r[5], 6) for r in rows))
    cuts = {}
    for row in rows:
        piece = cut(run, row)
        if piece is not None:
            cuts[(round(row[4], 6), round(row[5], 6))] = (row, piece)
    if not cuts:
        return None
    spread = max(np.nanmax(np.abs(dp)) for _, (_, dp) in cuts.values())
    limit = max(spread * 1.1, 5.0)
    t_max = max(t[-1] for _, (t, _) in cuts.values())
    v_max = max(r[4] for r in rows) * (1e3 if kind != ROTATION else 1.0)
    t_all, v_all = speed_of(run, kind)
    unit = "mm/s" if kind != ROTATION else "deg/s"

    fig = plt.figure(figsize=(3.6 * len(accs) + 0.6, 2.5 * len(speeds) + 0.8))
    outer = fig.add_gridspec(len(speeds), len(accs), hspace=0.45, wspace=0.18)
    handles = None
    for i, speed in enumerate(speeds):
        for j, acc in enumerate(accs):
            cell = outer[i, j].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
            ax_p = fig.add_subplot(cell[0])
            ax_v = fig.add_subplot(cell[1], sharex=ax_p)
            style(ax_p)
            style(ax_v)
            ax_p.set_ylim(-limit, limit)
            ax_v.set_ylim(0, v_max * 1.15)
            ax_p.set_xlim(-PRE, t_max)
            plt.setp(ax_p.get_xticklabels(), visible=False)
            speed_txt = ("%.0f mm/s" % (speed * 1e3)) if kind != ROTATION else ("%.0f deg/s" % speed)
            acc_txt = ("%.1f m/s²" % acc) if kind != ROTATION else ("%.0f deg/s²" % acc)
            ax_p.set_title("%s, %s" % (speed_txt, acc_txt), fontsize=8,
                           color=TEXT, loc="left")
            if (speed, acc) not in cuts:
                ax_p.text(0.5, 0.5, "not recorded", transform=ax_p.transAxes,
                          ha="center", color=TEXT_2, fontsize=8)
                continue
            row, (t, dp) = cuts[(speed, acc)]
            near = (t_all >= row[6] - PRE) & (t_all <= row[9] + POST)
            for a, b in ramps(t_all[near], v_all[near]):
                for ax in (ax_p, ax_v):
                    ax.axvspan(a - row[6], b - row[6], color=BAND, lw=0, zorder=0)
            ax_p.axhline(0, color=TEXT_2, lw=0.6, zorder=1)
            lines = []
            for c in range(dp.shape[1]):
                lines += ax_p.plot(t, dp[:, c], lw=1.0, color=CHAMBER_COLORS[c % 4],
                                   label="chamber %d" % (c + 1), zorder=2)
            handles = handles or lines
            ax_v.plot(t_all[near] - row[6], v_all[near], lw=1.0, color=SPEED_COLOR)
            if j == 0:
                ax_p.set_ylabel("Δ pressure (Pa)", fontsize=8, color=TEXT)
                ax_v.set_ylabel(unit, fontsize=7, color=TEXT)
            if i == len(speeds) - 1:
                ax_v.set_xlabel("time from move start (s)", fontsize=8, color=TEXT)
    fig.suptitle("%s, move %s" % (title_of(run), name), color=TEXT,
                 fontsize=11, x=0.01, ha="left", y=1.0)
    fig.text(0.01, 0.965, "Chamber pressure change from the 0.5 s before the "
             "move (out, hold, back; squares and circles end where they start). "
             "Grey bands: speeding up / slowing down.",
             color=TEXT_2, fontsize=8, ha="left")
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955),
                   ncol=len(handles), fontsize=8, frameon=False)
    safe = name.replace("+", "pos").replace("-", "neg")
    path = os.path.join(out, "%s_%s.png" % (run["name"], safe))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def summary(run):
    print("\n%s  (%s)" % (title_of(run), run["name"]))
    print("  move  speed      acc        peak |dp| per chamber (Pa)")
    for row in run["moves"]:
        piece = cut(run, row)
        kind = int(row[1])
        speed = "%5.0f %s" % (row[4] * 1e3 if kind != ROTATION else row[4],
                              "mm/s " if kind != ROTATION else "deg/s")
        acc = "%5.1f %s" % (row[5], "m/s2 " if kind != ROTATION else "deg/s2")
        if piece is None:
            print("  %-5s %s %s  (no pressure in window)" % (move_name(row), speed, acc))
            continue
        peaks = np.nanmax(np.abs(piece[1]), axis=0)
        print("  %-5s %s %s  %s" % (move_name(row), speed, acc,
                                     "  ".join("%7.0f" % p for p in peaks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="payload_motion .mat files")
    parser.add_argument("--out", default=".", help="folder for the PNGs")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    for path in args.runs:
        try:
            run = load(path)
        except Exception as exc:
            print("skipping %s: %s" % (path, exc))
            continue
        written = [overview(run, args.out, plt)]
        names = [move_name(r) for r in run["moves"]]
        for name in MOVE_NAMES:
            rows = [r for r, n in zip(run["moves"], names) if n == name]
            if rows:
                written.append(direction_figure(run, name, rows, args.out, plt))
        summary(run)
        for item in written:
            if item:
                print("  wrote %s" % item)


if __name__ == "__main__":
    main()
