"""Figures for the 2-D vs 3-D golf study (reads results3d/metrics3d.json)."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from golf3d import core as G

R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results3d/metrics3d.json"))
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs3d"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7})
INK, FO_C, DTL_C, TRI_C, LIFT_C = "#1c2b22", "#2e6b8a", "#b08b45", "#2e7d4f", "#b5532e"
M = list(R["ground_truth"].keys())
short = {m: m.replace(" rotation", " rot.").replace(" @", "\n@") for m in M}

# Fig A: per-metric error, 2-D (FO, DTL) vs 3-D (triangulation, lifting) at 5 px noise
noise = "5px"
rows = [("2-D face-on", R["E1"][f"face-on|5px"], FO_C), ("2-D down-the-line", R["E1"]["down-the-line|5px"], DTL_C),
        ("3-D two-camera triangulation", R["E2"]["5px"]["metrics"], TRI_C)]
k_lift = [k for k in R["E3"] if k.startswith("non-golf") and k.endswith("|5.0px")]
for k in k_lift:
    rows.append((f"3-D lifting, {k.split('|')[1]} (non-golf training)", R["E3"][k]["metrics"], LIFT_C if "face" in k else "#d98b6a"))
k_ft = [k for k in R["E3"] if k.startswith("+ golf")]
for k in k_ft:
    rows.append((f"3-D lifting, {k.split('|')[1]} (+golf fine-tune)", R["E3"][k]["metrics"], "#7a2f1a" if "face" in k else "#c9a27e"))
fig, ax = plt.subplots(figsize=(7.2, 2.8))
x = np.arange(len(M)); w = 0.8 / len(rows)
for i, (name, d, c) in enumerate(rows):
    ax.bar(x + (i - (len(rows) - 1) / 2) * w, [min(d[m], 60) for m in M], w, color=c, label=name)
ax.set_xticks(x, [short[m] for m in M], fontsize=6.5)
ax.set_ylabel("mean absolute error (deg)")
ax.set_ylim(0, 62)
ax.set_title("Golf metrics at 5 px keypoint noise: 2-D measurement vs. 3-D reconstruction (bars capped at 60 deg)", fontsize=8)
ax.legend(ncol=2, loc="upper right", fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figA_metric_errors.png"), dpi=300); plt.close(fig)

# Fig B: sensitivity to camera azimuth (noise-free 2-D)
sw = R["E1"]["azimuth_sweep"]; az = sorted(int(a) for a in sw)
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for m, c in [("Thorax rotation @top", FO_C), ("Pelvis rotation @top", DTL_C), ("X-factor @top", TRI_C), ("Lead elbow @top", LIFT_C), ("Spine tilt @address", "#5e7a69")]:
    ax.plot(az, [sw[str(a)][m] for a in az], color=c, lw=1.2, label=m.replace(" @", " @ "))
ax.axvline(45, color="grey", lw=0.6, ls=":")
ax.text(2, ax.get_ylim()[1] * 0.95, "face-on method", fontsize=6); ax.text(47, ax.get_ylim()[1] * 0.95, "DTL method", fontsize=6)
ax.set_xlabel("camera azimuth (0 = face-on, 90 = down-the-line)"); ax.set_ylabel("2-D error (deg), no noise")
ax.legend(fontsize=5.8, loc="center right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figB_azimuth.png"), dpi=300); plt.close(fig)

# Fig C: X-factor error vs keypoint noise
fig, ax = plt.subplots(figsize=(3.6, 2.4))
sig = [2, 5, 10]
for m, ls in [("X-factor @top", "-"), ("Thorax rotation @top", "--")]:
    ax.plot(sig, [R["E1"][f"face-on|{s}px"][m] for s in sig], color=FO_C, ls=ls, marker="o", ms=3, label=f"2-D face-on: {m.split(' @')[0]}")
    ax.plot(sig, [R["E2"][f"{s}px"]["metrics"][m] for s in sig], color=TRI_C, ls=ls, marker="s", ms=3, label=f"3-D triangulation: {m.split(' @')[0]}")
ax.set_xlabel("2-D keypoint noise (px, 1920x1080)"); ax.set_ylabel("error (deg)")
ax.legend(fontsize=5.8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figC_noise.png"), dpi=300); plt.close(fig)
print("figures in", OUT)
