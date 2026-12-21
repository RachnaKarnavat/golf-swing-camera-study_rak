"""Why 3-D for golf? Ground-truth study on CMU motion-capture golf swings.

    python run_3d.py --cmu cmu/data           # full study (~30-60 min on a laptop CPU)
    python run_3d.py --cmu cmu/data --quick   # smoke test

Experiments
 E1  2-D measurement error: project each 3-D swing into virtual cameras (face-on, down-the-line and
     every 5 deg in between, plus elevations) and compare golf metrics measured in the image with the
     3-D ground truth.
 E2  Two-camera triangulation (face-on + down-the-line) with 2-D keypoint noise of 0-10 px.
 E3  Monocular 2-D->3-D lifting: a temporal network trained only on non-golf CMU motions, tested on
     the golf swings from a single face-on or down-the-line camera; optional fine-tuning on the other
     swings of the same golfer (leave-one-swing-out).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from golf3d import core as G, lifting as L

ap = argparse.ArgumentParser()
ap.add_argument("--cmu", default="cmu/data")
ap.add_argument("--out", default="results3d")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--noise", type=float, default=5.0, help="2-D keypoint noise (px, 1920x1080) for E3")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 2)
LOG = open(os.path.join(args.out, "log.txt"), "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


R = {}
PS = {}
def abs_err(est, idx=None):
    ss = swings if idx is None else [swings[i] for i in idx]
    return [[abs(e[m] - x["gt"][m]) for m in METRICS] for e, x in zip(est, ss)]
METRICS = list(G.metrics3d(np.zeros((4, 16, 3)) + np.random.rand(4, 16, 3), [0, 1, 2, 3]).keys())

# ---------------------------------------------------------------- golf swings (ground truth)
golf_files = [os.path.join(args.cmu, "064", f"64_{i:02d}.bvh") for i in range(1, 11)]
swings = []
for f in golf_files:
    X, fps = G.load(f, fps_out=60)
    ev0 = G.events(X, fps)
    Y = G.align(X, ev0[0])
    ev = G.events(Y, fps)
    swings.append(dict(name=os.path.basename(f), X=Y, ev=ev, fps=fps, gt=G.metrics3d(Y, ev)))
log("golf swings:", len(swings), "fps", swings[0]["fps"])
R["ground_truth"] = {m: [float(s["gt"][m]) for s in swings] for m in METRICS}
R["swings"] = [dict(name=s["name"], events=s["ev"]) for s in swings]


def err_table(est_list):
    """Mean absolute error per metric over swings."""
    return {m: float(np.mean([abs(e[m] - s["gt"][m]) for e, s in zip(est_list, swings)])) for m in METRICS}


# ---------------------------------------------------------------- E1: 2-D measurement error vs camera placement
FO, DTL = G.camera(0), G.camera(90)
R["E1"] = {}
for name, cam, view in [("face-on", FO, "FO"), ("down-the-line", DTL, "DTL")]:
    est = [G.metrics2d(G.project(s["X"], cam), s["ev"], view) for s in swings]
    R["E1"][name] = err_table(est)
    R["E1"][name + " (signed bias)"] = {m: float(np.mean([e[m] - s["gt"][m] for e, s in zip(est, swings)])) for m in METRICS}
    log("E1", name, {k: round(v, 1) for k, v in R["E1"][name].items()})
# the same with 2-D keypoint noise (as from a real detector), averaged over 20 noise draws
rng1 = np.random.default_rng(7)
for sigma in [2, 5, 10]:
    for name, cam, view in [("face-on", FO, "FO"), ("down-the-line", DTL, "DTL")]:
        errs = []
        for _ in range(20):
            est = [G.metrics2d(G.project(s["X"], cam) + rng1.normal(0, sigma, (len(s["X"]), 16, 2)), s["ev"], view) for s in swings]
            errs.append(err_table(est))
            PS.setdefault(f"2d|{name}|{sigma}", []).append(abs_err(est))
        R["E1"][f"{name}|{sigma}px"] = {m: float(np.mean([e[m] for e in errs])) for m in METRICS}
        log("E1", name, sigma, "px", {k: round(v, 1) for k, v in R["E1"][f"{name}|{sigma}px"].items()})
# best 2-D view per metric (what a two-camera 2-D system can do at best)
R["E1"]["best 2-D view per metric"] = {m: min(R["E1"]["face-on"][m], R["E1"]["down-the-line"][m]) for m in METRICS}
# sensitivity to camera misplacement around face-on and down-the-line
sweep = {}
for az in range(0, 91, 5):
    cam = G.camera(az)
    view = "FO" if az < 45 else "DTL"
    est = [G.metrics2d(G.project(s["X"], cam), s["ev"], view) for s in swings]
    sweep[az] = err_table(est)
R["E1"]["azimuth_sweep"] = sweep
elev = {}
for el in [0, 10, 20, 30]:
    for name, az, view in [("face-on", 0, "FO"), ("down-the-line", 90, "DTL")]:
        cam = G.camera(az, elevation_deg=el)
        est = [G.metrics2d(G.project(s["X"], cam), s["ev"], view) for s in swings]
        elev[f"{name}|{el}"] = err_table(est)
R["E1"]["elevation"] = elev
log("E1 done")

# ---------------------------------------------------------------- E2: triangulation
rng = np.random.default_rng(0)
R["E2"] = {}
for sigma in [0, 2, 5, 10]:
    tabs, mp = [], []
    for rep in range(1 if sigma == 0 else 5):
        est = []
        for s in swings:
            uvs = [G.project(s["X"], c) + rng.normal(0, sigma, (len(s["X"]), 16, 2)) for c in (FO, DTL)]
            X3 = G.triangulate(uvs, [FO, DTL])
            est.append(G.metrics3d(X3, s["ev"]))
            mp.append(G.mpjpe(X3, s["X"]))
        tabs.append(err_table(est))
        PS.setdefault(f"tri|{sigma}", []).append(abs_err(est))
    R["E2"][f"{sigma}px"] = dict(metrics={m: float(np.mean([t[m] for t in tabs])) for m in METRICS}, mpjpe_mm=1000 * float(np.mean(mp)))
    log("E2 sigma", sigma, "MPJPE %.1f mm" % R["E2"][f"{sigma}px"]["mpjpe_mm"], {k: round(v, 1) for k, v in R["E2"][f"{sigma}px"]["metrics"].items()})

# ---------------------------------------------------------------- E3: monocular lifting
train_dirs = ["006", "010", "012", "013", "014", "015", "042", "062", "079", "086", "102", "115", "124", "141", "143"]
seqs = []
for d in train_dirs:
    for f in sorted(glob.glob(os.path.join(args.cmu, d, "*.bvh"))):
        X, _ = G.load(f, fps_out=60)
        if len(X) > 40:
            seqs.append(X)
if args.quick:
    seqs = seqs[:40]
log("E3 training sequences (non-golf):", len(seqs), "frames", sum(len(s) for s in seqs))
epochs = 2 if args.quick else 14
net = L.train(seqs, epochs=epochs, per_epoch=20000 if args.quick else 60000, noise_px=args.noise, log=log)
torch.save(net.state_dict(), os.path.join(args.out, "lifter_nongolf.pt"))


def eval_lifter(net, cam, sigma, subset=None):
    est, mp, pa = [], [], []
    rng = np.random.default_rng(1)
    for i, s in enumerate(swings):
        if subset is not None and i not in subset:
            continue
        uv = G.project(s["X"], cam) + rng.normal(0, sigma, (len(s["X"]), 16, 2))
        Y = L.lift_sequence(net, uv, cam)
        Yw = Y + s["X"][:, :1]                                      # metrics only need root-relative pose
        est.append((i, G.metrics3d(Yw, s["ev"])))
        mp.append(G.mpjpe(Yw, s["X"])); pa.append(G.pa_mpjpe(Yw - Yw[:, :1], s["X"] - s["X"][:, :1]))
    errs = {m: float(np.mean([abs(e[m] - swings[i]["gt"][m]) for i, e in est])) for m in METRICS}
    return dict(per_swing=abs_err([e for _, e in est], [i for i, _ in est]), metrics=errs, mpjpe_mm=1000 * float(np.mean(mp)), pa_mpjpe_mm=1000 * float(np.mean(pa)))


R["E3"] = {}
for name, cam in [("face-on", FO), ("down-the-line", DTL)]:
    for sigma in [0, args.noise]:
        r = eval_lifter(net, cam, sigma)
        R["E3"][f"non-golf training|{name}|{sigma}px"] = r
        log("E3", name, sigma, "MPJPE %.1f PA %.1f" % (r["mpjpe_mm"], r["pa_mpjpe_mm"]), {k: round(v, 1) for k, v in r["metrics"].items()})

# leave-one-swing-out fine-tuning on the same golfer's other swings
if not args.quick:
    for name, cam in [("face-on", FO), ("down-the-line", DTL)]:
        parts = []
        for k in range(len(swings)):
            ft = L.TemporalLifter(); ft.load_state_dict(net.state_dict())
            others = [s["X"] for j, s in enumerate(swings) if j != k]
            ft = L.train(others + seqs[::10], epochs=3, per_epoch=20000, noise_px=args.noise, seed=10 + k, init=ft, lr=3e-4, log=lambda *a: None)
            parts.append(eval_lifter(ft, cam, args.noise, subset=[k]))
        PS[f"ft|{name}"] = [p["per_swing"][0] for p in parts]
        R["E3"][f"+ golf fine-tuning (leave-one-swing-out)|{name}|{args.noise}px"] = dict(
            metrics={m: float(np.mean([p["metrics"][m] for p in parts])) for m in METRICS},
            mpjpe_mm=float(np.mean([p["mpjpe_mm"] for p in parts])), pa_mpjpe_mm=float(np.mean([p["pa_mpjpe_mm"] for p in parts])))
        r = R["E3"][f"+ golf fine-tuning (leave-one-swing-out)|{name}|{args.noise}px"]
        log("E3 fine-tuned", name, "MPJPE %.1f PA %.1f" % (r["mpjpe_mm"], r["pa_mpjpe_mm"]), {k: round(v, 1) for k, v in r["metrics"].items()})

json.dump(R, open(os.path.join(args.out, "metrics3d.json"), "w"), indent=1)
json.dump(dict(PS=PS, METRICS=METRICS), open(os.path.join(args.out, "per_swing.json"), "w"))
log("done")
