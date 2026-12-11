"""Camera location labels: where the person stands, in room metres, from the camera pictures.

Only used while recording, to teach the model. The finished model never sees the camera.

    python -m wisense.camera pose yolo11m-pose.pt <session_dir> [...]   # 1. find the person in every picture
    python -m wisense.camera locate <session_dir> [...] --write        # 2. picture position -> floor position

Step 1 runs YOLO11 pose (pip install ultralytics) on <session>/thumbs/*.jpg and writes pose_yolo.json.
Step 2 writes camloc.npz (t, xy) and camloc_report.json:
- Calibration comes from the coach protocol itself: in the steps still_center / still_n1..n4 the person stands
  at known spots (the middle and the four corners of the square, ``--inset`` metres in from the walls). The
  head pixel (and the feet pixel when visible) at those spots gives 3D-2D pairs. A pinhole camera (unknown
  focal length, no distortion) is fitted with OpenCV solvePnP to all recordings that share the same view.
- Per picture: feet visible -> ray to the floor (z = 0); otherwise head ray to the head height (lower when the
  pose looks seated). Positions outside the square (+- 0.3 m) are dropped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

W_IMG, H_IMG = 960, 540
SPOTS = {"still_center": "c", "still_n1": (0, 0), "still_n2": (0, 1), "still_n4": (1, 0), "still_n3": (1, 1)}
HEAD = [0, 1, 2, 3, 4]
ANK = [15, 16]


def spot_xy(code, size, inset):
    if code == "c":
        return np.array([size / 2, size / 2])
    return np.array([inset if code[0] == 0 else size - inset, inset if code[1] == 0 else size - inset])


def settled(pixels):
    """True if all pixels are within 25 px of their median: the person stood still."""
    return float(np.abs(pixels - np.median(pixels, 0)).max()) <= 25


def frame_points(dets, prev=None):
    """Pick the person -> dict(head=(u,v)|None, feet=(u,v)|None, seated=bool, box) or None."""
    cand = [d for d in dets if d["conf"] >= 0.4 and d["box"][3] - d["box"][1] >= 40]
    if not cand:
        return None
    if prev is not None:
        d = min(cand, key=lambda d: np.hypot((d["box"][0] + d["box"][2]) / 2 - prev[0], d["box"][1] - prev[1])
                - 300 * d["conf"])
    else:
        d = max(cand, key=lambda d: d["conf"] * (d["box"][3] - d["box"][1]))
    kp = np.array(d["kp"])
    hv = kp[HEAD][kp[HEAD][:, 2] > 0.5]
    head = hv[:, :2].mean(0) if len(hv) >= 2 else None
    av = kp[ANK][kp[ANK][:, 2] > 0.6]
    feet = av[:, :2].mean(0) if len(av) >= 1 else None
    # seated: thighs close to horizontal (knee about as high as hip) relative to the torso length
    hip, knee, sh = kp[[11, 12]], kp[[13, 14]], kp[[5, 6]]
    seated = False
    if (hip[:, 2] > 0.5).all() and (knee[:, 2] > 0.5).all() and (sh[:, 2] > 0.5).all():
        torso = abs(hip[:, 1].mean() - sh[:, 1].mean())
        thigh = abs(knee[:, 1].mean() - hip[:, 1].mean())
        seated = torso > 10 and thigh < 0.45 * torso
    return {"head": head, "feet": feet, "seated": seated, "box": d["box"], "conf": d["conf"]}


def fit_camera(obj, img):
    """Grid search on focal length, solvePnP for the pose -> (f, rvec, tvec, rms px)."""
    best = None
    for f in np.arange(300, 2000, 10.0):
        K = np.array([[f, 0, W_IMG / 2], [0, f, H_IMG / 2], [0, 0, 1]], np.float64)
        ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, rv, tv)
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        rms = float(np.sqrt(((pr[:, 0] - img) ** 2).sum(1).mean()))
        if best is None or rms < best[3]:
            best = (f, rv, tv, rms)
    return best


def ray_to_plane(uv, z, f, rv, tv):
    """Follow the ray through pixel uv until it reaches height z -> (x, y), or None if it never does."""
    R, _ = cv2.Rodrigues(rv)
    C = (-R.T @ tv).ravel()                                   # camera centre in room coordinates
    d = R.T @ np.array([(uv[0] - W_IMG / 2) / f, (uv[1] - H_IMG / 2) / f, 1.0])
    if abs(d[2]) < 1e-9:
        return None
    s = (z - C[2]) / d[2]
    if s <= 0:
        return None
    return (C + s * d)[:2]


def fit_spots(heads, feet, head_z):
    """Fit the camera to the head spots (at height head_z) and the feet spots (on the floor)."""
    obj = np.array([[*xy, head_z] for xy, *_ in heads] + [[*xy, 0.0] for xy, *_ in feet], np.float64)
    img = np.array([uv for _, uv, *_ in heads + feet], np.float64)
    return fit_camera(obj, img)


def find_people(weights: str, sessions: list[str]):
    """Step 1: YOLO pose on every picture of the recordings -> <session>/pose_yolo.json."""
    from ultralytics import YOLO
    model = YOLO(weights)
    for s in sessions:
        files = sorted(glob.glob(os.path.join(s, "thumbs", "*.jpg")))
        out = []
        for i in range(0, len(files), 16):
            results = model.predict(files[i:i + 16], verbose=False, conf=0.25, classes=[0], imgsz=960)
            for fn, r in zip(files[i:i + 16], results):
                dets = [{"box": [round(v, 1) for v in b.xyxy[0].tolist()], "conf": round(float(b.conf), 3),
                         "kp": [[round(u, 1), round(v, 1), round(c, 2)]
                                for (u, v), c in zip(kp.xy[0].tolist(), kp.conf[0].tolist())]}
                        for b, kp in zip(r.boxes, r.keypoints)]
                out.append({"t": float(os.path.basename(fn)[:-4]), "dets": dets})   # file name = hub time
        with open(os.path.join(s, "pose_yolo.json"), "w") as f:
            json.dump(out, f)
        print(s, len(out), "pictures,", sum(1 for o in out if o["dets"]), "with a person", flush=True)


def locate(a):
    """Step 2: calibrate the camera and turn every picture into a floor position."""
    data = {}
    for sdir in a.sessions:
        frames = json.load(open(os.path.join(sdir, "pose_yolo.json")))
        steps = json.load(open(os.path.join(sdir, "steps.json")))
        pts, prev = [], None
        for fr in frames:
            p = frame_points(fr["dets"], prev)
            if p is not None:
                prev = ((p["box"][0] + p["box"][2]) / 2, p["box"][1])
            pts.append((fr["t"], p))
        data[sdir] = (steps, pts)

    # ---- calibration spots (xy, pixel, session, step): heads at an unknown height hz, feet at 0
    heads, feets = [], []
    for sdir, (steps, pts) in data.items():
        for st in steps:
            if st["step"] not in SPOTS:
                continue
            xy = spot_xy(SPOTS[st["step"]], a.size, a.inset)
            # only the last seconds of the step: people are often still walking to the spot at the start
            sel = [p for t, p in pts if st["t1"] - 6 <= t <= st["t1"] - 0.5 and p is not None]
            h = np.array([p["head"] for p in sel if p["head"] is not None])
            fe = np.array([p["feet"] for p in sel if p["feet"] is not None])
            if len(h) >= 3 and settled(h):
                heads.append((xy, np.median(h, 0), sdir, st["step"]))
            else:
                print(f"  calibration: {os.path.basename(sdir)} {st['step']} skipped "
                      "(person not settled at the end)")
            if len(fe) >= 3 and len(fe) >= 0.6 * len(sel) and settled(fe):
                feets.append((xy, np.median(fe, 0), sdir, st["step"]))

    # the head height is not known: try a range and keep the one the camera fits best
    fits = {hz: fit_spots(heads, feets, hz) for hz in np.arange(1.40, 1.86, 0.02)}
    hz = min((hz for hz in fits if fits[hz]), key=lambda hz: fits[hz][3])   # smallest reprojection error
    f, rv, tv, rms = fits[hz]
    R, _ = cv2.Rodrigues(rv)
    C = (-R.T @ tv).ravel()
    print(f"calibration: {len(heads)} head spots + {len(feets)} feet spots, head height {hz:.2f} m, "
          f"focal {f:.0f} px, camera at x={C[0]:.2f} y={C[1]:.2f} z={C[2]:.2f} m, reprojection {rms:.1f} px")

    # leave-one-spot-out check: refit without one spot, locate that spot from its head pixel
    loo = []
    for i, (xy, uv, sdir, step) in enumerate(heads):
        other_heads = heads[:i] + heads[i + 1:]
        other_feet = [spot for spot in feets if spot[2:] != (sdir, step)]
        f_i, rv_i, tv_i, _ = fit_spots(other_heads, other_feet, hz)
        p = ray_to_plane(uv, hz, f_i, rv_i, tv_i)
        if p is None:
            p = np.array([np.nan, np.nan])
        e = float(np.linalg.norm(p - xy))
        loo.append(e)
        print(f"  check {os.path.basename(sdir)} {step:13s}: true {xy}, "
              f"camera says ({p[0]:.2f}, {p[1]:.2f}), error {e:.2f} m")
    print(f"leave-one-spot-out error: median {np.nanmedian(loo):.2f} m, max {np.nanmax(loo):.2f} m")
    calibration = {
        "head_z": round(float(hz), 2), "focal_px": round(float(f)), "rms_px": round(rms, 1),
        "camera_xyz": [round(float(v), 2) for v in C], "inset_m": a.inset,
        "loo_median_m": round(float(np.median(loo)), 2), "loo_max_m": round(float(np.max(loo)), 2),
    }

    # ---- per picture positions; src: 0 = feet, 1 = head standing, 2 = head seated
    lim = (-0.3, a.size + 0.3)
    for sdir, (steps, pts) in data.items():
        T, XY, SRC = [], [], []
        for t, p in pts:
            if p is None:
                continue
            q, src = None, None
            if p["feet"] is not None:
                q, src = ray_to_plane(p["feet"], 0.0, f, rv, tv), 0
            if q is None and p["head"] is not None:
                z = hz - (a.seat_drop if p["seated"] else 0.0)
                q, src = ray_to_plane(p["head"], z, f, rv, tv), 2 if p["seated"] else 1
            if q is None or not (lim[0] <= q[0] <= lim[1] and lim[0] <= q[1] <= lim[1]):
                continue
            T.append(t)
            XY.append(np.clip(q, 0, a.size))
            SRC.append(src)
        T, XY, SRC = np.array(T), np.array(XY, np.float32).reshape(-1, 2), np.array(SRC, np.int8)
        rep = {"calibration": calibration, "pictures": len(pts), "points": int(len(T)), "steps": []}
        print(f"\n{os.path.basename(sdir)}: {len(pts)} pictures, {len(T)} positions")
        for st in steps:
            m = (T >= st["t0"]) & (T <= st["t1"])
            in_step = [p for t, p in pts if st["t0"] <= t <= st["t1"]]
            row = {"step": st["step"], "pictures": len(in_step),
                   "person_seen": sum(1 for p in in_step if p is not None), "positions": int(m.sum())}
            if m.any():
                med = np.median(XY[m], 0)
                row["median_xy"] = [round(float(v), 2) for v in med]
                row["spread_m"] = round(float(np.median(np.linalg.norm(XY[m] - med, axis=1))), 2)
                row["seated_share"] = round(float((SRC[m] == 2).mean()), 2)
                if st["step"] in SPOTS:
                    row["expected_xy"] = spot_xy(SPOTS[st["step"]], a.size, a.inset).tolist()
            rep["steps"].append(row)
            print("  " + json.dumps(row))
        if a.write:
            np.savez(os.path.join(sdir, "camloc.npz"), t=T, xy=XY, src=SRC)
            json.dump(rep, open(os.path.join(sdir, "camloc_report.json"), "w"), indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Camera location labels for WiSense recordings.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pose", help="YOLO pose on the pictures -> pose_yolo.json")
    p.add_argument("weights", help="e.g. yolo11m-pose.pt")
    p.add_argument("sessions", nargs="+")
    q = sub.add_parser("locate", help="calibrate and write camloc.npz")
    q.add_argument("sessions", nargs="+")
    q.add_argument("--inset", type=float, default=0.5, help="calibration spots: metres in from the walls")
    q.add_argument("--size", type=float, default=5.25, help="side of the square (m)")
    q.add_argument("--seat-drop", type=float, default=0.45, help="head is this much lower when seated (m)")
    q.add_argument("--write", action="store_true", help="write camloc.npz (otherwise only print the report)")
    a = ap.parse_args(argv)
    if a.cmd == "pose":
        find_people(a.weights, a.sessions)
        return 0
    return locate(a)


if __name__ == "__main__":
    sys.exit(main())
