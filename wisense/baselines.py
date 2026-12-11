"""Simple methods to compare WiSenseNet with, on exactly the same leave-one-recording-out test.

    python -m wisense.baselines --data <data folder> --sessions <id,id,id> [--out results/baselines.json]

B0  trivial:          always the most common answer of the training data, position = middle of the square
B1  motion threshold: "someone is there" when the average motion over all links is above a threshold
                      (chosen on the training recordings). No AI.
B2  random forest:    scikit-learn random forests (150 trees) on summary numbers of every link
                      (mean and spread over the 3 s window of each feature), one forest per task
Needs scikit-learn (pip install scikit-learn).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .config import ACTIVITIES, C_MOT
from .dataset import SPLIT_TRAIN, SPLIT_VAL, build_dataset
from .train import compute_metrics

CENTRE = (2.625, 2.625)     # middle of the 5.25 m square
KEYS = ["presence_acc", "presence_false_alarm_rate", "presence_miss_rate", "activity_acc", "activity_macro_f1",
        "loc_median_m", "loc_p90_m", "n_val_loc"]


def window_numbers(ds, idx):
    """Per window: (motion score for B1, summary features for B2).
    Motion score: the average motion feature over all usable links and bins.
    Summary: mean and spread over time of every feature of every link, plus mean and max over links."""
    scores, summaries = [], []
    for i in range(0, len(idx), 1024):
        b = ds.batch(idx[i:i + 1024])
        x, m = b["x"], b["mask"]                          # [B, L, T, F], [B, L]
        mot = x[..., C_MOT].mean((2, 3))
        scores.append((mot * m).sum(1) / np.maximum(m.sum(1), 1))
        per = np.concatenate([x.mean(2), x.std(2)], -1)   # [B, L, 2F]
        mm = m[..., None]
        pmean = (per * mm).sum(1) / np.maximum(mm.sum(1), 1)
        pmax = (per * mm).max(1)
        summaries.append(np.concatenate([per.reshape(len(x), -1), pmean, pmax, m], 1))
    return np.concatenate(scores), np.concatenate(summaries)


def as_raw(present, act, xy):
    """Turn hard answers into "model outputs" so that the same metric code can score them."""
    n = len(present)
    pl = np.where(present, 10.0, -10.0).astype(np.float32)
    cl = np.full((n, 4), -10, np.float32)
    cl[np.arange(n), np.asarray(present).astype(int)] = 10
    al = np.full((n, len(ACTIVITIES)), -10, np.float32)
    al[np.arange(n), act] = 10
    return pl, cl, al, np.asarray(xy, np.float32)


def forest(regression=False, leaf=2):
    cls = RandomForestRegressor if regression else RandomForestClassifier
    extra = {} if regression else {"class_weight": "balanced"}
    return cls(150, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1, random_state=0, **extra)


def run(data_root: str, session_ids: list[str]) -> dict:
    ds, _ = build_dataset(data_root, session_ids, log=lambda *a: None)
    w = ds.w
    results = {}
    for si, sid in enumerate(session_ids):
        tr = np.nonzero((w.sess != si) & (w.split == SPLIT_TRAIN))[0]
        te = np.nonzero((w.sess == si) & ((w.count != 0) | (w.split == SPLIT_VAL)))[0]
        wt, n = w.take(te), len(te)
        centre = np.tile(CENTRE, (n, 1))
        fold = {"n_train": int(len(tr)), "n_test": int(n)}

        t0 = time.time()                                  # the B2 time includes making its features
        s_tr, f_tr = window_numbers(ds, tr)
        s_te, f_te = window_numbers(ds, te)

        # B0: the most common answers
        majority = int(np.bincount(w.act[tr][w.act[tr] >= 0]).argmax())
        present = bool((w.count[tr] > 0).mean() >= 0.5)
        b0 = compute_metrics(as_raw(np.full(n, present), np.full(n, majority), centre), wt)

        # B1: one threshold on the motion level
        y_tr = w.count[tr] > 0
        candidates = np.quantile(s_tr, np.linspace(0.01, 0.99, 197))
        th = candidates[np.argmax([((s_tr > t) == y_tr).mean() for t in candidates])]
        b1 = compute_metrics(as_raw(s_te > th, np.full(n, majority), centre), wt)

        # B2: random forests
        has_act, has_xy = w.act[tr] >= 0, w.xy_mask[tr]
        pres = forest().fit(f_tr, y_tr).predict(f_te)
        act = forest().fit(f_tr[has_act], w.act[tr][has_act]).predict(f_te)
        xy = forest(True, 3).fit(f_tr[has_xy], w.xy[tr][has_xy]).predict(f_te) if has_xy.sum() > 50 else centre
        b2 = compute_metrics(as_raw(pres, act, xy), wt)

        fold.update({"B0_trivial": {k: b0.get(k) for k in KEYS} | {"majority_class": ACTIVITIES[majority]},
                     "B1_motion_threshold": {k: b1.get(k) for k in KEYS},
                     "B2_random_forest": {k: b2.get(k) for k in KEYS}
                     | {"activity_recall": b2.get("activity_recall"), "seconds": round(time.time() - t0, 1)}})
        results[sid] = fold
        print(sid, json.dumps({m: {k: fold[m][k] for k in ("presence_acc", "activity_acc", "loc_median_m")}
                               for m in ("B0_trivial", "B1_motion_threshold", "B2_random_forest")}), flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score the baselines B0, B1, B2 (leave one recording out).")
    ap.add_argument("--data", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--out", default="results/baselines.json")
    a = ap.parse_args(argv)
    res = run(a.data, [s for s in a.sessions.split(",") if s])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
