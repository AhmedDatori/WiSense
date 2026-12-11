"""Train WiSenseNet, export it to ONNX and measure it honestly. PyTorch.

    python -m wisense.train --data <data folder> --sessions <id,id,id> --out <model folder>
                            [--labels camera-settle | camera | radar] [--epochs 40] [--no-loso]

Works on a CPU, a local GPU or a Google Colab GPU (we used a Colab T4: about 4 minutes for 40 epochs).
The model folder gets:
    model.onnx        the model the hub runs live
    model.pt          PyTorch weights
    model_meta.json   feature settings, rooms and empty-room baselines (needed by live.py)
    metrics.json      every number: validation, robustness tests, leave-one-recording-out, settings
    train_log.txt     the training log

Steps
  1. build the dataset (dataset.py) and train with AdamW, warm-up + cosine learning rate, balanced sampling and
     augmentation; the epoch with the lowest validation loss is kept
  2. export to ONNX and check that ONNX Runtime gives the same outputs as PyTorch
  3. metrics on the validation windows, also with no empty-room baseline and with one box switched off
  4. the honest test, leave one recording out: for every recording, a new model is trained from scratch on the
     other recordings and tested on this one, which it never saw
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import (ACTIVITIES, FEATURE_VERSION, MAX_COUNT, MODEL_CFG, N_FEAT, N_GEOM, ONNX_INPUTS,
                     ONNX_OUTPUTS, TRAIN_CFG)
from .dataset import SPLIT_TRAIN, SPLIT_VAL, build_dataset, describe_split, room_table
from .features import no_baseline
from .live import decode, onnx_session
from .model import WiSenseNet, count_params

HEADLINE = ["presence_acc", "count_acc", "loc_median_m", "loc_p90_m", "activity_acc"]
LABEL_CHOICES = {   # the three label versions of the results table (A, B, C)
    "radar": {"loc_source": "radar", "cam_settle": False},
    "camera": {"loc_source": "camera", "cam_settle": False},
    "camera-settle": {"loc_source": "camera", "cam_settle": True},
}


# ========================================================================================= training
def to_torch(batch: dict, device: str) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in batch.items()}


def load_model(state: dict, device: str = "cpu") -> WiSenseNet:
    model = WiSenseNet(MODEL_CFG)
    model.load_state_dict(state)
    return model.to(device).eval()


def loss_fn(out, b, tc):
    """Sum of the four losses. Each one is averaged only over the windows that have that label."""
    pl, cl, al, xy = out
    pm, cm, am, xm = b["presence_mask"], b["count_mask"], b["act_mask"], b["xy_mask"]
    lp = (F.binary_cross_entropy_with_logits(pl, b["presence"], reduction="none") * pm).sum() \
        / pm.sum().clamp(min=1)
    lc = (F.cross_entropy(cl, b["count"], reduction="none") * cm).sum() / cm.sum().clamp(min=1)
    la = (F.cross_entropy(al, b["act"], reduction="none", label_smoothing=tc["label_smoothing"]) * am).sum() \
        / am.sum().clamp(min=1)
    lx = (F.huber_loss(xy, b["xy"], reduction="none", delta=tc["huber_delta_m"]).sum(1) * xm).sum() \
        / xm.sum().clamp(min=1)
    return lp + lc + la + lx


@torch.no_grad()
def evaluate(model, ds, idx, device: str, tc: dict, batch: int = 512):
    """(mean loss, raw model outputs as numpy) for the windows idx, without augmentation."""
    model.eval()
    total, outs = 0.0, []
    for i in range(0, len(idx), batch):
        b = to_torch(ds.batch(idx[i:i + batch]), device)
        out = model(b["x"], b["geom"], b["mask"])
        total += loss_fn(out, b, tc).item() * len(b["x"])
        outs.append([o.cpu().numpy() for o in out])
    return total / len(idx), tuple(np.concatenate(o) for o in zip(*outs))


def sample_weights(w, idx, power: float) -> np.ndarray:
    """Balanced sampling: windows of rare (activity, count, recording) groups are drawn more often."""
    key = (np.where(w.act[idx] >= 0, w.act[idx], 8) * 8 + np.where(w.count[idx] >= 0, w.count[idx], 5)
           + 100 * w.sess[idx])
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    p = (1.0 / counts[inv]) ** power
    return p / p.sum()


def train_model(ds, train_idx, val_idx, tc: dict, device: str, log=print, tag: str = "main") -> dict:
    """Train one model. Returns the weights of the epoch with the lowest validation loss and the history."""
    epochs = int(tc["epochs"])
    torch.manual_seed(int(tc["seed"]))
    rng = np.random.default_rng(int(tc["seed"]))
    model = WiSenseNet(MODEL_CFG).to(device)
    lr0 = float(tc["lr"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=float(tc["weight_decay"]))
    steps = int(min(max(math.ceil(len(train_idx) / tc["batch"]), tc["steps_min"]), tc["steps_max"]))
    probs = sample_weights(ds.w, train_idx, float(tc["balance_power"]))
    best = {"loss": float("inf"), "epoch": 0, "state": None}
    history = []
    log(f"train[{tag}]: {len(train_idx)} train / {len(val_idx)} val windows, {steps} steps per epoch, "
        f"batch {tc['batch']}, lr {lr0:g}, device {device}")
    t_start = time.time()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for si in range(steps):
            # learning rate: linear warm-up during the first epoch, then cosine decay down to 5 %
            done = ((ep - 1) * steps + si) / max(epochs * steps, 1)
            warm = min(1.0, ((ep - 1) * steps + si + 1) / steps)
            for g in opt.param_groups:
                g["lr"] = lr0 * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))
            bi = train_idx[rng.choice(len(train_idx), size=int(tc["batch"]), p=probs)]
            b = to_torch(ds.batch(bi, rng, tc["aug"]), device)
            loss = loss_fn(model(b["x"], b["geom"], b["mask"]), b, tc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
        h = {"epoch": ep, "train_loss": round(total / steps, 4)}
        if len(val_idx):
            vl, raw = evaluate(model, ds, val_idx, device, tc)
            m = compute_metrics(raw, ds.w.take(val_idx))
            h.update({"val_loss": round(vl, 4), "presence_acc": m["presence_acc"], "count_acc": m["count_acc"],
                      "activity_acc": m["activity_acc"], "loc_median_m": m["loc_median_m"]})
        else:
            vl = -float(ep)        # no validation windows: keep the last epoch
        if vl < best["loss"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = {"loss": vl, "epoch": ep, "state": state}
        h["seconds"] = round(time.time() - t0, 1)
        history.append(h)
        log(f"train[{tag}]: epoch {ep}/{epochs} " + " ".join(f"{k}={v}" for k, v in h.items() if k != "epoch"))
    return {"state": best["state"], "best_epoch": best["epoch"], "history": history, "epochs": epochs,
            "steps_per_epoch": steps, "seconds": round(time.time() - t_start, 1)}


# ========================================================================================== metrics
def _r(v, nd=4):
    return None if v is None else round(float(v), nd)


def macro_f1(conf: np.ndarray):
    """Mean F1 over the activity classes that appear in the test data."""
    f1 = []
    for i in range(conf.shape[0]):
        tp = conf[i, i]
        fn = conf[i].sum() - tp
        fp = conf[:, i].sum() - tp
        if tp + fn:
            f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1)) if f1 else None


def compute_metrics(raw, w) -> dict:
    """raw = (presence_logit, count_logits, activity_logits, xy) for the windows ``w``.
    Predictions are decoded with live.decode, exactly as the hub does."""
    d = decode(*raw)
    out = {"n": int(len(w))}
    cm = w.count >= 0
    truth_p = w.count[cm] > 0
    pred_p = d["presence"][cm] >= 0.5
    out["presence_acc"] = _r((pred_p == truth_p).mean()) if cm.any() else None
    tp, fp = int((pred_p & truth_p).sum()), int((pred_p & ~truth_p).sum())
    fn, tn = int((~pred_p & truth_p).sum()), int((~pred_p & ~truth_p).sum())
    out["presence_confusion"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    out["presence_false_alarm_rate"] = _r(fp / (fp + tn)) if fp + tn else None   # empty room called occupied
    out["presence_miss_rate"] = _r(fn / (fn + tp)) if fn + tp else None          # person not detected
    out["count_acc"] = _r((d["count"][cm] == w.count[cm]).mean()) if cm.any() else None
    cc = np.zeros((MAX_COUNT + 1, MAX_COUNT + 1), np.int64)
    np.add.at(cc, (w.count[cm], d["count"][cm]), 1)
    out["count_confusion"] = cc.tolist()

    am = w.act >= 0
    conf = np.zeros((len(ACTIVITIES), len(ACTIVITIES)), np.int64)
    np.add.at(conf, (w.act[am], d["activity"][am]), 1)
    out["activity_acc"] = _r((d["activity"][am] == w.act[am]).mean()) if am.any() else None
    out["activity_confusion"] = conf.tolist()
    out["activity_labels"] = list(ACTIVITIES)
    out["activity_macro_f1"] = _r(macro_f1(conf))
    out["activity_acc_majority_baseline"] = _r(conf.sum(1).max() / max(conf.sum(), 1)) if am.any() else None
    out["activity_recall"] = {a: (_r(conf[i, i] / conf[i].sum()) if conf[i].sum() else None)
                              for i, a in enumerate(ACTIVITIES)}

    lm = w.xy_mask
    out["n_val_loc"] = int(lm.sum())
    out.update({"loc_median_m": None, "loc_p90_m": None, "loc_mean_m": None})
    if lm.any():
        err = np.linalg.norm(d["xy"][lm] - w.xy[lm], axis=1)
        out.update({"loc_median_m": _r(np.median(err), 3), "loc_p90_m": _r(np.quantile(err, 0.9), 3),
                    "loc_mean_m": _r(err.mean(), 3)})
    return out


def loc_reference(train_w, test_w) -> dict:
    """What "always answer the mean training position" scores: the bar the location output must beat."""
    if not train_w.xy_mask.any() or not test_w.xy_mask.any():
        return {"loc_constant_guess_median_m": None}
    c = train_w.xy[train_w.xy_mask].mean(axis=0)
    err = np.linalg.norm(test_w.xy[test_w.xy_mask] - c, axis=1)
    return {"loc_constant_guess_median_m": _r(np.median(err), 3),
            "loc_constant_guess_p90_m": _r(np.quantile(err, 0.9), 3)}


# ====================================================================================== ONNX export
def export_onnx(state: dict, path: str, n_bins: int) -> dict:
    """Write model.onnx with a dynamic batch size and number of links."""
    model = load_model(state)
    example = (torch.zeros(2, 5, n_bins, N_FEAT), torch.zeros(2, 5, N_GEOM), torch.ones(2, 5))
    dyn = ({name: {0: "batch", 1: "links"} for name in ONNX_INPUTS}
           | {name: {0: "batch"} for name in ONNX_OUTPUTS})
    kw = dict(input_names=ONNX_INPUTS, output_names=ONNX_OUTPUTS, dynamic_axes=dyn, opset_version=17)
    try:
        torch.onnx.export(model, example, path, dynamo=False, **kw)     # the classic TorchScript exporter
    except TypeError:                                                   # older PyTorch: no "dynamo" argument
        torch.onnx.export(model, example, path, **kw)
    return {"bytes": os.path.getsize(path), "opset": 17}


def check_onnx(path: str, state: dict, n_bins: int) -> float:
    """Run the ONNX file on random inputs of other sizes and compare with PyTorch.
    Returns the largest difference."""
    model = load_model(state)
    sess = onnx_session(path)
    rng = np.random.default_rng(0)
    worst = 0.0
    for b, nl in ((1, 12), (3, 2), (4, 56), (1, 1)):
        x = rng.normal(0, 1, (b, nl, n_bins, N_FEAT)).astype(np.float32)
        g = rng.uniform(0, 1, (b, nl, N_GEOM)).astype(np.float32)
        m = (rng.random((b, nl)) > 0.3).astype(np.float32)
        m[:, 0] = 1.0
        with torch.no_grad():
            ref = model(torch.from_numpy(x), torch.from_numpy(g), torch.from_numpy(m))
        got = sess.run(ONNX_OUTPUTS, {"x": x, "geom": g, "mask": m})
        worst = max(worst, max(float(np.abs(r.numpy() - o).max()) for r, o in zip(ref, got)))
    if worst > 1e-3:
        raise RuntimeError(f"the ONNX model disagrees with PyTorch (max difference {worst:g})")
    return worst


def onnx_predict(path: str, ds, idx, batch: int = 512):
    """Raw outputs of the exported model for dataset windows (exactly what the hub runs)."""
    sess = onnx_session(path)
    outs = []
    for i in range(0, len(idx), batch):
        b = ds.batch(idx[i:i + batch])
        outs.append(sess.run(ONNX_OUTPUTS, {k: b[k] for k in ONNX_INPUTS}))
    return tuple(np.concatenate(o) for o in zip(*outs))


# ==================================================================================== the whole job
def leave_one_out(ds, tc, device, log) -> dict:
    """The honest test. For every recording: train a new model from scratch on the other recordings (half the
    epochs) and test it on all windows of this one, except the training block of its empty step (that block
    makes its empty-room baseline, as it would for a new recording)."""
    w = ds.w
    tcl = dict(tc, epochs=max(8, int(tc["epochs"]) // 2))
    folds = []
    for si, sd in enumerate(ds.sessions):
        tr = np.nonzero((w.sess != si) & (w.split == SPLIT_TRAIN))[0]
        va = np.nonzero((w.sess != si) & (w.split == SPLIT_VAL))[0]
        te = np.nonzero((w.sess == si) & ((w.count != 0) | (w.split == SPLIT_VAL)))[0]
        if len(tr) == 0 or len(te) == 0:
            continue
        res = train_model(ds, tr, va, tcl, device, log, tag=f"held out {sd.session_id}")
        _, raw = evaluate(load_model(res["state"], device), ds, te, device, tcl)
        m = compute_metrics(raw, w.take(te))
        fold = {"held_out": sd.session_id, "n_train": int(len(tr)), "n_test": int(len(te)),
                "epochs": tcl["epochs"]}
        fold.update({k: m.get(k) for k in HEADLINE + ["activity_macro_f1", "presence_false_alarm_rate",
                                                      "presence_miss_rate", "n_val_loc", "activity_confusion"]})
        log(f"leave-one-out: held out {sd.session_id}: " + json.dumps({k: fold[k] for k in HEADLINE}))
        folds.append(fold)
    mean = {}
    for k in HEADLINE:
        vals = [f[k] for f in folds if f.get(k) is not None]
        mean[k] = round(float(np.mean(vals)), 4) if vals else None
    return {"done": bool(folds), "folds": folds, "mean": mean,
            "note": f"each fold: a new model trained from scratch for {tcl['epochs']} epochs on the other "
                    f"recordings, tested on all windows of the held-out recording except the training block "
                    f"of its empty step"}


def run(data_root: str, session_ids: list[str], out_dir: str, labels: str = "camera-settle",
        epochs: int | None = None, loso: bool = True, progress=None) -> dict:
    """Train, export and evaluate. Writes the model folder and returns metrics.json as a dict."""
    t_job = time.time()
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.txt")

    def log(msg: str):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    say = progress or (lambda message: None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tc = dict(TRAIN_CFG)
    if epochs:
        tc["epochs"] = int(epochs)
    log(f"job: recordings {session_ids}, labels {labels}, epochs {tc['epochs']}, device {device}")

    # 1. data and training
    say("reading recordings")
    ds, summary = build_dataset(data_root, session_ids, log=log, label_cfg=LABEL_CHOICES[labels])
    fc = ds.cfg
    tr_idx, va_idx = np.nonzero(ds.w.split == SPLIT_TRAIN)[0], np.nonzero(ds.w.split == SPLIT_VAL)[0]
    say("training")
    res = train_model(ds, tr_idx, va_idx, tc, device, log)
    state = res["state"]

    # 2. save and export
    say("exporting")
    rooms, default_room = room_table(ds.sessions)
    trained = {"sessions": session_ids, "labels": labels, "best_epoch": res["best_epoch"], "time": time.time()}
    torch.save({"state_dict": state, "model_cfg": MODEL_CFG, "feature_cfg": fc, "activities": ACTIVITIES,
                "trained": trained}, os.path.join(out_dir, "model.pt"))
    meta = {"created": time.time(), "feature": fc, "activities": ACTIVITIES, "model": MODEL_CFG,
            "onnx": {"inputs": ONNX_INPUTS, "outputs": ONNX_OUTPUTS}, "min_links": 2, "rooms": rooms,
            "default_room_id": default_room, "trained": trained}
    with open(os.path.join(out_dir, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    onnx_path = os.path.join(out_dir, "model.onnx")
    onnx_info = export_onnx(state, onnx_path, int(fc["n_bins"]))
    onnx_info["max_abs_diff_vs_pytorch"] = check_onnx(onnx_path, state, int(fc["n_bins"]))
    log(f"export: model.onnx {onnx_info['bytes']} bytes, "
        f"max |onnx - torch| = {onnx_info['max_abs_diff_vs_pytorch']:.2g}")

    # 3. validation metrics, computed with the ONNX file (what the hub runs)
    val_w = ds.w.take(va_idx)
    metrics = compute_metrics(onnx_predict(onnx_path, ds, va_idx), val_w) if len(va_idx) else {}
    metrics.pop("n", None)
    metrics.update(loc_reference(ds.w.take(tr_idx), val_w))
    log("validation: " + json.dumps({k: metrics.get(k) for k in HEADLINE}))

    # robustness: the same validation windows with no empty-room baseline, and with one box switched off
    robust = {}
    if len(va_idx):
        def headline_numbers() -> dict:
            m = compute_metrics(onnx_predict(onnx_path, ds, va_idx), val_w)
            return {k: v for k, v in m.items() if k in HEADLINE}

        saved = [(s.base, s.stats) for s in ds.sessions]
        for s in ds.sessions:
            s.base = no_baseline(len(s.links), int(fc["n_bands"]))
        robust["no_baseline"] = headline_numbers()
        for s, (base, stats) in zip(ds.sessions, saved):
            s.base = base
            dead = max(n for link in s.links for n in link)   # the highest-numbered box is off: no packets
            s.stats = stats.copy()
            s.stats[np.array([dead in link for link in s.links])] = 0.0
        robust["one_node_offline"] = headline_numbers()
        for s, (base, stats) in zip(ds.sessions, saved):
            s.stats = stats
        log("validation without baseline: " + json.dumps(robust["no_baseline"]))
        log("validation with one box off: " + json.dumps(robust["one_node_offline"]))

    # 4. the honest test
    if loso and len(session_ids) >= 2:
        say("leave-one-recording-out test")
        loso_res = leave_one_out(ds, tc, device, log)
    else:
        loso_res = {"done": False, "reason": "needs 2 or more recordings" if loso else "turned off"}

    metrics.update({
        "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "sessions": session_ids, "labels": labels,
        "val_split": describe_split(float(fc["dt"]), int(fc["n_bins"]), summary["label_rules"]),
        "robustness": robust, "loso": loso_res, "data": summary,
        "train": {"epochs": res["epochs"], "best_epoch": res["best_epoch"], "seconds": res["seconds"],
                  "steps_per_epoch": res["steps_per_epoch"], "device": device,
                  "params": count_params(WiSenseNet(MODEL_CFG)), "history": res["history"], "config": tc},
        "onnx": onnx_info, "feature_version": FEATURE_VERSION, "created": time.time(),
        "job_seconds": round(time.time() - t_job, 1),
    })
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    log(f"job: finished in {time.time() - t_job:.0f} s")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train WiSenseNet on recorded sessions.")
    ap.add_argument("--data", required=True, help="data folder that contains sessions/<id>/")
    ap.add_argument("--sessions", required=True, help="comma-separated session ids")
    ap.add_argument("--out", required=True, help="model folder to write")
    ap.add_argument("--labels", choices=list(LABEL_CHOICES), default="camera-settle",
                    help="where the location labels come from (default: camera-settle, the final model)")
    ap.add_argument("--epochs", type=int, default=None, help=f"default {TRAIN_CFG['epochs']}")
    ap.add_argument("--no-loso", action="store_true", help="skip the leave-one-recording-out test")
    ap.add_argument("--status-file", default=None, help="JSON progress file (the hub dashboard reads it)")
    a = ap.parse_args(argv)

    def status(state: str, message: str = ""):
        if a.status_file:
            with open(a.status_file + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"state": state, "message": message, "updated": time.time()}, f)
            os.replace(a.status_file + ".tmp", a.status_file)

    try:
        run(a.data, [s for s in a.sessions.split(",") if s], a.out, a.labels, a.epochs, not a.no_loso,
            progress=lambda message: status("training", message))
    except Exception as e:
        status("error", f"{type(e).__name__}: {e}")
        raise
    status("done", "finished")


if __name__ == "__main__":
    main()
