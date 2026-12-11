"""Live prediction on the hub: numpy + onnxruntime only (no PyTorch).

    p = LivePredictor(model_dir)
    p.push_csi(t, rx, tx, rssi, csi)     # for every CSI record: one row written into a ring buffer
    out = p.predict(now)                 # features of the last 3 s + one ONNX run (about 1 ms)

Links that are missing or too slow are masked out; the model was trained with random link dropout.
``decode`` turns the raw model outputs into answers. Training uses the same function for its metrics,
so the reported numbers describe exactly what the live system shows.
"""
from __future__ import annotations

import json
import math
import os
import threading

import numpy as np

from .config import ACTIVITIES, FEATURE_VERSION, ONNX_OUTPUTS, default_feature_cfg
from .features import (baseline_arrays, baseline_from_stats, bin_index, bin_stats, link_geometry, link_lookup,
                       link_table, node_positions, window_features)

PRESENCE_THRESHOLD = 0.5
BUFFER_SECONDS = 30.0        # how much CSI the live predictor keeps


def onnx_session(path: str, threads: int = 0):
    """ONNX Runtime on the CPU. threads = 0: ONNX Runtime chooses."""
    import onnxruntime as ort  # imported here so that the rest of the package needs numpy only
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def decode(presence_logit, count_logits, activity_logits, xy):
    """Batch decode. Returns dict of arrays: presence [B], count [B], count_probs [B, 4], activity [B] (index),
    activity_probs [B, 8], xy [B, 2] (metres), has_xy [B].

    The presence output decides. If it says "nobody": count 0, activity "empty", no position. If it says
    "somebody": count is the most likely of 1..3 and the activity is the most likely non-empty one.
    The probability vectors are reported as the model gave them."""
    p = sigmoid(np.asarray(presence_logit).reshape(-1))
    cp = softmax(count_logits)
    ap = softmax(activity_logits)
    present = p >= PRESENCE_THRESHOLD
    count = np.where(present, 1 + np.argmax(cp[:, 1:], axis=1), 0)
    act = np.where(present, 1 + np.argmax(ap[:, 1:], axis=1), 0)
    return {"presence": p, "count": count.astype(np.int64), "count_probs": cp, "activity": act.astype(np.int64),
            "activity_probs": ap, "xy": np.asarray(xy, dtype=np.float64), "has_xy": present}


class LivePredictor:
    def __init__(self, model_dir: str, room_id: str | None = None, room: dict | None = None):
        """model_dir has model.onnx + model_meta.json.

        Optional: ``room_id`` picks one of the rooms the model was trained on (default: the room of the most
        recent training session). ``room`` (the "room" object of a session meta.json) describes a room the
        model has not seen, or a changed node layout."""
        with open(os.path.join(model_dir, "model_meta.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.cfg = dict(default_feature_cfg())
        self.cfg.update(self.meta.get("feature") or {})
        if int(self.cfg.get("version", -1)) != FEATURE_VERSION:
            raise ValueError(f"model feature version {self.cfg.get('version')} != core feature version "
                             f"{FEATURE_VERSION}: this model needs another version of this code")
        self.activities = list(self.meta.get("activities") or ACTIVITIES)
        self.min_links = int(self.meta.get("min_links", 2))
        self._sess = onnx_session(os.path.join(model_dir, "model.onnx"), threads=1)
        self._lock = threading.Lock()

        # ------------------------------------------------------------------ room, links, baseline
        self.room_id = room_id if room_id is not None else self.meta.get("default_room_id")
        entry = (self.meta.get("rooms") or {}).get(self.room_id) or {}
        self.room = (room if room is not None else entry.get("room")) or {}
        nodes = entry.get("nodes") or self.room.get("nodes") or {}
        self.nodes = sorted(int(n) for n in nodes if int(n) < 100)   # never a radar box
        self.links = link_table(self.nodes)
        self.links_total = len(self.links)
        self._lut = link_lookup(self.links)
        self._geom = link_geometry(self.links, node_positions(self.room), float(self.cfg["geom_scale_m"]))[None]
        self._meta_baseline = entry.get("baseline")
        self._override_baseline = None
        self._apply_baseline()

        # ------------------------------------------------------------------ ring buffer of the latest records
        rate_hz = float(entry.get("rate_hz") or 50.0)
        cap = int(max(self.links_total, 1) * rate_hz * BUFFER_SECONDS * 1.25) + 4096
        self._cap = 1 << max(12, math.ceil(math.log2(cap)))       # a power of 2
        self._t = np.zeros(self._cap, np.float64)
        self._link = np.full(self._cap, -1, np.int16)
        self._rssi = np.zeros(self._cap, np.float32)
        self._csi = np.zeros((self._cap, 128), np.int8)
        self._n = 0

    def _apply_baseline(self):
        b = self._override_baseline if self._override_baseline is not None else self._meta_baseline
        self._base = baseline_arrays(b, self.links, self.cfg)
        self.baseline_links = int(self._base["has"].sum())

    def set_baseline(self, baseline_or_None):
        """Use this empty-room baseline (dict made by features.baseline_from_stats) instead of the one stored
        in the model for the room. None goes back to the stored one."""
        with self._lock:
            self._override_baseline = baseline_or_None
            self._apply_baseline()

    def baseline_from_buffer(self, now: float, seconds: float = 20.0) -> dict:
        """Baseline from the last ``seconds`` of buffered data. Call it while the room is known to be empty,
        then pass the result to set_baseline (and keep it, it is JSON)."""
        dt = float(self.cfg["dt"])
        seconds = min(float(seconds), BUFFER_SECONDS - 1.0)
        k1 = int(bin_index(now - float(self.cfg["lag_s"]), dt))
        nb = max(1, int(round(seconds / dt)))
        with self._lock:
            t, link, rssi, csi = self._recent((k1 - nb) * dt - float(self.cfg["max_pair_gap"]))
        stats = bin_stats(t, link, rssi, csi, k1 - nb, nb, self.links_total, self.cfg)
        return baseline_from_stats(stats, self.links, None, room_id=self.room_id, source="live buffer", t=now)

    # ------------------------------------------------------------------ input
    def push_csi(self, t, rx, tx, rssi, csi):
        """One CSI record: unix time, receiver id, sender id, rssi, np.int8[128]. Records of links that are not
        in the room, or with a CSI of another size, are ignored."""
        li = self._lut[rx & 0xFF, tx & 0xFF]
        if li < 0 or len(csi) != 128:
            return
        with self._lock:
            i = self._n % self._cap
            self._t[i] = t
            self._link[i] = li
            self._rssi[i] = rssi
            self._csi[i] = csi
            self._n += 1

    def _recent(self, t_lo: float):
        """Buffered records that may be newer than t_lo (arrival order is only roughly time order)."""
        n = min(self._n, self._cap)
        m = min(n, 2048)
        while True:
            idx = (self._n - m + np.arange(m)) % self._cap
            if m >= n or float(self._t[idx[:256]].max()) < t_lo - 1.0:
                break
            m = min(n, m * 2)
        return self._t[idx], self._link[idx], self._rssi[idx], self._csi[idx]

    # ------------------------------------------------------------------ output
    def features(self, now: float):
        """(x [1, L, T, F], ok [L]) for the window that ends ``lag_s`` before ``now``."""
        dt = float(self.cfg["dt"])
        nb = int(self.cfg["n_bins"])
        k_end = int(bin_index(now - float(self.cfg["lag_s"]), dt)) - 1   # last complete bin
        k0 = k_end - nb + 1
        with self._lock:
            t, link, rssi, csi = self._recent(k0 * dt - float(self.cfg["max_pair_gap"]))
            base = self._base
        stats = bin_stats(t, link, rssi, csi, k0, nb, self.links_total, self.cfg)
        x, ok = window_features(stats, base, self.cfg)
        return x[None], ok

    def predict(self, now: float):
        """None if there is not enough data, else {"t", "presence", "count", "count_probs", "xy", "activity",
        "activity_probs", "links_ok", "links_total"}."""
        if self.links_total == 0 or self._n == 0:
            return None
        x, ok = self.features(now)
        links_ok = int(ok.sum())
        if links_ok < min(self.min_links, self.links_total):
            return None
        mask = ok.astype(np.float32)[None]
        outs = self._sess.run(ONNX_OUTPUTS, {"x": x, "geom": self._geom, "mask": mask})
        d = decode(*outs)
        xy = None
        if bool(d["has_xy"][0]):
            px, py = float(d["xy"][0, 0]), float(d["xy"][0, 1])
            w, dp = self.room.get("width_m"), self.room.get("depth_m")
            if w and dp:
                px, py = min(max(px, 0.0), float(w)), min(max(py, 0.0), float(dp))
            xy = [round(px, 3), round(py, 3)]
        ap = d["activity_probs"][0]
        return {
            "t": now,
            "presence": float(d["presence"][0]),
            "count": int(d["count"][0]),
            "count_probs": [float(v) for v in d["count_probs"][0]],
            "xy": xy,
            "activity": self.activities[int(d["activity"][0])],
            "activity_probs": {a: float(ap[i]) for i, a in enumerate(self.activities)},
            "links_ok": links_ok,
            "links_total": self.links_total,
        }
