"""Read a recording ("session") folder written by the hub.

A session folder holds:
    meta.json      session id, room size, box positions, box ids
    steps.json     the coach steps: [{"step", "activity", "count", "t0", "t1"}, ...]  (the labels)
    csi_*.npz      CSI records: t (unix s), rx, tx (box ids), rssi, csi int8 [N, 128]
    radar_*.npz    radar targets (only used for the radar location labels)
    camloc.npz     person position from the camera (made by wisense/camera.py)
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import numpy as np

from .config import N_STAT
from .features import bin_index, bin_stats, link_lookup, link_table


@dataclass
class Session:
    path: str
    meta: dict
    steps: list
    t: np.ndarray        # float64 [N]
    rx: np.ndarray       # uint8 [N]
    tx: np.ndarray       # uint8 [N]
    rssi: np.ndarray     # int8 [N]
    csi: np.ndarray      # int8 [N, 128]
    radar_t: np.ndarray  # float64 [M]
    radar_xy: np.ndarray  # float32 [M, 3, 2] room metres, NaN = no target

    @property
    def session_id(self) -> str:
        return str(self.meta.get("session_id") or os.path.basename(self.path.rstrip("/")))

    @property
    def room_id(self) -> str:
        return str(self.meta.get("room_id") or "room")

    @property
    def nodes(self) -> list[int]:
        # ids 101-120 are radar boxes (label sources inside the room), never WiFi link nodes
        return sorted(int(n) for n in (self.meta.get("nodes") or []) if int(n) < 100)


def session_dir(data_root: str, session_id: str) -> str:
    return os.path.join(data_root, "sessions", session_id)


def _load_arrays(path: str, prefix: str, fields: dict) -> dict:
    """Concatenate the arrays ``fields`` ({name: (dtype, shape of one row)}) of all <prefix>_*.npz files."""
    parts = {name: [] for name in fields}
    for fn in sorted(glob.glob(os.path.join(path, f"{prefix}_*.npz"))):
        with np.load(fn) as z:
            for name, (dtype, _) in fields.items():
                parts[name].append(np.asarray(z[name], dtype=dtype))
    return {name: np.concatenate(parts[name]) if parts[name] else np.zeros((0,) + row, dtype)
            for name, (dtype, row) in fields.items()}


def load_session(path: str) -> Session:
    """Load one session folder. Missing radar or steps files give empty arrays, not errors."""
    with open(os.path.join(path, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    steps_path = os.path.join(path, "steps.json")
    steps = []
    if os.path.isfile(steps_path):
        with open(steps_path, "r", encoding="utf-8") as f:
            steps = json.load(f) or []
    steps = sorted((s for s in steps if s.get("t0") is not None and s.get("t1") is not None),
                   key=lambda s: s["t0"])
    records = _load_arrays(path, "csi", {"t": (np.float64, ()), "rx": (np.uint8, ()), "tx": (np.uint8, ()),
                                         "rssi": (np.int8, ()), "csi": (np.int8, (128,))})
    radar = _load_arrays(path, "radar", {"t": (np.float64, ()), "xy": (np.float32, (3, 2))})
    return Session(path=path, meta=meta, steps=steps, **records, radar_t=radar["t"], radar_xy=radar["xy"])


def session_stats(s: Session, cfg: dict, slab_s: float = 60.0):
    """Whole session -> (links, k0, stats [L, K, N_STAT]) with the same ``bin_stats`` the live path uses.
    Bin j of the result is the unix-clock bin k0 + j. Works in 60 s slabs to keep memory low."""
    links = link_table(s.nodes)
    n_links = len(links)
    dt = float(cfg["dt"])
    if s.t.size == 0 or n_links == 0:
        return links, 0, np.zeros((n_links, 0, N_STAT), np.float32)
    lut = link_lookup(links)
    li = lut[s.rx, s.tx]
    order = np.argsort(s.t, kind="stable")
    t_sorted = s.t[order]
    k0 = int(bin_index(t_sorted[0], dt))
    k1 = int(bin_index(t_sorted[-1], dt)) + 1
    slab = max(1, int(round(slab_s / dt)))
    gap = float(cfg["max_pair_gap"])
    parts = []
    for ka in range(k0, k1, slab):
        kb = min(ka + slab, k1)
        i0 = int(np.searchsorted(t_sorted, ka * dt - gap - 1e-6, side="left"))
        i1 = int(np.searchsorted(t_sorted, kb * dt + 1e-6, side="right"))
        sel = order[i0:i1]
        parts.append(bin_stats(s.t[sel], li[sel], s.rssi[sel], s.csi[sel], ka, kb - ka, n_links, cfg))
    return links, k0, np.concatenate(parts, axis=1)
