"""CSI features: ONE code path for training and live use (numpy only).

1. ``bin_stats``        raw CSI records -> statistics per (link, 0.1 s bin). Bins follow the unix clock, so
                        a whole recording and the last 3 s of live data give the same numbers for the same
                        packets.
2. ``window_features``  a 3 s window of bins + the room's empty-room baseline -> the model input
                        [links, 30, 43].
3. ``baseline_*``       the empty-room baseline: per link, the CSI shape, motion level and signal strength when
                        nobody is inside. Stored as a plain JSON-friendly dict:
                        {"room_id": .., "links": {"r2t1": {"profile": [13], "mot": [13], "rssi": -51.2}, ..}}

Why these features:
- The ESP32 changes its gain (AGC) from packet to packet, so every packet is reduced to the *shape* of its
  log-amplitude over the 52 used subcarriers (mean removed). The signal strength (rssi) carries the level.
- Phase is not used: on the ESP32 it has a random offset in every packet.
- A person who moves makes the shape fluctuate (``dyn`` and ``mot`` channels). A person who stands still only
  shifts the shape away from the empty-room shape (``stat`` channels); that is what the baseline is for.
"""
from __future__ import annotations

import numpy as np

from .config import C_MOT, C_N, C_NPAIR, C_PROF, C_RSSI, N_FEAT, N_GEOM, N_STAT, N_SUB, USED_SUBCARRIERS

MIN_BASELINE_BINS = 20  # at least 2 s of empty-room data per link


# -------------------------------------------------------------------------------------------- links
def link_table(nodes) -> list[tuple[int, int]]:
    """All directed links (rx, tx), rx != tx, for the given node ids, in a fixed order."""
    ns = sorted(int(n) for n in nodes)
    return [(rx, tx) for rx in ns for tx in ns if rx != tx]


def link_lookup(links) -> np.ndarray:
    """[256, 256] int16 table: lut[rx, tx] = link index or -1."""
    lut = np.full((256, 256), -1, dtype=np.int16)
    for i, (rx, tx) in enumerate(links):
        lut[rx, tx] = i
    return lut


def link_key(rx: int, tx: int) -> str:
    return f"r{int(rx)}t{int(tx)}"


def node_positions(room: dict | None) -> dict[int, tuple[float, float]]:
    """Node id -> (x, y) in metres, from the "room" object of a session or of the hub."""
    nodes = (room or {}).get("nodes") or {}
    return {int(k): (float(v["x"]), float(v["y"])) for k, v in nodes.items()}


def link_geometry(links, pos: dict, scale_m: float) -> np.ndarray:
    """[L, 6] float32: tx_x, tx_y, rx_x, rx_y, length (all / scale_m), has_geometry."""
    g = np.zeros((len(links), N_GEOM), dtype=np.float32)
    for i, (rx, tx) in enumerate(links):
        if rx in pos and tx in pos:
            (rxx, rxy), (txx, txy) = pos[rx], pos[tx]
            g[i] = [txx / scale_m, txy / scale_m, rxx / scale_m, rxy / scale_m,
                    float(np.hypot(rxx - txx, rxy - txy)) / scale_m, 1.0]
    return g


# ------------------------------------------------------------------------- stage 1: packets -> bins
def csi_to_bands(csi: np.ndarray, n_bands: int) -> np.ndarray:
    """int8 [N, 128] (imag, real per subcarrier) -> float32 [N, n_bands].

    log(1 + amplitude) on the 52 used subcarriers, per-packet mean removed (cancels the AGC gain),
    then pooled over adjacent subcarriers."""
    n = csi.shape[0]
    c = csi.reshape(n, N_SUB, 2)[:, USED_SUBCARRIERS, :].astype(np.float32)
    amp = np.sqrt(c[:, :, 0] ** 2 + c[:, :, 1] ** 2)
    lg = np.log1p(amp)
    lg -= lg.mean(axis=1, keepdims=True)
    return lg.reshape(n, n_bands, lg.shape[1] // n_bands).mean(axis=2)


def bin_index(t, dt: float) -> np.ndarray:
    return np.floor(np.asarray(t, dtype=np.float64) / dt).astype(np.int64)


def _bin_mean(flat, values, counts) -> np.ndarray:
    """Mean of the rows of values [N, C] that fall into the same flat bin -> [len(counts), C] (0 if empty)."""
    sums = [np.bincount(flat, weights=v, minlength=len(counts)) for v in values.astype(np.float64).T]
    return np.stack(sums, axis=1) / np.maximum(counts, 1)[:, None]


def bin_stats(t, link, rssi, csi, k0: int, n_bins: int, n_links: int, cfg: dict) -> np.ndarray:
    """Records -> float32 [n_links, n_bins, N_STAT] for the bins k0 .. k0 + n_bins - 1.

    t float64 [N] unix seconds, link int [N] (index, < 0 = ignore), rssi [N], csi int8 [N, 128].
    Records may be in any order. Records up to ``max_pair_gap`` before the first bin are only used as the
    "previous packet" of a motion pair. Bins without packets are all zero."""
    dt = float(cfg["dt"])
    gap = float(cfg["max_pair_gap"])
    out = np.zeros((n_links, n_bins, N_STAT), dtype=np.float32)
    t = np.asarray(t, dtype=np.float64)
    link = np.asarray(link)
    csi = np.asarray(csi)
    keep = (link >= 0) & (link < n_links) & (t >= k0 * dt - gap) & (t < (k0 + n_bins) * dt)
    keep &= np.any(csi != 0, axis=1)         # an all-zero CSI is a dead record
    idx = np.nonzero(keep)[0]
    if idx.size == 0:
        return out
    idx = idx[np.lexsort((t[idx], link[idx]))]   # by link, then time
    t = t[idx]
    link = link[idx].astype(np.int64)
    bands = csi_to_bands(csi[idx], int(cfg["n_bands"]))
    rs = np.asarray(rssi)[idx].astype(np.float64)
    b = bin_index(t, dt) - int(k0)

    o = out.reshape(n_links * n_bins, N_STAT)
    inr = b >= 0
    flat = link[inr] * n_bins + b[inr]
    cnt = np.bincount(flat, minlength=len(o))
    o[:, C_PROF] = _bin_mean(flat, bands[inr], cnt)
    o[:, C_RSSI] = _bin_mean(flat, rs[inr, None], cnt)[:, 0]
    o[:, C_N] = cnt

    # motion: |change of the band profile| between consecutive packets of the same link
    pair = (link[1:] == link[:-1]) & (t[1:] - t[:-1] <= gap) & (b[1:] >= 0)
    pflat = link[1:][pair] * n_bins + b[1:][pair]
    pcnt = np.bincount(pflat, minlength=len(o))
    o[:, C_MOT] = _bin_mean(pflat, np.abs(bands[1:][pair] - bands[:-1][pair]), pcnt)
    o[:, C_NPAIR] = pcnt
    return out


# --------------------------------------------------------------------- stage 2: bins -> model input
def window_features(stats: np.ndarray, base: dict, cfg: dict):
    """stats [..., L, T, N_STAT] + baseline arrays (profile [..., L, B], mot [..., L, B], rssi [..., L],
    has [..., L]) -> x float32 [..., L, T, N_FEAT], ok bool [..., L].

    Feature channels per (link, bin):
      0..12   dyn   : band profile minus its mean over the window (baseline free)
      13..25  mot   : log(packet-to-packet change / reference level); reference = empty-room level of the link
      26..38  stat  : window-mean profile minus empty-room profile (0 without baseline), same for all bins
      39      rssi minus its window mean
      40      window-mean rssi minus empty-room rssi (0 without baseline)
      41      packets in the bin / expected
      42      1 if the link has a baseline
    """
    stats = np.asarray(stats, dtype=np.float32)
    nb = int(cfg["n_bands"])
    clip = float(cfg["clip"])
    has = np.asarray(base["has"], dtype=np.float32)
    n = stats[..., C_N]
    v = (n > 0).astype(np.float32)                                  # [..., L, T]
    nv = v.sum(-1)                                                  # [..., L]
    den = np.maximum(nv, 1.0)
    prof = stats[..., C_PROF]
    mean_prof = (prof * v[..., None]).sum(-2) / den[..., None]      # [..., L, B]
    x = np.zeros(stats.shape[:-1] + (N_FEAT,), dtype=np.float32)
    x[..., 0:nb] = (prof - mean_prof[..., None, :]) * v[..., None] * float(cfg["s_dyn"])

    eps = float(cfg["mot_eps"])
    default_mot = np.asarray(cfg["default_mot"], dtype=np.float32)
    ref = np.where(has[..., None] > 0, np.asarray(base["mot"], dtype=np.float32), default_mot)   # [..., L, B]
    pairs = (stats[..., C_NPAIR] > 0).astype(np.float32)
    x[..., nb:2 * nb] = (np.log((stats[..., C_MOT] + eps) / (ref[..., None, :] + eps))
                         * pairs[..., None] * float(cfg["s_mot"]))

    stat = (mean_prof - np.asarray(base["profile"], dtype=np.float32)) * has[..., None] * float(cfg["s_stat"])
    x[..., 2 * nb:3 * nb] = stat[..., None, :]

    rssi = stats[..., C_RSSI]
    mean_rssi = (rssi * v).sum(-1) / den
    x[..., 3 * nb] = (rssi - mean_rssi[..., None]) * v * float(cfg["s_rssi_dyn"])
    x[..., 3 * nb + 1] = ((mean_rssi - np.asarray(base["rssi"], dtype=np.float32)) * has
                          * float(cfg["s_rssi_stat"]))[..., None]
    x[..., 3 * nb + 2] = np.minimum(n / float(cfg["pkts_per_bin_ref"]), 1.0)
    x[..., 3 * nb + 3] = has[..., None]
    np.clip(x, -clip, clip, out=x)
    ok = nv >= float(cfg["min_bin_frac"]) * stats.shape[-2]
    x *= ok[..., None, None]
    return x, ok


# ------------------------------------------------------------------------------ empty-room baseline
def _rounded(values, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


def baseline_from_stats(stats: np.ndarray, links, bin_mask, room_id: str | None, source: str, t: float) -> dict:
    """stats [L, K, N_STAT] (from bin_stats) -> baseline dict. ``bin_mask`` [K] selects the empty-room bins
    (None = all bins). Medians are used so that a short disturbance does not spoil the baseline."""
    out = {"version": 1, "room_id": room_id, "source": source, "t": float(t), "links": {}}
    if bin_mask is not None:
        stats = stats[:, np.asarray(bin_mask, dtype=bool)]
    for (rx, tx), s in zip(links, stats):
        ok = s[:, C_N] > 0
        okp = s[:, C_NPAIR] > 0
        if ok.sum() < MIN_BASELINE_BINS:
            continue
        out["links"][link_key(rx, tx)] = {
            "profile": _rounded(np.median(s[ok, C_PROF], axis=0), 5),
            "mot": _rounded(np.median(s[okp, C_MOT], axis=0), 5) if okp.sum() >= MIN_BASELINE_BINS else None,
            "rssi": round(float(np.median(s[ok, C_RSSI])), 2),
            "n_bins": int(ok.sum()),
        }
    return out


def no_baseline(n_links: int, n_bands: int) -> dict:
    """Baseline arrays for "no empty-room data": every link has has = 0."""
    return {"profile": np.zeros((n_links, n_bands), np.float32),
            "mot": np.zeros((n_links, n_bands), np.float32),
            "rssi": np.zeros(n_links, np.float32),
            "has": np.zeros(n_links, np.float32)}


def baseline_arrays(baseline: dict | None, links, cfg: dict) -> dict:
    """Baseline dict (or None) -> arrays aligned with ``links`` for window_features."""
    arr = no_baseline(len(links), int(cfg["n_bands"]))
    stored = (baseline or {}).get("links") or {}
    for i, (rx, tx) in enumerate(links):
        e = stored.get(link_key(rx, tx))
        if e:
            arr["profile"][i] = e["profile"]
            arr["mot"][i] = cfg["default_mot"] if e["mot"] is None else e["mot"]   # too few motion pairs
            arr["rssi"][i] = e["rssi"]
            arr["has"][i] = 1.0
    return arr
