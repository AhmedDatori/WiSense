"""Recordings -> labelled 3 s windows -> training batches (numpy only).

Labels
- Activity and people count come from the coach step the window lies in.
- Every step loses its first ``trim_start_s`` and last ``trim_end_s`` seconds (the person needs a moment to
  react); a window is labelled only if it lies completely inside the trimmed step.
- Location (x, y) comes from the camera (camloc.npz, made by wisense/camera.py) or, in the first experiment,
  from the radar. With ``cam_settle`` a "still" step starts only when the camera sees the person has arrived.
- Split: inside every step one time block is validation and the rest is training, with a gap between them, so
  no CSI sample is in both a training and a validation window. The honest test (leave one recording out) is in
  train.py.

Per recording only the per-bin statistics are kept ([links, bins, 29] float32, a few MB per 10 minutes). A batch
gathers its windows from them and runs ``features.window_features``, the same function the live predictor runs,
so training and live use cannot drift apart.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .config import ACTIVITIES, C_MOT, C_N, C_NPAIR, LABEL_CFG, MAX_COUNT, N_FEAT, N_GEOM, default_feature_cfg
from .features import baseline_arrays, baseline_from_stats, link_geometry, node_positions, window_features
from .recording import Session, load_session, session_dir, session_stats

# -------------------------------------------------------------------------------------- label rules
ACT_INDEX = {a: i for i, a in enumerate(ACTIVITIES)}
STATIONARY = {"still", "sit", "sit_stand", "wave", "jump", "lie"}
SPLIT_TRAIN, SPLIT_VAL = 0, 1


def step_end_bins(t0: float, t1: float, dt: float, n_bins: int, cfg: dict = LABEL_CFG):
    """(ka, kb): first and last window-end bin whose whole window lies inside the trimmed step.
    kb < ka when the step is too short for one window."""
    a = t0 + cfg["trim_start_s"]
    b = t1 - cfg["trim_end_s"]
    k_first = int(np.ceil(a / dt - 1e-9))            # first bin fully inside
    k_last = int(np.floor(b / dt + 1e-9)) - 1        # last bin fully inside
    return k_first + n_bins - 1, k_last


def split_step(ka: int, kb: int, step_index: int, dt: float, n_bins: int, cfg: dict = LABEL_CFG):
    """Window-end bins of one step -> (train_ends, val_ends), disjoint in the CSI samples they use.

    The validation block is at the end of the step for even step indices and at the start for odd ones
    (deterministic: the same session always splits the same way, also when a model is fine-tuned later).
    Between the last training window and the first validation window ``split_gap_s`` of data is used by
    neither. Steps too short to give both parts go to training entirely."""
    gap = int(round(cfg["split_gap_s"] / dt))
    min_part = max(1, int(round(cfg["split_min_part_s"] / dt)))
    n_ends = kb - ka + 1
    lost = n_bins + gap                               # window-end bins that straddle the block boundary
    free = n_ends - lost
    if free < 2 * min_part:
        return np.arange(ka, kb + 1), np.zeros(0, np.int64)
    nv = max(min_part, int(round(cfg["val_fraction"] * free)))
    nv = min(nv, free - min_part)
    if step_index % 2 == 0:
        val = np.arange(kb - nv + 1, kb + 1)
        train = np.arange(ka, kb - nv - lost + 1)
    else:
        val = np.arange(ka, ka + nv)
        train = np.arange(ka + nv + lost, kb + 1)
    return train, val


def radar_frames(radar_t, radar_xy, room: dict, count: int, cfg: dict = LABEL_CFG):
    """Per radar frame: (usable [M] bool, pos [M, 2]). Usable = exactly ``count`` targets inside the room."""
    m = len(radar_t)
    if m == 0 or count < 1:
        return np.zeros(m, bool), np.zeros((m, 2), np.float32)
    mg = cfg["room_margin_m"]
    w = float(room.get("width_m") or 0.0)
    d = float(room.get("depth_m") or 0.0)
    x, y = radar_xy[..., 0], radar_xy[..., 1]
    inside = np.isfinite(x) & np.isfinite(y)
    if w > 0 and d > 0:
        inside &= (x >= -mg) & (x <= w + mg) & (y >= -mg) & (y <= d + mg)
    n_in = inside.sum(axis=1)
    usable = n_in == count
    xs = np.where(inside, np.nan_to_num(x), 0.0).sum(axis=1) / np.maximum(n_in, 1)
    ys = np.where(inside, np.nan_to_num(y), 0.0).sum(axis=1) / np.maximum(n_in, 1)
    return usable, np.stack([xs, ys], axis=1).astype(np.float32)


def step_hold(radar_t, usable, pos, t_a: float, t_b: float, cfg: dict = LABEL_CFG):
    """Stable place of a stationary step, or None."""
    sel = usable & (radar_t >= t_a) & (radar_t <= t_b)
    if int(sel.sum()) < cfg["hold_min_frames"]:
        return None
    p = pos[sel]
    med = np.median(p, axis=0)
    dev = np.linalg.norm(p - med, axis=1)
    if float(np.quantile(dev, 0.9)) > cfg["hold_max_dev_m"]:
        return None
    return med.astype(np.float32)


def window_locations(ends, dt: float, radar_t, usable, pos, hold, cfg: dict = LABEL_CFG):
    """Location label per window end bin -> (xy [N, 2], mask [N] bool, source [N]: 0 none, 1 radar, 2 hold)."""
    n = len(ends)
    xy = np.zeros((n, 2), np.float32)
    mask = np.zeros(n, bool)
    src = np.zeros(n, np.int8)
    if n == 0:
        return xy, mask, src
    order = np.argsort(radar_t, kind="stable")
    rt, us, ps = radar_t[order], usable[order], pos[order]
    for i, k in enumerate(ends):
        te = (int(k) + 1) * dt
        i0 = int(np.searchsorted(rt, te - cfg["loc_recent_s"], side="right"))
        i1 = int(np.searchsorted(rt, te, side="right"))
        p = ps[i0:i1][us[i0:i1]]
        got = False
        if len(p) >= cfg["loc_min_frames"]:
            med = np.median(p, axis=0)
            if float(np.linalg.norm(p - med, axis=1).max()) <= cfg["loc_max_dev_m"]:
                if hold is None or float(np.linalg.norm(med - hold)) <= cfg["hold_conflict_m"]:
                    xy[i], mask[i], src[i] = med, True, 1
                got = True      # there was a consistent radar reading (used or rejected as a ghost)
        if not got and hold is not None:
            if len(p) == 0 or float(np.linalg.norm(np.median(p, axis=0) - hold)) <= cfg["loc_max_dev_m"]:
                xy[i], mask[i], src[i] = hold, True, 2
    return xy, mask, src


def camera_locations(ends, dt: float, cl_t, cl_xy, cfg: dict = LABEL_CFG):
    """Location label per window end bin from camera positions -> (xy [N, 2], mask [N] bool)."""
    n = len(ends)
    xy = np.zeros((n, 2), np.float32)
    mask = np.zeros(n, bool)
    if n == 0 or len(cl_t) == 0:
        return xy, mask
    order = np.argsort(cl_t, kind="stable")
    ct, cp = np.asarray(cl_t, np.float64)[order], np.asarray(cl_xy, np.float32)[order]
    for i, k in enumerate(ends):
        te = (int(k) + 1) * dt
        j = int(np.searchsorted(ct, te))
        if 0 < j < len(ct) and ct[j] - ct[j - 1] <= cfg["cam_loc_max_gap_s"]:
            w = (te - ct[j - 1]) / max(ct[j] - ct[j - 1], 1e-6)
            xy[i], mask[i] = (1 - w) * cp[j - 1] + w * cp[j], True
            continue
        best = [m for m in (j - 1, j) if 0 <= m < len(ct)]
        if best:
            m = min(best, key=lambda m: abs(ct[m] - te))
            if abs(ct[m] - te) <= cfg["cam_loc_near_s"]:
                xy[i], mask[i] = cp[m], True
    return xy, mask


def camera_settle(t0: float, t1: float, cl_t, cl_xy, cfg: dict = LABEL_CFG) -> float:
    """Time the person reached the step's final place (median of the last 6 s): after the last camera point that
    is more than ``cam_settle_m`` away from it. Returns t0 when there is nothing to go by."""
    cl_t = np.asarray(cl_t)
    m = (cl_t >= t0) & (cl_t <= t1)
    if m.sum() < 3:
        return t0
    t, p = cl_t[m], np.asarray(cl_xy)[m]
    end = p[t >= t1 - 6.0]
    if len(end) == 0:
        return t0
    far = np.linalg.norm(p - np.median(end, axis=0), axis=1) > cfg["cam_settle_m"]
    return float(t[far].max()) + 0.5 if far.any() else t0


def step_labels(step: dict):
    """(activity index or -1, count or -1) given by the coach step itself."""
    a = step.get("activity")
    c = step.get("count")
    act = ACT_INDEX.get(a, -1) if a is not None else -1
    cnt = -1 if c is None else int(min(max(int(c), 0), MAX_COUNT))
    if act == ACT_INDEX["empty"]:
        cnt = 0
    if cnt == 0:
        act = ACT_INDEX["empty"]
    return act, cnt


def describe_split(dt: float, n_bins: int, cfg: dict = LABEL_CFG) -> str:
    return (
        f"Time-block split inside every coach step: after trimming {cfg['trim_start_s']} s at the start "
        f"and {cfg['trim_end_s']} s at the end of the step, one contiguous block "
        f"(about {int(cfg['val_fraction'] * 100)} % of the usable window positions; at the end of the step "
        f"for even step numbers, at the start for odd ones) is validation and the rest is training. "
        f"Windows are {n_bins * dt:.1f} s long; a window belongs to a block only if it lies completely "
        f"inside it, and {cfg['split_gap_s']} s of data between the blocks is used by neither, so no CSI "
        f"sample is in both a training and a validation window. Steps too short for both parts are training "
        f"only. Training windows every {cfg['train_stride_bins'] * dt:.1f} s, validation windows every "
        f"{cfg['val_stride_bins'] * dt:.1f} s. The empty-room baseline is computed from the training blocks "
        f"of the empty steps only. The split is deterministic (no random numbers). Limits: validation shares "
        f"the session, the person and (for stationary steps) the exact spot with training, so it is "
        f"optimistic about new days and new positions; 'loso' (leave one session out) is the honest number "
        f"when there are 2 or more sessions."
    )


# ------------------------------------------------------------------------------------------ dataset
@dataclass
class SessionData:
    session_id: str
    room_id: str
    t_start: float
    meta: dict
    links: list
    k0: int
    stats: np.ndarray            # [L, K, N_STAT]
    geom: np.ndarray             # [L, N_GEOM]
    baseline: dict | None = None        # dict used for this session's features
    base: dict | None = None            # arrays for window_features
    empty_train_mask: np.ndarray | None = None   # [K] bins of the training blocks of empty steps
    info: dict = field(default_factory=dict)


@dataclass
class Windows:
    sess: np.ndarray        # [N] session index
    k_end: np.ndarray       # [N] last bin, relative to the session's k0
    split: np.ndarray       # [N] 0 train, 1 val
    count: np.ndarray       # [N] 0..3 or -1
    act: np.ndarray         # [N] activity index or -1
    xy: np.ndarray          # [N, 2] metres
    xy_mask: np.ndarray     # [N] bool
    loc_src: np.ndarray     # [N] 0 none, 1 radar, 2 hold, 3 camera

    def __len__(self):
        return len(self.sess)

    def take(self, idx):
        return Windows(*[getattr(self, f)[idx] for f in self.__dataclass_fields__])


class Dataset:
    def __init__(self, sessions: list[SessionData], windows: Windows, cfg: dict):
        self.sessions = sessions
        self.w = windows
        self.cfg = cfg
        self.n_bins = int(cfg["n_bins"])
        self.l_max = max([len(s.links) for s in sessions] + [1])

    # ------------------------------------------------------------------ batches
    def batch(self, idx, rng: np.random.Generator | None = None, aug: dict | None = None):
        """Windows idx -> dict of numpy arrays: x [B, Lmax, T, F], geom [B, Lmax, G], mask [B, Lmax] + labels.
        With ``rng`` and ``aug`` the training augmentations are applied."""
        idx = np.asarray(idx)
        b = len(idx)
        t = self.n_bins
        x = np.zeros((b, self.l_max, t, N_FEAT), np.float32)
        geom = np.zeros((b, self.l_max, N_GEOM), np.float32)
        mask = np.zeros((b, self.l_max), np.float32)
        offs = np.arange(-t + 1, 1)
        sess = self.w.sess[idx]
        for si in np.unique(sess):
            s = self.sessions[int(si)]
            rows = np.nonzero(sess == si)[0]
            ke = self.w.k_end[idx[rows]]
            st = s.stats[:, ke[:, None] + offs[None, :], :].transpose(1, 0, 2, 3)   # [b, L, T, C]
            nl = len(s.links)
            base = {k: np.broadcast_to(v, (len(rows),) + v.shape) for k, v in s.base.items()}
            if rng is not None and aug:
                st, base = self._augment_inputs(st, base, rng, aug)
            xs, ok = window_features(st, base, self.cfg)
            x[rows, :nl] = xs
            mask[rows, :nl] = ok
            geom[rows, :nl] = s.geom[None]
        if rng is not None and aug:
            mask = self._drop_links(mask, sess, rng, aug)
            x *= mask[:, :, None, None]
            x += rng.normal(0, aug["feat_noise"], x.shape).astype(np.float32) * (x != 0)
        w = self.w
        cnt = w.count[idx]
        act = w.act[idx]
        return {
            "x": x, "geom": geom, "mask": mask,
            "presence": (cnt > 0).astype(np.float32), "presence_mask": (cnt >= 0).astype(np.float32),
            "count": np.maximum(cnt, 0), "count_mask": (cnt >= 0).astype(np.float32),
            "act": np.maximum(act, 0), "act_mask": (act >= 0).astype(np.float32),
            "xy": w.xy[idx].astype(np.float32), "xy_mask": w.xy_mask[idx].astype(np.float32),
        }

    def _augment_inputs(self, st, base, rng, aug):
        b = st.shape[0]
        st = st.copy()
        base = {k: v.copy() for k, v in base.items()}
        # the room has no baseline (new room, or the hub has not captured one)
        base["has"][rng.random(b) < aug["p_no_baseline"]] = 0.0
        # the baseline is stale: the empty room has drifted since it was captured
        jitter = rng.normal(0, aug["baseline_jitter"], base["profile"].shape).astype(np.float32)
        base["profile"] += jitter * rng.uniform(0, 1, (b, 1, 1)).astype(np.float32)
        base["rssi"] += rng.normal(0, aug["rssi_jitter"], base["rssi"].shape).astype(np.float32)
        # packet loss: whole bins of a link vanish
        lossy = rng.random(b) < aug["p_bin_loss"]
        if lossy.any():
            p = rng.uniform(0, aug["bin_loss_max"], (b, 1, 1)) * lossy[:, None, None]
            st[rng.random(st.shape[:3]) < p] = 0.0
        return st, base

    def _drop_links(self, mask, sess, rng, aug):
        """Random link dropout and whole-node dropout (a node offline takes all its links with it)."""
        b = mask.shape[0]
        p = rng.uniform(0, aug["link_drop_max"], (b, 1)) * (rng.random((b, 1)) < aug["p_link_drop"])
        keep = rng.random(mask.shape) >= p
        for i in np.nonzero(rng.random(b) < aug["p_node_drop"])[0]:
            links = self.sessions[int(sess[i])].links
            nodes = sorted({n for link in links for n in link})
            if len(nodes) > 2:
                dead = nodes[int(rng.integers(0, len(nodes)))]
                keep[i, :len(links)] &= [dead not in link for link in links]
        new = mask * keep
        few = new.sum(1) < 2                      # never drop (almost) everything
        new[few] = mask[few]
        return new


# ----------------------------------------------------------------------------------------- building
def load_session_data(path: str, cfg: dict, log=print) -> tuple[SessionData, Session]:
    s = load_session(path)
    links, k0, stats = session_stats(s, cfg)
    pos = node_positions(s.meta.get("room"))
    geom = link_geometry(links, pos, float(cfg["geom_scale_m"]))
    unknown = int((~np.isin(s.rx, s.nodes) | ~np.isin(s.tx, s.nodes)).sum())
    per_link = (stats[..., C_N] > 0).mean(axis=1) if stats.shape[1] else np.zeros(len(links))
    sd = SessionData(session_id=s.session_id, room_id=s.room_id, t_start=float(s.meta.get("t_start") or 0.0),
                     meta=s.meta, links=links, k0=k0, stats=stats, geom=geom)
    sd.info = {"records": int(s.t.size), "records_unknown_node": unknown, "links": len(links),
               "links_with_data": int((per_link > 0.05).sum()), "bins": int(stats.shape[1]),
               "nodes_without_position": sorted(n for n in s.nodes if n not in pos),
               "steps": len(s.steps), "radar_frames": int(len(s.radar_t))}
    log(f"data: {s.session_id}: room {s.room_id}, {s.t.size} records, {len(links)} links "
        f"({sd.info['links_with_data']} with data), {len(s.steps)} steps, {len(s.radar_t)} radar frames"
        + (f", {unknown} records from unknown nodes ignored" if unknown else ""))
    return sd, s


def build_dataset(data_root: str, session_ids: list[str], cfg: dict | None = None, log=print,
                  label_cfg: dict | None = None) -> tuple[Dataset, dict]:
    """Load recordings, make labels and the split. Returns (dataset, summary for metrics.json)."""
    cfg = dict(cfg or default_feature_cfg())
    lc = dict(LABEL_CFG, **(label_cfg or {}))
    dt = float(cfg["dt"])
    nb = int(cfg["n_bins"])
    use_cam = lc["loc_source"] == "camera"
    sessions: list[SessionData] = []
    parts = []               # the Windows columns of every used coach step
    per_session = {}
    for si, sid in enumerate(session_ids):
        sd, s = load_session_data(session_dir(data_root, sid), cfg, log)
        k_total = sd.stats.shape[1]
        sd.empty_train_mask = np.zeros(k_total, bool)
        room = s.meta.get("room") or {}
        cl_path = os.path.join(session_dir(data_root, sid), "camloc.npz")
        cl_t = cl_xy = None
        if use_cam and os.path.isfile(cl_path):
            with np.load(cl_path) as z:
                cl_t, cl_xy = z["t"].astype(np.float64), z["xy"].astype(np.float32)
        sd.info["loc_source"] = "camera" if use_cam else "radar"
        n_lab = {"steps_used": 0, "steps_too_short": 0, "train": 0, "val": 0, "loc_radar": 0, "loc_hold": 0,
                 "loc_camera": 0, "no_activity_label": 0, "settle_cut_s": 0.0}
        for sti, step in enumerate(s.steps):
            t0, t1 = float(step["t0"]), float(step["t1"])
            start = t0
            if lc["cam_settle"] and cl_t is not None and step.get("activity") == "still":
                start = camera_settle(t0, t1, cl_t, cl_xy, lc)
                n_lab["settle_cut_s"] += round(start - t0, 1)
            ka, kb = step_end_bins(start, t1, dt, nb, lc)
            ka = max(ka, sd.k0 + nb - 1)            # keep only windows that exist in the recording
            kb = min(kb, sd.k0 + k_total - 1)
            if kb < ka:
                n_lab["steps_too_short"] += 1
                continue
            tr, va = split_step(ka, kb, sti, dt, nb, lc)
            act0, cnt0 = step_labels(step)
            if cnt0 == 0:   # empty room: its training block makes the baseline
                sd.empty_train_mask[tr[0] - nb + 1 - sd.k0: tr[-1] + 1 - sd.k0] = True
            tr = tr[::lc["train_stride_bins"]]
            va = va[::lc["val_stride_bins"]]
            ends = np.concatenate([tr, va]).astype(np.int64)
            n = len(ends)
            split = np.full(n, SPLIT_VAL, np.int8)
            split[:len(tr)] = SPLIT_TRAIN
            xy = np.zeros((n, 2), np.float32)
            xm = np.zeros(n, bool)
            src = np.zeros(n, np.int8)
            if use_cam:
                if cnt0 >= 1 and cl_t is not None:
                    xy, xm = camera_locations(ends, dt, cl_t, cl_xy, lc)
                    src = np.where(xm, 3, 0).astype(np.int8)
            elif cnt0 >= 1 and len(s.radar_t):
                usable, pos = radar_frames(s.radar_t, s.radar_xy, room, cnt0, lc)
                hold = None
                if step.get("activity") in STATIONARY:
                    hold = step_hold(s.radar_t, usable, pos, t0 + lc["trim_start_s"], t1 - lc["trim_end_s"], lc)
                xy, xm, src = window_locations(ends, dt, s.radar_t, usable, pos, hold, lc)
            parts.append({"sess": np.full(n, si, np.int64), "k_end": ends - sd.k0, "split": split,
                          "count": np.full(n, cnt0, np.int64), "act": np.full(n, act0, np.int64),
                          "xy": xy, "xy_mask": xm, "loc_src": src})
            n_lab["steps_used"] += 1
            n_lab["train"] += len(tr)
            n_lab["val"] += len(va)
            if act0 < 0:
                n_lab["no_activity_label"] += n
            for key, code in (("loc_radar", 1), ("loc_hold", 2), ("loc_camera", 3)):
                n_lab[key] += int((src == code).sum())
        sd.info.update(n_lab)
        per_session[sid] = sd.info
        sessions.append(sd)
    if not parts:
        raise RuntimeError("no labelled windows (are there coach steps longer than about 5 s?)")
    windows = Windows(**{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})

    # reference motion level for links without baseline: the typical empty-room level over all sessions
    mots = []
    for sd in sessions:
        st = sd.stats[:, sd.empty_train_mask]
        ok = st[..., C_NPAIR] > 0
        if ok.any():
            mots.append(np.median(st[ok][:, C_MOT], axis=0))
    if mots:
        cfg["default_mot"] = [round(float(v), 5) for v in np.median(np.stack(mots), axis=0)]
    assign_baselines(sessions, cfg, log)
    ds = Dataset(sessions, windows, cfg)
    summary = {"per_session": per_session, "label_rules": lc, "class_counts": class_counts(windows)}
    return ds, summary


def assign_baselines(sessions: list[SessionData], cfg: dict, log=print):
    """Each session gets the baseline of its own empty steps (training blocks only); a session without empty
    steps takes the nearest-in-time baseline of the same room; otherwise it has none."""
    own = {}
    for i, sd in enumerate(sessions):
        if sd.empty_train_mask.any():
            b = baseline_from_stats(sd.stats, sd.links, sd.empty_train_mask, room_id=sd.room_id,
                                    source=f"session:{sd.session_id}", t=sd.t_start)
            if b["links"]:
                own[i] = b
    for i, sd in enumerate(sessions):
        b = own.get(i)
        if b is None:
            cands = [(abs(sessions[j].t_start - sd.t_start), j) for j in own
                     if sessions[j].room_id == sd.room_id]
            if cands:
                b = own[min(cands)[1]]
                log(f"data: {sd.session_id}: no empty step, using the baseline of {b['source']}")
            else:
                log(f"data: {sd.session_id}: no empty-room baseline for room {sd.room_id} "
                    f"(features without it)")
        sd.baseline = b
        sd.base = baseline_arrays(b, sd.links, cfg)


def room_table(sessions: list[SessionData]) -> tuple[dict, str | None]:
    """rooms for model_meta.json: per room the description and baseline of its most recent session."""
    rooms = {}
    for sd in sorted(sessions, key=lambda s: s.t_start):
        e = rooms.setdefault(sd.room_id, {})
        e.update({"room": sd.meta.get("room") or {}, "nodes": sorted({n for l in sd.links for n in l}),
                  "rate_hz": sd.meta.get("rate_hz") or 50, "last_session": sd.session_id, "t": sd.t_start})
        if sd.baseline is not None and sd.baseline.get("source") == f"session:{sd.session_id}":
            e["baseline"] = sd.baseline
        e.setdefault("baseline", None)
    default = max(sessions, key=lambda s: s.t_start).room_id if sessions else None
    return rooms, default


def class_counts(w: Windows) -> dict:
    out = {}
    for name, sp in (("train", SPLIT_TRAIN), ("val", SPLIT_VAL)):
        m = w.split == sp
        out[name] = {
            "windows": int(m.sum()),
            "activity": {a: int(((w.act == i) & m).sum()) for i, a in enumerate(ACTIVITIES)},
            "count": {str(c): int(((w.count == c) & m).sum()) for c in range(MAX_COUNT + 1)},
            "with_location": int((w.xy_mask & m).sum()),
            "location_from_radar": int(((w.loc_src == 1) & m).sum()),
            "location_from_hold": int(((w.loc_src == 2) & m).sum()),
            "location_from_camera": int(((w.loc_src == 3) & m).sum()),
        }
    return out
