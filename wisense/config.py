"""All constants and default settings in one place: CSI layout, features, labels, model and training."""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- what the model answers
ACTIVITIES = ["empty", "still", "walk", "sit", "sit_stand", "wave", "jump", "lie"]   # fixed order
MAX_COUNT = 3                                                                         # people count 0..3

# ----------------------------------------------------------------------- CSI layout (ESP32, 20 MHz)
N_SUB = 64   # subcarriers per packet; each is stored as (imag, real) int8, so a record has 128 bytes
# Subcarrier 0 and 27..37 carry no signal. The 52 used ones are listed in frequency order
# (-26..-1 are stored at 38..63, +1..+26 at 1..26), so neighbouring entries are neighbouring frequencies.
USED_SUBCARRIERS = np.array(list(range(38, 64)) + list(range(1, 27)), dtype=np.int64)

# ------------------------------------------------------------------------------- per-bin statistics
# features.bin_stats turns the packets of one link in one 0.1 s bin into these channels:
N_BANDS = 13                           # the 52 subcarriers averaged 4 by 4
C_PROF = slice(0, N_BANDS)             # mean band profile (log amplitude, per-packet mean removed)
C_MOT = slice(N_BANDS, 2 * N_BANDS)    # mean |change| of the profile from one packet to the next
C_RSSI = 2 * N_BANDS                   # mean signal strength (dBm)
C_N = 2 * N_BANDS + 1                  # packets in the bin
C_NPAIR = 2 * N_BANDS + 2              # packet pairs used for C_MOT
N_STAT = 2 * N_BANDS + 3

# Model input: N_FEAT features per (link, bin) and N_GEOM numbers that say where each link is.
N_FEAT = 3 * N_BANDS + 4               # 43
N_GEOM = 6

# A model only works with the feature version it was trained on. Raise this when the features change.
FEATURE_VERSION = 1


def default_feature_cfg() -> dict:
    """Feature settings. A copy is stored in every model (model_meta.json) and used again live."""
    return {
        "version": FEATURE_VERSION,
        "dt": 0.1,                # time bin (s); bins follow the unix clock: bin = floor(t / dt)
        "n_bins": 30,             # window length in bins (3.0 s)
        "n_bands": N_BANDS,
        "max_pair_gap": 0.25,     # two packets of a link closer than this form a "motion" pair
        "lag_s": 0.2,             # live: use data at least this old (records arrive late and out of order)
        "min_bin_frac": 0.5,      # a link is usable in a window when at least half of its bins have packets
        "pkts_per_bin_ref": 5.0,  # 50 packets/s * 0.1 s
        "s_dyn": 8.0,             # scales that bring every feature to roughly -1..1
        "s_mot": 1.0,
        "s_stat": 4.0,
        "s_rssi_dyn": 0.5,
        "s_rssi_stat": 0.2,
        "clip": 4.0,
        "mot_eps": 1e-3,
        "default_mot": [0.02] * N_BANDS,  # motion level of a link without baseline (the trainer measures it)
        "geom_scale_m": 5.0,      # metres per unit for node positions and the x, y output
    }


# ------------------------------------------------------------------------------------------- labels
LABEL_CFG = {
    # every coach step loses its first and last moments: the person needs time to react
    "trim_start_s": 1.0,
    "trim_end_s": 0.5,
    # split inside every step: one time block for validation, the rest for training, with a gap between
    "train_stride_bins": 1,
    "val_stride_bins": 2,
    "val_fraction": 0.25,
    "split_gap_s": 1.0,
    "split_min_part_s": 1.0,
    # where the location labels come from: "camera" (used for the final model) or "radar" (tried first)
    "loc_source": "camera",
    "cam_settle": True,           # "still" steps start only when the camera sees the person has arrived
    "cam_settle_m": 0.7,
    "cam_loc_max_gap_s": 2.2,     # interpolate between camera points at most this far apart
    "cam_loc_near_s": 0.8,        # otherwise use the nearest camera point if it is this close
    # radar rules (the radar loses people who stand still and reports ghosts, so it is filtered hard)
    "room_margin_m": 0.3,
    "loc_recent_s": 0.5,
    "loc_min_frames": 3,
    "loc_max_dev_m": 0.6,
    "hold_min_frames": 10,
    "hold_max_dev_m": 0.5,
    "hold_conflict_m": 1.0,
}

# ------------------------------------------------------------------------------- model and training
MODEL_CFG = {"arch": "wisense-net-1", "n_feat": N_FEAT, "n_geom": N_GEOM, "c1": 48, "c2": 64, "d": 96, "g": 32,
             "trunk": 128, "n_act": len(ACTIVITIES), "n_count": MAX_COUNT + 1, "dropout": 0.15,
             "xy_scale_m": 5.0}
ONNX_INPUTS = ["x", "geom", "mask"]
ONNX_OUTPUTS = ["presence_logit", "count_logits", "activity_logits", "xy"]

TRAIN_CFG = {
    "epochs": 40,
    "batch": 128,
    "lr": 2e-3,                  # AdamW, 1 epoch warm-up, then cosine decay to 5 %
    "weight_decay": 1e-2,
    "steps_min": 60,             # steps per epoch = windows / batch, kept between these two numbers
    "steps_max": 300,
    "huber_delta_m": 0.5,        # location loss
    "label_smoothing": 0.05,     # activity loss
    "balance_power": 0.75,       # rare classes are drawn more often: weight = (1 / class size) ** power
    "seed": 0,
    "aug": {                     # training augmentations: what goes wrong in real life
        "p_link_drop": 0.5, "link_drop_max": 0.35,   # some links have no data
        "p_node_drop": 0.15,                         # a whole box is off
        "p_no_baseline": 0.1,                        # no empty-room baseline
        "baseline_jitter": 0.01, "rssi_jitter": 0.5,  # the baseline is old
        "p_bin_loss": 0.3, "bin_loss_max": 0.2,      # packets are lost
        "feat_noise": 0.03,
    },
}
