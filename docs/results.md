# Results

Numbers from the metrics files in [`../results/`](../results/) (written by `wisense/train.py`). All three models were trained with the same code on the same 3 recordings (`s20261210-190846`, `s20261210-193405`, `s20261210-194544`, one evening, one person, one room). Only the location labels differ:

- **A. Radar labels** (`--labels radar`): x, y from the HLK-LD2450 radar inside the room.
- **B. Camera labels** (`--labels camera`): x, y from the camera (pose model + calibrated pinhole camera).
- **C. Camera labels + settle:** as B, and each "stand still" step starts only when the camera sees the person has arrived (`--labels camera-settle`). The best model.

## Honest test: leave one recording out

For each recording, a new model is trained from scratch (20 epochs) on the other two and tested on all windows of the held-out one. The table shows the mean over the folds.

| Model | Presence | Activity (7 classes) | Location median | Location p90 | File |
|---|---:|---:|---:|---:|---|
| A. Radar location labels | 96.9 % | 68.3 % | 4.23 m | 5.77 m | [`radar_labels.json`](../results/radar_labels.json) |
| B. Camera location labels | 96.7 % | 66.3 % | 1.40 m | 3.42 m | [`camera_labels.json`](../results/camera_labels.json) |
| C. Camera labels + settle | 97.3 % | 71.5 % | 1.45 m | 2.89 m | [`camera_labels_settle.json`](../results/camera_labels_settle.json) |
| Reference: always guess the middle of the square (B0) | – | – | 1.77 m | 2.87 m | [`baselines.json`](../results/baselines.json) |

Notes:

- Location is averaged only over folds that have location labels. Recording 1 has no camera pictures, so for B and C the location numbers come from recordings 2 and 3. For A, the radar gave usable location labels in only one held-out recording, so its 4.2 m comes from a single fold.
- Always answering the most common activity ("walk") would score about 42.4 % on activity.

## Per held-out recording

**A. Radar location labels**

| Held-out recording | Test windows | Presence | False alarms | Misses | Activity | Activity macro-F1 | Location median | Location p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s20261210-190846` | 2,759 | 99.6 % | 0.0 % | 0.4 % | 69.6 % | 0.43 | – | – |
| `s20261210-193405` | 2,763 | 97.0 % | 57.7 % | 0.3 % | 75.8 % | 0.51 | – | – |
| `s20261210-194544` | 2,788 | 94.0 % | 21.5 % | 5.2 % | 59.4 % | 0.32 | 4.23 m | 5.77 m |

**B. Camera location labels**

| Held-out recording | Test windows | Presence | False alarms | Misses | Activity | Activity macro-F1 | Location median | Location p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s20261210-190846` | 2,759 | 100.0 % | 0.0 % | 0.0 % | 65.1 % | 0.34 | – | – |
| `s20261210-193405` | 2,763 | 91.4 % | 16.9 % | 8.2 % | 73.5 % | 0.42 | 1.33 m | 3.24 m |
| `s20261210-194544` | 2,788 | 98.7 % | 28.5 % | 0.0 % | 60.2 % | 0.36 | 1.46 m | 3.61 m |

**C. Camera labels + settle**

| Held-out recording | Test windows | Presence | False alarms | Misses | Activity | Activity macro-F1 | Location median | Location p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s20261210-190846` | 2,759 | 99.9 % | 3.1 % | 0.0 % | 72.1 % | 0.47 | – | – |
| `s20261210-193405` | 2,547 | 96.0 % | 57.7 % | 1.1 % | 81.4 % | 0.57 | 1.40 m | 2.98 m |
| `s20261210-194544` | 2,479 | 95.9 % | 50.0 % | 1.6 % | 61.1 % | 0.32 | 1.49 m | 2.81 m |

"False alarms" is the share of empty-room windows called occupied; each recording has only about 2 minutes of empty room, so this number moves a lot between recordings.

## Activity recall per held-out recording (model C)

How often each activity was recognised (diagonal of the confusion matrix ÷ row total).

| Activity | `s20261210-190846` | `s20261210-193405` | `s20261210-194544` |
|---|---:|---:|---:|
| empty | 97 % | 42 % | 50 % |
| still | 71 % | 83 % | 59 % |
| walk | 96 % | 96 % | 83 % |
| sit | 0 % | 86 % | 0 % |
| sit_stand | 33 % | 21 % | 47 % |
| wave | 25 % | 69 % | 0 % |
| jump | 0 % | 0 % | 0 % |

## Same-session validation (optimistic)

One model trained on 75 % of every coach step and tested on the other 25 % (time blocks with a 1 s gap). Same day, same spots, same person, so these numbers are higher than the honest test. Useful for comparing settings and catching bugs.

| Model | Train / validation windows | Presence | Activity | Activity macro-F1 | Location median | Location p90 | Constant-guess location (median / p90) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. Radar location labels | 9,095 / 1,534 | 98.4 % | 85.3 % | 0.83 | 0.92 m | 1.71 m | 0.75 m / 2.00 m |
| B. Camera location labels | 9,095 / 1,534 | 98.0 % | 86.5 % | 0.78 | 0.81 m | 2.70 m | 1.77 m / 3.05 m |
| C. Camera labels + settle | 8,660 / 1,444 | 99.5 % | 92.0 % | 0.84 | 0.50 m | 2.23 m | 1.16 m / 2.86 m |

The constant guess here is the mean training position, scored on that model's own validation windows; it differs between models because their location labels differ.

## Robustness (same-session validation)

| Model | Test | Presence | Activity | Location median |
|---|---|---:|---:|---:|
| A. Radar location labels | no empty-room baseline | 94.7 % | 77.2 % | 1.08 m |
| A. Radar location labels | one box switched off | 94.9 % | 83.7 % | 1.29 m |
| B. Camera location labels | no empty-room baseline | 92.1 % | 74.6 % | 0.96 m |
| B. Camera location labels | one box switched off | 95.3 % | 81.7 % | 1.39 m |
| C. Camera labels + settle | no empty-room baseline | 93.6 % | 82.3 % | 0.64 m |
| C. Camera labels + settle | one box switched off | 94.8 % | 87.9 % | 0.80 m |

The model degrades gently instead of breaking when the baseline is missing or a box is offline.

## Data

| Recording | CSI records | Links with data | Radar frames | Camera location labels | Settle cut (C) |
|---|---:|---:|---:|---:|---:|
| `s20261210-190846` | 398,915 | 12 / 12 | 9,526 | 0 windows | 0 s |
| `s20261210-193405` | 304,324 | 12 / 12 | 6,466 | 2,195 windows | 29 s |
| `s20261210-194544` | 307,994 | 12 / 12 | 6,092 | 1,990 windows | 48 s |

Training windows per activity (model C): empty 2,319 · still 1,089 · walk 3,649 · sit 711 · sit_stand 484 · wave 259 · jump 149.

## Compared with simple methods

Same honest test, same windows, same metric code ([`wisense/baselines.py`](../wisense/baselines.py), raw numbers in
[`../results/baselines.json`](../results/baselines.json)). Mean over the 3 held-out recordings:

| Method | Presence | False alarms (empty room) | Activity | Macro-F1 | Location (median) |
|---|---:|---:|---:|---:|---:|
| B0. Always the most common answer, middle of the square | 95.0 % | 100 % | 54.9 % | 0.10 | 1.77 m |
| B1. Motion threshold (no AI) | 69.7 % | 29 % | 55.5 % | 0.15 | 1.77 m |
| B2. Random forest (scikit-learn, 150 trees) | 97.9 % | 22 % | 77.6 % | 0.47 | 1.09 m |
| **WiSenseNet (model C)** | **97.3 %** | **37 %** | **71.5 %** | **0.45** | **1.45 m** |

The random forest is a strong baseline here: with about 6,000 very similar windows from two recordings per fold,
summary numbers per link in a fixed order are enough, and it scored better than WiSenseNet on activity, location and
false alarms. The differences are about as large as the spread between folds, so with 3 folds no difference is
statistically significant. What WiSenseNet adds is flexibility: it reads the signal over time, works with any number
of links in any order, keeps working when a box is off, and runs live in under a millisecond. Whether it overtakes the
forest with more recordings and more people is the main open question.

## Model and training (model C)

- WiSenseNet, 108,303 parameters, 40 epochs (best epoch 33), trained on a Google Colab T4 GPU in 235 s; whole job with the honest test 10 min.
- Exported to ONNX (opset 17); the metrics above were computed with `model.onnx (onnxruntime)`.

## How the split works (from the metrics file)

> Time-block split inside every coach step: after trimming 1.0 s at the start and 0.5 s at the end of the step, one contiguous block (about 25 % of the usable window positions; at the end of the step for even step numbers, at the start for odd ones) is validation and the rest is training. Windows are 3.0 s long; a window belongs to a block only if it lies completely inside it, and 1.0 s of data between the blocks is used by neither, so no CSI sample is in both a training and a validation window. Steps too short for both parts are training only. Training windows every 0.1 s, validation windows every 0.2 s. The empty-room baseline is computed from the training blocks of the empty steps only. The split is deterministic (no random numbers). Limits: validation shares the session, the person and (for stationary steps) the exact spot with training, so it is optimistic about new days and new positions; 'loso' (leave one session out) is the honest number when there are 2 or more sessions.

> each fold: a new model trained from scratch for 20 epochs on the other sessions (their training blocks), tested on all windows of the held-out session except the training blocks of its empty steps (those make its baseline). At most 5 folds (the most recent sessions).
