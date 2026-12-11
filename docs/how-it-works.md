# How WiSense works

This page follows the data from the first WiFi packet to the final result. Code paths are relative to the
repository root.

- [1. The idea](#1-the-idea)
- [2. What CSI is, and why a body changes it](#2-what-csi-is-and-why-a-body-changes-it)
- [3. The boxes](#3-the-boxes)
- [4. The room](#4-the-room)
- [5. Firmware](#5-firmware)
- [6. The hub](#6-the-hub)
- [7. Recording](#7-recording)
- [8. Features](#8-features)
- [9. Labels](#9-labels)
- [10. Camera labels](#10-camera-labels)
- [11. The model](#11-the-model)
- [12. Training](#12-training)
- [13. Testing](#13-testing)
- [14. Problems hit and how they were solved](#14-problems-hit-and-how-they-were-solved)
- [Glossary](#glossary)
- [Appendix: packet formats and files](#appendix-packet-formats-and-files)

## 1. The idea

```mermaid
flowchart LR
    A["4 ESP32 boxes<br/>behind the walls"] -- UDP --> B["Hub server<br/>records sessions"]
    B --> C["Features<br/>3 s windows"]
    C --> D["WiSenseNet<br/>presence · activity · x,y"]
    L["Labels, only while recording<br/>voice coach → activity + count<br/>camera (radar failed) → x, y"] -.-> B
    C --> G["GPU (Google Colab)<br/>train + honest test"]
    G --> D
```

The camera and the radar are only **teachers**. They are used while recording, to write down what was happening.
The finished model sees only WiFi. That is the point of the project: sensing people with no camera, through walls,
using cheap parts.

## 2. What CSI is, and why a body changes it

A WiFi signal does not travel in one straight line. It bounces off walls, desks and people, so the receiver gets many
copies that arrive slightly late and add up. WiFi (OFDM) splits a channel into many narrow sub-frequencies called
**subcarriers**. Before decoding a packet, the receiver measures how each subcarrier arrived: how strong (amplitude)
and how shifted (phase). That measurement is the **Channel State Information (CSI)**.

Each subcarrier has a slightly different wavelength (about 12.5 cm at 2.4 GHz), so the bounced copies add up
differently on each one: the CSI is a fingerprint of all the paths in the room. A human body is mostly water and
absorbs and reflects 2.4 GHz well. Standing somewhere changes the fingerprint; moving makes it fluctuate.

| Situation | What changes in the CSI |
|---|---|
| Moving person | The shape changes from packet to packet. Easy to see. |
| Still person | The shape is different from the empty room. Needs an empty-room reference, the **baseline**. |
| Location | Which links change, and how. There is no formula: the model has to learn it. |

What the ESP32 gives:

- One packet gives 64 subcarriers × (imaginary, real) as signed bytes = 128 bytes (the "LLTF" field, 20 MHz).
- Only 52 subcarriers carry signal; the centre one and the guard bands are empty.
- **Only the amplitude is used.** On the ESP32 the phase has a random offset in every packet.
- The chip's automatic gain control changes the overall level between packets, so only the **shape** across
  subcarriers is kept (mean removed), and the signal strength (RSSI) separately.

> **Physical limit.** One ESP32 has one antenna, its phase is not synchronised with other chips, and 20 MHz of
> bandwidth cannot separate path lengths shorter than several metres. Radar-style ranging is impossible with these
> parts. That is why a neural network does the localisation, why location is the hardest output, and why the model is
> specific to the room it was trained in.

## 3. The boxes

Four identical sensing boxes, N1 to N4. Each holds an ESP32-WROOM-32U DevKit (u.FL socket for an external antenna),
a u.FL → SMA pigtail with a 2.4 GHz rubber-duck antenna, an HW-131 / MB102 power board (5 V USB out, on/off button),
a 2 × 18650 battery holder and a short USB cable.

A fifth box, **R1**, is an ESP32 with an HLK-LD2450 24 GHz radar. It reports up to 3 targets with (x, y) 10 times a
second and was meant as the location teacher. It is never a WiFi link: the hub tells it not to send sensing frames.

| | |
|---|---|
| ![Lid off](../hardware/photos/box_open_top.jpg) | ![Standing](../hardware/photos/box_open_standing.jpg) |
| Lid off: ESP32 at the top, batteries in the middle, power board with its green LED, USB cable on the right. The thin cable is the antenna pigtail going up into the hood. | Standing as it sits on the wall, with the hood tower above it. |

The enclosure was designed in CAD and 3D-printed: three parts, no screws, no supports.

| | | |
|---|---|---|
| ![Assembled](images/cad_assembled.jpg) | ![Inside](images/cad_inside.jpg) | ![Wall side](images/cad_wall.jpg) |
| Assembled | Inside: parts are taped onto engraved outlines | Wall side: flat back for mounting strips |

| Piece | Size | Notes |
|---|---|---|
| Box | 147 × 155 × 39 mm | Prints back-down, no supports. Engraved outlines show where each part goes. |
| Lid | slides in from the top | Has a window over the power button. |
| Antenna hood | 42 × 195 × 36 mm tower | Slides onto dovetail rails and clicks in. Open towards the wall. Can be foil-lined to block the other side. |
| Whole node | 147 wide × 350 tall | About 350–450 g with batteries. Mounted with removable strips, no holes. |

Print files: [`hardware/stl/`](../hardware/stl/) (`01_box.stl`, `02_lid.stl`, `03_antenna_hood.stl`).

## 4. The room

![Room layout](images/room-layout.svg)

Only a 5.25 × 5.25 m square in the middle of the classroom (Room A) counts. The boxes are not in the room: they stand
outside, behind its left and right walls, so every signal goes through one wall into the square and through
the other wall out again.

- **Coordinates:** x runs left → right (0 = the left wall), y runs front → back (0 = the front edge).
- **Links:** every box listens to every other box: 4 × 3 = **12 directed links** (N1 hearing N2 is a different link
  from N2 hearing N1). Most of them cross the square.
- **Teachers inside the room:** the radar at the front, and a camera in the front corner looking over the square.
- **Network:** all boxes join one 2.4 GHz WiFi network and send their data over the internet to the hub.

## 5. Firmware

One C++ program ([`firmware/src/main.cpp`](../firmware/src/main.cpp), PlatformIO + Arduino/ESP-IDF) runs on every
box. A stored "kind" number says whether it is a sensing box or a radar box. It:

1. joins WiFi with power saving **off**, so the radio always listens;
2. broadcasts a 12-byte **sensing frame** 50 times a second with ESP-NOW;
3. measures the CSI of the other boxes' frames, tags each with the sender id and sequence number, and queues it;
4. sends batches to the hub over UDP (many 140-byte records per datagram, sent when full or 40 ms after the first);
5. obeys the hub: rate, CSI on/off, blink LED, reboot.

Boxes are flashed and set up over USB with `tools/provision.py`.

**The detail that made CSI work: the PHY rate.** ESP-NOW sends at 1 Mbit/s by default, which uses 802.11b DSSS. DSSS
has no subcarriers, so no CSI. The firmware forces 6 Mbit/s OFDM:

```cpp
esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);
rc.rate = WIFI_PHY_RATE_6M;                       // 802.11g OFDM: has the LLTF field = CSI
const esp_err_t e = esp_now_set_peer_rate_config(BCAST, &rc);
```

**CSI configuration** (LLTF only, so every record is exactly 128 bytes):

```cpp
wifi_csi_config_t cc;
cc.lltf_en = true;            // legacy long training field: 64 subcarriers
cc.htltf_en = false;          // skip the HT fields: keeps every record 128 bytes
cc.stbc_htltf2_en = false;
cc.ltf_merge_en = true;
cc.channel_filter_en = false; // raw values, no smoothing across subcarriers
esp_wifi_set_csi_config(&cc);
esp_wifi_set_csi_rx_cb(csiCb, NULL);
esp_wifi_set_csi(true);
```

Each box transmits at its own phase inside the 20 ms period, so boxes that start together do not all transmit at
once. The CSI callback also gets the raw bytes of the frame it was measured on, so the firmware reads the sender id
and sequence number straight from that frame; CSI of any other frame is dropped. The callback only copies and queues;
it never blocks the WiFi driver.

Each record sent to the hub is `tx_id | rssi | noise | csi_len | seq | rx_time | 128 CSI bytes`. The exact byte
layout is in the [appendix](#appendix-packet-formats-and-files) and in [`firmware/include/proto.h`](../firmware/include/proto.h).

## 6. The hub

The hub is a Python FastAPI app ([`wisense/hub/server.py`](../wisense/hub/server.py)) on a server.

| Job | How |
|---|---|
| Receive data | A UDP listener on port 47800 checks a shared token, then unpacks HELLO, CSI and RADAR packets. |
| Fix the clocks | Each box has its own microsecond clock. The hub tracks the offset per box and converts every record to one shared Unix time. |
| Control the boxes | Replies to each HELLO with a CONFIG (rate 50 Hz, CSI on). |
| Dashboard | Live links, radar dots, camera, sessions and training, updated over a websocket. |
| Voice coach + recorder | Runs a protocol step by step, speaks the instructions, saves everything into a session folder. |
| Training + live model | Starts training ([`wisense/train.py`](../wisense/train.py)); runs the model live on incoming CSI ([`wisense/live.py`](../wisense/live.py)). |

**Rule: the radar box is never a WiFi link.** Radar boxes get rate 0 and CSI off, and their CSI is ignored:

```python
sense = (dev.kind & 1) and not (dev.kind & 2)
S.udp.sendto(pack_config(dev.id, dev.kind, TOKEN,
             s["rate_hz"] if sense else 0, s["csi_on"] if sense else 0, ...), dev.addr)
```

**The coach loop.** Each step is: instruction, time to get ready, record. The step itself is the label:

```python
async def run_session(sess):
    for st in sess.steps:
        sess.announce("Next. " + st["say"])        # spoken during the "get ready" time
        await sess.wait(st["prep"])                  # 8-20 s to walk to the spot
        sess.announce("Start.")
        t0 = time.time();  await sess.wait(st["secs"]);  t1 = time.time()
        sess.done.append({"step": st["step"], "t0": t0, "t1": t1,     # this IS the label
                          "activity": st["activity"], "count": st["count"]})
```

The steps are in [`wisense/hub/coach.py`](../wisense/hub/coach.py). The voice is Microsoft neural TTS (edge-tts) made
on the server and cached as MP3.

One recording on disk:

```
sessions/s20261210-193405/
  meta.json          # room, node positions, radar position, start/end time
  steps.json         # coach steps with exact start/end times = activity labels
  csi_0000.npz ...   # t, rx, tx, seq, rssi, csi[N,128]   (about 30 s per file)
  radar_0000.npz ... # t, n, xy[M,3,2] in room metres
  cam.jsonl          # live pose lines from the camera page
  thumbs/*.jpg       # one camera picture per second (named by hub time)
```

## 7. Recording

The "Classroom" protocol: 15 steps, about 11.4 minutes.

| Step | Seconds | Label | Instruction (short) |
|---|---:|---|---|
| empty_1 | 60 | empty | Leave the room, close the door |
| still_center | 30 | still | Stand still in the middle |
| still_n1 / n2 / n4 / n3 | 4 × 20 | still | Stand still at the corner nearest box 1, 2, 4, 3 |
| walk_slow | 60 | walk | Walk slowly around the square |
| walk_across | 45 | walk | Back and forth between the two walls |
| walk_normal | 60 | walk | Normal speed, random directions |
| sit | 40 | sit | Sit on a chair in the middle |
| sit_stand | 30 | sit_stand | Stand up and sit down, again and again |
| wave | 20 | wave | Wave both hands |
| jump | 15 | jump | Jump in place |
| walk_fast | 30 | walk | Walk quickly |
| empty_2 | 60 | empty | Leave again |

Three recordings were made on the evening of 10 December 2026:

| Recording | Length | CSI records | Radar frames | Camera pictures |
|---|---:|---:|---:|---:|
| 1 · s20261210-190846 | 866 s | 398,934 | 9,527 | 0 (camera page was not sending) |
| 2 · s20261210-193405 | 685 s | 304,345 | 6,466 | 738 |
| 3 · s20261210-194544 | 688 s | 308,000 | 6,092 | 746 |

About 450 CSI records per second reached the hub, out of a theoretical 600 (12 links × 50 Hz). The rest were lost over
the air or on the network. The model is trained to cope with missing packets.

## 8. Features

All in [`wisense/features.py`](../wisense/features.py). The same code runs in training and live,
so the model never sees anything different from what it was trained on.

**Stage 1: each packet → 13 numbers, then 0.1 s bins.**

```python
def csi_to_bands(csi, n_bands):
    c = csi.reshape(n, 64, 2)[:, USED_SUBCARRIERS, :]     # keep the 52 real subcarriers
    amp = np.sqrt(c[:, :, 0]**2 + c[:, :, 1]**2)           # amplitude
    lg = np.log1p(amp)                                     # log: multiplicative changes become additive
    lg -= lg.mean(axis=1, keepdims=True)                   # remove the level: cancels the chip's auto gain
    return lg.reshape(n, 13, 4).mean(axis=2)               # average 4 neighbours -> 13 "bands"
```

For every link and every 0.1 s bin the hub keeps the average band **profile** (13), the **motion** (13: the average
absolute change between consecutive packets of the link), the RSSI, and packet counts.

**The empty-room baseline.** From the empty steps of each recording, `baseline_from_stats` (same file) takes the
median profile, motion level and RSSI of every link: what
the room looks like with nobody inside. A still person shows up as a difference from it.

**Stage 2: a 3-second window → a 12 × 30 × 43 tensor** (12 links × 30 bins × 43 channels):

| Channels | Name | Meaning |
|---|---|---|
| 0–12 | dyn | Band shape minus its own 3 s average: fluctuation, needs no baseline |
| 13–25 | mot | log(packet-to-packet change ÷ empty-room change): "how much more movement than an empty room" |
| 26–38 | stat | 3 s average shape minus the empty-room shape: shows a still person |
| 39–40 | rssi | Signal-strength fluctuation, and the difference from the empty room |
| 41 | packets | Fraction of expected packets in the bin (data quality) |
| 42 | has baseline | 1 if an empty-room reference exists for this link |

Values are clipped to ±4 so one bad packet cannot dominate, and links with too few packets are masked out. Each link
also gets 6 geometry numbers (sender x/y, receiver x/y, link length, a "known" flag), which the model needs for
location.

## 9. Labels

A label is the answer the model should learn for a 3-second window. Rules: [`wisense/dataset.py`](../wisense/dataset.py).

- **Activity and people count** come from the coach step the window is in.
- **Trimming:** the first 1 s and last 0.5 s of every step are skipped, because people need a moment to react.
- **Split inside each step:** a block of about 25 % of each step is validation, the rest training, with a 1 s gap
  so no CSI sample is in both.
- **Location:** first from the radar (failed), then from the camera.

Training windows per class: empty 2,319 · still 1,524 · walk 3,649 · sit 711 · sit_stand 484 · wave 259 · jump 149.

**The radar labels failed.** Checking every step against where the person was told to stand:

| What happened | What the radar reported |
|---|---|
| Room empty | A "person" at about (1.4 m, 4.5 m) in 50–90 % of frames: a ghost |
| Person standing still, sitting, waving or jumping inside the square | Nothing (0 % of frames had a target) |
| Person walking inside the square | Usually targets at y ≈ 7.3 m, outside the square |

A model trained on these labels had a 4.2 m location error, worse than always guessing the middle of the square (1.5–2.1 m, depending on the recording).
Likely causes: rows of chairs with metal legs blocking the radar, and the LD2450 dropping people who stand still.

## 10. Camera labels

The hub saves one camera picture per second. New location labels were made from them in three steps:

1. **Find the person** in every picture with a pose model (YOLO11-pose, 17 keypoints): `python -m wisense.camera pose`.
2. **Calibrate the camera from the recording itself.** In the still steps the person stood at 5 known spots: the
   middle and the 4 corners, 0.5 m in from the walls. The pixel position of the head (and feet, when visible) at
   those spots gives 3D ↔ 2D pairs, and a pinhole camera model is fitted to them.
3. **Every picture → floor position:** a ray from the camera through the feet pixel, intersected with the floor. If
   the feet are hidden behind chairs, the head ray is used at head height.

```python
def ray_to_plane(uv, z, f, rv, tv):
    R, _ = cv2.Rodrigues(rv)
    C = (-R.T @ tv).ravel()                                           # camera centre in room metres
    d = R.T @ np.array([(uv[0] - W/2) / f, (uv[1] - H/2) / f, 1.0])   # ray through the pixel
    s = (z - C[2]) / d[2]                                             # how far until height z
    return (C + s * d)[:2]                                            # -> (x, y) on the floor
```

**Accuracy:** hiding each calibration spot in turn, fitting on the others and locating the hidden one gives a median
error of 0.41 m, about 10 times better than the radar. Code: [`wisense/camera.py`](../wisense/camera.py)
(`python -m wisense.camera locate ... --write`). The trainer reads the result (`camloc.npz`) and gives every window
the camera position at its end, interpolated between pictures (`--labels camera`). Recording 1 has no pictures, so it
has no location labels; it still trains presence and activity.

**The camera also found real labelling mistakes.** No person appeared in any of the 236 empty-room pictures (good).
But in the 20 s corner steps the person was still walking to the corner for the first 5–16 s, and those seconds were
labelled "still" (29 s in recording 2, 48 s in recording 3). In recording 3, "corner 4" was mostly spent at corner 3.
Fix: `--labels camera-settle` (the default) starts a "still" step only once the camera sees the person has arrived
(within 0.7 m of where they end up).

## 11. The model

WiSenseNet ([`wisense/model.py`](../wisense/model.py)), 108,303 parameters, trained from scratch. Small on
purpose: there is little data, and it must run live in under a millisecond.

```mermaid
flowchart LR
    X["12 links × 30 bins × 43"] --> CNN["same CNN for every link<br/>(convolution over time only)"]
    CNN --> T["time summary<br/>mean + max"]
    G["link geometry (6)"] --> M
    T --> M["mix → 96 per link"]
    M --> P["masked pooling over links<br/>+ context back to each link"]
    P --> Z["trunk"]
    Z --> H1[presence]
    Z --> H2[people count]
    Z --> H3[activity]
    Z --> H4["x, y"]
```

- **Same CNN for every link:** a (1, k) convolution slides over time but never mixes links, so the model learns once
  what movement looks like on a link.
- **Pooling over links with a mask:** any number of links in any order. A dead link is simply masked, so the model
  still works when a box is offline.
- **Geometry input:** the model knows which link crosses which part of the room. This is what makes location possible.
- **Four heads from one trunk:** the tasks help each other. Exported to ONNX, so the hub runs it without PyTorch.

## 12. Training

```
lp = BCE(presence_logit, presence)                      # someone there?
lc = CrossEntropy(count_logits, count)                  # how many?
la = CrossEntropy(activity_logits, act, label_smoothing=0.05)
lx = Huber(xy, true_xy, delta=0.5 m)                    # location; outliers hurt less
total = lp + lc + la + lx                               # each part masked where that label is missing
```

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 0.002, weight decay 0.01, warm-up then cosine decay |
| Epochs / batch | 40 epochs (20 for each honest-test model), batch 128; the epoch with the lowest validation loss is kept |
| Class balance | Rare classes are drawn more often: weight = (1 / class size)^0.75 |
| Augmentation | Random link dropout (up to 35 %), a whole box offline (15 %), no baseline (10 %), baseline drift, lost packets, small noise |

**Where it runs.** [`wisense/train.py`](../wisense/train.py) runs on any machine with PyTorch. The results in this
repository were trained on a Google Colab T4 GPU: about 4 minutes for the model and about 10 minutes for the whole
job with the honest test. The dashboard's "Train" button runs the same script on the hub. The output folder holds
`model.onnx` (what the hub runs), `model.pt`, `model_meta.json`, `metrics.json` and `train_log.txt`.

## 13. Testing

Two kinds of score, and only one is honest:

- **Same-session validation (optimistic).** Train on 75 % of each step, test on the other 25 %. Same day, same spot,
  same person: the model has seen almost the same thing. Good for catching bugs; it overstates quality.
- **Leave one recording out (honest).** Train a new model on 2 recordings and test it on the 3rd, which it never saw.
  Repeat for each recording and average. This is the headline number.

Metrics: presence accuracy (with false alarms and misses), activity accuracy and macro-F1, location median and 90th
percentile error, and robustness (no empty-room baseline; one box switched off).

The baselines it is compared with (a motion threshold and a random forest) are in
[`wisense/baselines.py`](../wisense/baselines.py). The numbers are in [results.md](results.md).

## 14. Problems hit and how they were solved

| Problem | Cause | Fix |
|---|---|---|
| No CSI from ESP-NOW frames | Default 1 Mbit/s DSSS has no subcarriers | Force 6 Mbit/s OFDM |
| Some boxes would not join WiFi on their own power | The in-box supply browned out | Power banks; a proper 5 V supply is still open |
| Radar box became a WiFi link | Saving the room added the radar as a node | Hub sends rate 0 / CSI off to radar boxes and ignores their CSI |
| No voice in some browsers | Browser speech synthesis was silent | Server-made MP3 voice (edge-tts), with a test button |
| Camera sent 0 frames in the background | Browsers pause background tabs; the camera socket needed login | Worker-based timer, login prompt on the camera page, warning on the dashboard |
| Every Colab training failed | A "Service Unavailable" line was mistaken for "machine ready" | Error lines filtered; tries A100 → L4 → T4 → G4 |
| Location error 4.2 m | Radar labels were ghosts | Camera-only location labels → 1.4 m |
| "Still" confused with "walk" | Walking-to-corner seconds labelled still | Camera-based settle trimming → 71.5 % activity |

## Glossary

| Term | Meaning |
|---|---|
| CSI | Channel State Information: per-subcarrier amplitude and phase of a received WiFi packet |
| Subcarrier | One of the 64 narrow frequencies inside a 20 MHz WiFi channel (52 used) |
| LLTF | Legacy Long Training Field: the known start of an OFDM packet, used to measure CSI |
| OFDM / DSSS | Multi-subcarrier modulation (has CSI) / old 802.11b modulation (no CSI) |
| ESP-NOW | Espressif's connectionless broadcast between ESP32s; carries the 50 Hz sensing frames |
| RSSI | Received signal strength in dBm |
| Link | One directed sender → receiver pair; 12 with 4 boxes |
| Baseline | What each link looks like when the room is empty |
| Window | 3 seconds of data (30 bins of 0.1 s): one input to the model |
| Label | The true answer for a window (activity, count, x, y) |
| LOSO | Leave one session (recording) out: the honest test |
| Macro-F1 | Average F1 over classes, so rare classes count as much as common ones |
| ONNX | A portable model file format; the hub runs it without PyTorch |

## Appendix: packet formats and files

The contract between the firmware, the hub and the Python code. All integers are little-endian, structs packed.
The same layouts are in [`firmware/include/proto.h`](../firmware/include/proto.h) and at the top of
[`wisense/hub/server.py`](../wisense/hub/server.py).

### A1. Devices

| Kind bit | Meaning |
|---|---|
| bit0 (1) | mesh CSI node: broadcasts sensing frames and reports CSI of frames heard from other nodes |
| bit1 (2) | has an HLK-LD2450 radar on UART2 (RX=GPIO16, TX=GPIO17, 256000 8N1) |

`dev_id` (u8): mesh nodes 1..99 (named `N<id>`), radar devices 101..120 (named `R<id-100>`, kind = 3: radar + mesh).
The hub assigns ids. Hardware: ESP32-WROOM-32 / 32U DevKit (classic ESP32, 4 MB flash).

### A2. Radio: sensing frames (node -> all nodes)

Every node joins the home WiFi as a station (so all nodes sit on the router's channel) and sends an
**ESP-NOW broadcast** (dest FF:FF:FF:FF:FF:FF) `rate_hz` times per second (default 50, jitter the phase per node).
The ESP-NOW PHY rate MUST be set to an OFDM rate (6 Mbit/s 802.11g, or MCS0) — the 1 Mbit/s default is DSSS and
gives no usable CSI. WiFi power save MUST be off (WIFI_PS_NONE).

Payload (12 bytes): `'W' 'S' | ver u8 = 1 | dev_id u8 | seq u32 | reserved u32 = 0`. `seq` starts at 0 on boot, +1 per frame.

Receivers: CSI callback enabled with LLTF only (lltf_en=1, htltf_en=0, stbc_htltf2_en=0, ltf_merge_en=1,
channel_filter_en=0, manu_scale=0) -> 128 bytes = 64 subcarriers x (imag int8, real int8). A receiver reports a
CSI record only for frames that are WiSense sensing frames (it must know `tx_id` and `seq` of the frame the CSI
belongs to; match the CSI event with the ESP-NOW receive event of the same frame).

### A3. Uplink: device -> hub (UDP)

UDP datagrams to `hub_host:hub_port` (default port 47800). Max datagram 1400 bytes.

Header (24 bytes):

| off | type | field |
|---|---|---|
| 0 | u8[2] | magic `'W' 'S'` |
| 2 | u8 | ver = 1 |
| 3 | u8 | type |
| 4 | u8 | dev_id |
| 5 | u8 | kind bits |
| 6 | u16 | count (records in this datagram; 0 for HELLO) |
| 8 | u8[8] | token (shared secret, same for all devices) |
| 16 | u64 | now_us: device monotonic clock (esp_timer_get_time) when the datagram is sent |

**type 1 HELLO** — every 2 s, and immediately after WiFi connects. Body (42 bytes):
`mac u8[6] | bssid u8[6] | fw_ver u16 | uptime_s u32 | wifi_rssi i8 | channel u8 | rate_hz u8 | flags u8 |
free_heap u32 | tx_count u32 | csi_count u32 | radar_frames u32 | ip u32`.
flags: bit0 CSI reporting on, bit1 radar frames seen in the last 2 s.

**type 2 CSI** — `count` records, each: `tx_id u8 | rssi i8 | noise i8 | csi_len u8 | seq u32 | rx_us u32 | csi i8[csi_len]`.
`rx_us` = low 32 bits of the device monotonic clock (same clock as now_us) when the frame was received.
Flush a datagram when full or 40 ms after its first record.

**type 3 RADAR** — `count` records (30 bytes each): `t_us u32 | n u8 | pad u8 | 3 x (x_mm i16, y_mm i16, v_cms i16, res_mm u16)`.
Already decoded from the LD2450 sign-bit format to normal signed ints; empty slots all zero; n = number of valid targets.
Send each radar frame right away (10 Hz).

### A4. Downlink: hub -> device (UDP reply to the source address of each HELLO)

**type 0x81 CONFIG** (header 16 bytes = first 16 bytes of the uplink header, dev_id = target, count = 0) + body (12 bytes):
`rate_hz u8 | csi_on u8 | identify_s u8 | reboot u8 | lock_bssid u8[6] | cfg_seq u16`.
- rate_hz: sensing broadcast rate (0 = stop broadcasting). csi_on: 1 = report CSI records.
- identify_s > 0: blink the on-board LED (GPIO2) fast for that many seconds (only when cfg_seq changed).
- reboot = 1: restart (only when cfg_seq changed).
- lock_bssid != 0: stay associated to that AP BSSID (reconnect with bssid set if on another one).
Device must verify magic, ver, token and dev_id.

### A5. Provisioning (USB serial, 115200)

On boot the firmware prints one line: `WISENSE fw=<n> mac=<AA:BB:..> id=<id> kind=<k> cfg=<0|1>`.
It accepts a line `CFG ssid=<..>;pass=<..>;host=<..>;port=<n>;token=<16 hex>;id=<n>;kind=<n>` (values URL-percent-encoded),
stores it in NVS, answers `CFG OK` and reboots. `INFO` reprints the WISENSE line. `WIPE` clears NVS config.
While running it prints a status line every 5 s: `STAT wifi=<0|1> rssi=<n> ch=<n> ip=<a.b.c.d> hub=<0|1> tx=<n> csi=<n> radar=<n>`
(hub=1 once a valid CONFIG was received in the last 10 s).

### A6. Session folder (written by the hub, read by the trainer)

`<data_root>/sessions/<session_id>/`:

- `meta.json`:
  ```json
  {"session_id": "...", "room_id": "...", "kind": "collect|test", "t_start": 1.7e9, "t_end": 1.7e9,
   "room": {"name": "...", "width_m": 3.2, "depth_m": 4.1,
            "nodes": {"1": {"x": 0.0, "y": 0.0}, "2": {...}},
            "radar": {"dev_id": 101, "x": 1.6, "y": 0.0, "yaw_deg": 0, "mirror": false}},
   "nodes": [1, 2, 3, 4], "rate_hz": 50}
  ```
- `csi_0000.npz`, `csi_0001.npz`, ... (about 30 s each, in time order): arrays
  `t` float64 [N] unix seconds (hub clock), `rx` uint8 [N], `tx` uint8 [N], `seq` uint32 [N], `rssi` int8 [N], `csi` int8 [N,128].
- `radar_0000.npz`, ...: `t` float64 [M], `n` uint8 [M], `xy` float32 [M,3,2] room coordinates in metres (NaN where no target),
  `raw` int16 [M,3,4] (x_mm, y_mm, v_cms, res_mm in the radar frame).
- `steps.json`: `[{"step": "walk_slow", "t0": ..., "t1": ..., "activity": "walk", "count": 1, "say": "..."}]` — only the
  recorded part of each coach step (the "get ready" time is excluded).
- `cam.jsonl`: one JSON per line `{"t": unix_s, "n": people, "activity": "still|walk|sit|lie|wave|jump|empty|unknown", "kp": [[[x,y,v] x33] per person]}`.
- `pred.jsonl` (test sessions): model outputs the hub logged, one JSON per line.

Activity classes (fixed order): `["empty", "still", "walk", "sit", "sit_stand", "wave", "jump", "lie"]`.
`count` is the number of people in the room (0..3). `still` = standing without moving.

### A7. Live prediction API

```python
from wisense.live import LivePredictor
p = LivePredictor(model_dir)            # model_dir has model.onnx + model_meta.json
p.push_csi(t, rx, tx, rssi, csi)        # for every record (np.int8[128]); any order within about 200 ms
p.set_baseline(baseline_or_None)        # optional: a fresher empty-room baseline for this room
out = p.predict(now)                    # None if there is not enough data, else:
# {"t": now, "presence": 0..1, "count": 1, "count_probs": [..], "xy": [x_m, y_m] | None,
#  "activity": "walk", "activity_probs": {"empty": .., ...}, "links_ok": 10, "links_total": 12}
```
