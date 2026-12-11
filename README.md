![WiSense poster](poster/WiSense_Poster.png)

# WiSense: Sensing People Through Walls with WiFi

WiSense finds out whether someone is in a room, what they are doing and where they are, using **only WiFi signals**.
Four small ESP32 boxes stand **outside** the room, behind its left and right walls, and send tiny WiFi packets to each
other 50 times a second. Every box measures the **Channel State Information (CSI)** of what it hears: how strongly
each of the 52 WiFi subcarriers arrived. A human body absorbs and reflects 2.4 GHz signals, so a person in the room
changes these measurements. A small neural network, **WiSenseNet** (108,303 parameters, trained from scratch), reads
the changes and answers every 0.25 s:

**Is someone there? · How many? · What are they doing? · Where are they?**

A camera and a radar were used only while recording, to write down the truth. The finished model sees only WiFi.

AIN4311 project by **Ahmed Can**, AI Engineering, Bahçeşehir University (BAU), Istanbul, December 2026.
Poster: [PDF](poster/WiSense_Poster.pdf).

## Start here: rerun everything from my data

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedDatori/WiSense/blob/main/main.ipynb)

**[`main.ipynb`](main.ipynb) is the main part of this repository.** It downloads my three recordings (77 MB) and
shows the data, the model and every step that improved the results, then trains the final model and tests it.
You need **no boxes, no server and no recording**: open it in Colab and choose *Runtime → Run all*
(with a GPU runtime the training takes about 10 minutes).

Without the notebook, on your own computer:

```bash
git clone https://github.com/AhmedDatori/WiSense && cd WiSense
pip install -r requirements.txt
curl -L -o wisense-data.zip https://github.com/AhmedDatori/WiSense/releases/download/data-v1/wisense-data.zip
unzip wisense-data.zip -d data
python -m wisense.train --data data --out models/final \
    --sessions s20261210-190846,s20261210-193405,s20261210-194544
python -m wisense.baselines --data data --sessions s20261210-190846,s20261210-193405,s20261210-194544
```

The recordings hold only numbers: WiFi CSI, radar targets, the coach's steps and the person's position from the
camera. No camera pictures are included.

Want to build the boxes and record your own data? See [Build your own](#build-your-own) below.

## Results

Three recordings of about 11 minutes each (one evening, one person, one room, about 1 million CSI records).
The honest test is **leave one recording out**: a new model is trained on two recordings and tested on the third,
which it never saw; this is repeated for each recording and averaged.

| | Presence | Activity (7 classes) | Location error (median) |
|---|---:|---:|---:|
| **WiSenseNet** | **97.3 %** | **71.5 %** | **1.45 m** |
| Same model with radar location labels | 96.9 % | 68.3 % | 4.23 m |
| Always guess the middle of the square | – | – | 1.77 m |

- **Presence works** through two walls with four cheap boards.
- **Walking is recognised well**; rare activities (wave, jump) had too little data.
- **Location is zone-level** (about 1.4 m), not a precise tracker.
- **The radar was a bad teacher** (ghosts, lost still people). Camera labels fixed this.
- A **random forest** baseline scored about the same or better on this small dataset (77.6 % activity, 1.09 m).
  WiSenseNet's strengths are that it reads the signal over time, works with any number of links and keeps working
  when a box is off.

All numbers, per recording and per activity: **[docs/results.md](docs/results.md)**. Raw metrics: [`results/`](results/).

## How it works

```mermaid
flowchart LR
    A["4 ESP32 boxes<br/>behind the walls<br/>50 packets/s each"] -- "CSI over UDP" --> B["Hub server<br/>recorder, voice coach,<br/>dashboard"]
    B --> C["Features<br/>3 s window<br/>12 links × 30 × 43"]
    C --> D["WiSenseNet<br/>presence · count<br/>activity · x, y"]
    L["Labels while recording<br/>coach → activity<br/>camera → x, y"] -.-> E
    C --> E["Training on a GPU<br/>+ honest test"]
    E -- "model.onnx" --> D
```

1. **Boxes** ([`firmware/`](firmware/)). Each box broadcasts a 12-byte ESP-NOW frame 50 times a second, forced to
   6 Mbit/s OFDM (the default 1 Mbit/s mode has no subcarriers, so no CSI). It measures the CSI of the other boxes'
   frames (64 subcarriers, 128 bytes) and sends batches to the hub over UDP. 4 boxes give 12 links.
2. **Hub** ([`wisense/hub/`](wisense/hub/)). A FastAPI server receives the data, puts all box clocks on one time,
   records sessions and runs a **voice coach** ("stand still in the middle", "walk slowly"). Each coach step is
   saved with its start and end time: that is the activity label.
3. **Features** ([`wisense/features.py`](wisense/features.py)). Each packet becomes 13 amplitude bands. A 3-second
   window becomes 30 time bins × 43 features per link: how much the signal moves, and how different it is from the
   empty room. The same code runs in training and live.
4. **Labels** ([`wisense/dataset.py`](wisense/dataset.py), [`wisense/camera.py`](wisense/camera.py)). Activity and
   people count come from the coach. Location comes from the camera: a pose model finds the person and a camera
   calibrated from the recording itself projects the feet onto the floor.
5. **Model** ([`wisense/model.py`](wisense/model.py), [`wisense/train.py`](wisense/train.py)). The same small CNN
   reads every link over time, the links are pooled with a mask (a box that is off is simply left out), and four
   heads give presence, count, activity and x, y. Exported to ONNX; the hub runs it live in about 1 ms.

The full walkthrough, with code excerpts and the packet formats: **[docs/how-it-works.md](docs/how-it-works.md)**.

## Build your own

Everything below is only needed to record new data. To rerun my results, the notebook is enough.

### Hardware

<p align="center">
  <img src="hardware/photos/box_closed_classroom.jpg" width="200" alt="A finished WiSense box with its antenna hood">
  <img src="docs/images/cad_assembled.jpg" width="230" alt="CAD model of the box">
  <img src="hardware/photos/box_open_top.jpg" width="360" alt="Inside a box: ESP32, batteries, power board">
</p>

| Part (per box) | Job |
|---|---|
| ESP32-WROOM-32U DevKit | Sends the WiFi frames and measures CSI (u.FL socket for an external antenna) |
| u.FL → SMA pigtail + 2.4 GHz antenna | Stands upright in the antenna hood |
| HW-131 / MB102 power board + 2 × 18650 batteries | Battery power, 5 V USB out, on/off button |
| 3D-printed enclosure | Box, sliding lid, antenna hood; no screws, no supports ([`hardware/stl/`](hardware/stl/)) |

A fifth box, **R1**, carries an HLK-LD2450 24 GHz radar. It was only a label source and is never a WiFi link.

### The room

<p align="center"><img src="docs/images/room-layout.svg" width="500" alt="Room layout: N1 and N2 behind the left wall, N3 and N4 behind the right wall, a 5.25 m square in Room A"></p>

Only a 5.25 × 5.25 m square in the middle of Room A is sensed. N1 and N2 stand outside behind the left wall, N3 and
N4 behind the right wall, about 1 m high. Most of the 12 links cross the square through two walls.

### Set up and record

You need 4 ESP32 boards (ESP32-WROOM-32U recommended), a computer or server the boxes can reach, a 2.4 GHz WiFi
network for the boxes, and Python 3.10 or newer.

**1. Settings.** Copy `secrets.example.json` to `secrets.json` and fill in your hub address, your WiFi, a 16-hex
device token, a dashboard password and a cookie secret.

**2. Hub.**

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
mkdir -p _data && python3 -c 'import json; s = json.load(open("secrets.json")); json.dump({k: s[k] for k in ("token", "password", "secret")}, open("_data/config.json", "w"))'
WISENSE_DATA=_data uvicorn wisense.hub.server:app --host 0.0.0.0 --port 8795
# dashboard: http://localhost:8795 · the boxes send UDP to port 47800 · on a server: deploy/wisense-hub.service
```

**3. Boxes.** Plug in one board at a time over USB. The script flashes the firmware (needs
[PlatformIO](https://platformio.org/)), writes the WiFi and hub settings, and names the box:

```bash
uv run tools/provision.py node --antenna external      # prints "WRITE ON THIS BOX: N1"
```

**4. Record.** Dashboard → Room setup (room size, box positions) → Record → pick a protocol. The voice coach tells
you what to do. For location labels, open `/cam` on a phone placed high in a corner, then run:

```bash
python -m wisense.camera pose yolo11m-pose.pt _data/sessions/<id>
python -m wisense.camera locate _data/sessions/<id> --write
```

**5. Train** on a GPU (a free Google Colab GPU works) or press "Train" on the dashboard:

```bash
python -m wisense.train --data _data --sessions <id>,<id>,<id> --out _data/models/my-model
python -m wisense.baselines --data _data --sessions <id>,<id>,<id>      # optional: the comparison methods
```

**6. Live.** Dashboard → Data & models → Use. The hub now predicts four times a second (tab Live).

## Repository structure

```
WiSense/
├── README.md
├── main.ipynb                start here: data, model, results (runs in Colab)
├── requirements.txt
├── secrets.example.json      settings template (copy to secrets.json, never commit it)
├── poster/                   project poster (PDF and PNG)
├── firmware/                 ESP32 firmware (PlatformIO): src/main.cpp, include/proto.h
├── wisense/                  all Python code, one package
│   ├── config.py             every constant and default setting
│   ├── recording.py          read a recorded session folder
│   ├── features.py           CSI → model input, empty-room baseline
│   ├── dataset.py            labels, train/validation split, batches, augmentation
│   ├── model.py              WiSenseNet
│   ├── train.py              training, ONNX export, metrics, leave-one-recording-out test
│   ├── baselines.py          simple methods to compare with (incl. random forest)
│   ├── live.py               live prediction with ONNX Runtime
│   ├── camera.py             camera location labels
│   └── hub/                  server.py, coach.py, web/ (dashboard and camera page)
├── tools/                    provision.py (flash and set up a box over USB)
├── deploy/                   wisense-hub.service (systemd)
├── hardware/                 stl/ (print files), photos/
├── docs/                     how-it-works.md, results.md, images/
└── results/                  metrics of the models and the baselines
                              (the recordings are a download: see "Start here")
```

## Limitations

- **Very little data:** 3 recordings, one evening, one person, one room. The results show the idea works; they do
  not show that it generalises to other people, days or rooms.
- **Empty-room false alarms** vary a lot between recordings, because each recording has only 2 minutes of empty room.
- **Rare activities** (wave, jump, sit/stand) had only 15–40 seconds of data per recording.
- **Location is learned, not measured.** One antenna per board, no phase sync between boards and 20 MHz of bandwidth
  make radar-style ranging impossible, so the model is specific to its room.

## Credits

- **Ahmed Can**: design, hardware, firmware, server, model and experiments (Bahçeşehir University, AI Engineering, 2026).
- Built with: Espressif ESP-IDF / Arduino-ESP32 (CSI and ESP-NOW), FastAPI, PyTorch, ONNX Runtime, scikit-learn,
  Ultralytics YOLO11-pose and OpenCV (camera labels), edge-tts (coach voice), Google Colab (GPUs).

## License

No license has been chosen yet. Until one is added, all rights are reserved by the author.
