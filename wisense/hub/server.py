"""WiSense hub: the server between the boxes and the dashboard.

    uvicorn wisense.hub.server:app --host 0.0.0.0 --port 8795        (run from the repository folder)

- UDP ingest: the boxes send HELLO, CSI and RADAR packets (port 47800); the hub answers HELLO with CONFIG.
- Clocks: every box's microsecond clock is mapped onto one shared unix time.
- Recorder + voice coach: tells the person what to do and saves each step's start and end time (the labels).
- Dashboard: REST API and a WebSocket that sends a snapshot 4 times a second; /cam is the camera phone page.
- Live model: every 0.25 s the newest 3 s window goes through the ONNX model (wisense/live.py).
- Training: the dashboard can start wisense/train.py on this machine.
Settings and data live in WISENSE_DATA (default /var/lib/wisense).
"""
import asyncio
import collections
import contextlib
import hashlib
import hmac
import json
import math
import os
import secrets
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from wisense.config import USED_SUBCARRIERS
from wisense.live import LivePredictor

from .coach import PROTOCOLS, PoseActivity, protocol_steps, protocol_summary

DATA = Path(os.environ.get("WISENSE_DATA", "/var/lib/wisense"))
REPO = Path(__file__).resolve().parents[2]
WEB = Path(__file__).resolve().parent / "web"
UDP_PORT = int(os.environ.get("WISENSE_UDP_PORT", "47800"))
DASH_SUB = np.sort(USED_SUBCARRIERS)[::4]   # 13 subcarriers for the small signal pictures on the dashboard

# ------------------------------------------------------ packet formats (same as firmware/include/proto.h)
MAGIC = b"WS"
VER = 1
T_HELLO, T_CSI, T_RADAR, T_CONFIG = 1, 2, 3, 0x81

HDR = struct.Struct("<2sBBBBH8sQ")            # 24 bytes
HDR16 = struct.Struct("<2sBBBBH8s")           # 16 bytes (downlink)
HELLO = struct.Struct("<6s6sHIbBBBIIIII")     # 42 bytes
CSI_REC = struct.Struct("<BbbBII")            # 12 bytes + csi
RADAR_REC = struct.Struct("<IBBhhhHhhhHhhhH") # 30 bytes
CONFIG = struct.Struct("<BBBB6sH")            # 12 bytes

assert (HDR.size, HELLO.size, CSI_REC.size, RADAR_REC.size, CONFIG.size) == (24, 42, 12, 30, 12)


def parse_header(data, token):
    """-> (type, dev_id, kind, count, now_us, body) or None if not a valid WiSense datagram."""
    if len(data) < HDR.size:
        return None
    magic, ver, typ, dev_id, kind, count, tok, now_us = HDR.unpack_from(data)
    if magic != MAGIC or ver != VER or tok != token:
        return None
    return typ, dev_id, kind, count, now_us, data[HDR.size:]


def parse_hello(body):
    if len(body) < HELLO.size:
        return None
    (mac, bssid, fw, uptime, rssi, chan, rate, flags, heap, tx, csi, radar, ip) = HELLO.unpack_from(body)
    return {"mac": mac.hex(":"), "bssid": bssid.hex(":"), "fw": fw, "uptime": uptime, "rssi": rssi,
            "ch": chan, "rate": rate, "csi_on": bool(flags & 1), "radar_ok": bool(flags & 2), "heap": heap,
            "tx": tx, "csi": csi, "radar": radar,
            "ip": ".".join(str((ip >> s) & 255) for s in (0, 8, 16, 24))}


def pack_config(dev_id, kind, token, rate_hz, csi_on, identify_s, reboot, lock_bssid, cfg_seq):
    bssid = bytes.fromhex(lock_bssid.replace(":", "")) if lock_bssid else bytes(6)
    return (HDR16.pack(MAGIC, VER, T_CONFIG, dev_id, kind, 0, token)
            + CONFIG.pack(rate_hz, int(csi_on), identify_s, int(reboot), bssid, cfg_seq & 0xFFFF))


def jload(p, default):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def jsave(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


for d in ("sessions", "models"):
    (DATA / d).mkdir(parents=True, exist_ok=True)
CFG = jload(DATA / "config.json", None)
if CFG is None:
    CFG = {"token": secrets.token_hex(8), "password": secrets.token_urlsafe(9),
           "secret": secrets.token_hex(16)}
    jsave(DATA / "config.json", CFG)
    os.chmod(DATA / "config.json", 0o600)
TOKEN = bytes.fromhex(CFG["token"])
COOKIE = hmac.new(CFG["secret"].encode(), b"dashboard", "sha256").hexdigest()


# ------------------------------------------------------------------ runtime state
class Dev:
    """Live state of one device (clock offset, last HELLO, where to send config)."""

    def __init__(self, dev_id, kind):
        self.id, self.kind = dev_id, kind
        self.addr = None
        self.last = 0.0
        self.h = {}
        self.diffs = collections.deque()
        self.offset = None
        self.cfg_seq = 1
        self.identify_s = 0
        self.reboot = 0

    def clock(self, now_us, t):
        """Estimate hub_time - device_time. The smallest difference in 20 s had the least network delay."""
        d = t - now_us / 1e6
        if self.offset is not None and abs(d - self.offset) > 2.0:
            self.diffs.clear()      # the device rebooted
        self.diffs.append((t, d))
        while self.diffs[0][0] < t - 20:
            self.diffs.popleft()
        self.offset = min(x[1] for x in self.diffs)

    def hub_time(self, now_us, low32):
        """A record's 32-bit microsecond stamp -> hub time (the packet's 64-bit clock gives the top bits)."""
        return (now_us - ((now_us - low32) & 0xFFFFFFFF)) / 1e6 + self.offset


class Link:
    """Recent frames of one directed link (tx -> rx): rate, loss, RSSI, how much the channel moves."""

    def __init__(self):
        self.rows = collections.deque()     # (t, seq, rssi, amp[13] | None)
        self.last_seq = None

    def add(self, t, seq, rssi, csi):
        if self.last_seq is not None and seq + 500 < self.last_seq:
            self.rows.clear()               # the sender rebooted
        self.last_seq = seq
        amp = None
        if len(csi) == 128:
            a = np.frombuffer(csi, np.int8).astype(np.float32)
            amp = np.hypot(a[0::2], a[1::2])[DASH_SUB]
            m = float(amp.mean())
            amp = amp / m if m > 0 else None
        self.rows.append((t, seq, rssi, amp))
        while self.rows[0][0] < t - 4:
            self.rows.popleft()

    def stats(self, now):
        rows = [r for r in self.rows if r[0] > now - 3]
        if len(rows) < 3:
            return None
        seqs = [r[1] for r in rows]
        expected = max(seqs) - min(seqs) + 1
        span = rows[-1][0] - rows[0][0]
        rate = (len(rows) - 1) / span if span > 0.3 else len(rows) / 3
        rssi = sum(r[2] for r in rows) / len(rows)
        loss = max(0.0, 1 - len(rows) / expected)
        amps = [r[3] for r in rows if r[3] is not None and r[0] > now - 2]
        motion = float(np.std(np.stack(amps), axis=0).mean() * 100) if len(amps) >= 10 else None
        grade = "good" if rssi >= -67 and loss < 0.05 else "fair" if rssi >= -80 and loss < 0.25 else "weak"
        return {"rate": round(rate, 1), "loss": round(loss * 100, 1), "rssi": round(rssi, 1),
                "motion": None if motion is None else round(motion, 2), "grade": grade, "csi": bool(amps)}


def _save_csi(path, rows):
    t, rx, tx, seq, rssi, csi = zip(*rows)
    t = np.array(t)
    order = np.argsort(t, kind="stable")
    np.savez_compressed(
        path, t=t[order],
        rx=np.array(rx, np.uint8)[order], tx=np.array(tx, np.uint8)[order],
        seq=np.array(seq, np.uint32)[order], rssi=np.array(rssi, np.int8)[order],
        csi=np.frombuffer(b"".join(csi), np.int8).reshape(-1, 128)[order])


def _save_radar(path, rows):
    t, n, xy, raw = zip(*rows)
    np.savez_compressed(path, t=np.array(t), n=np.array(n, np.uint8),
                        xy=np.array(xy, np.float32), raw=np.array(raw, np.int16))


class Recorder:
    """Buffers one session's streams and writes a chunk file about every 30 s."""

    def __init__(self, folder):
        self.dir = Path(folder)
        (self.dir / "thumbs").mkdir(parents=True, exist_ok=True)
        self.csi_rows, self.radar_rows = [], []
        self.csi_i = self.radar_i = 0
        self.csi_total = self.radar_total = self.cam_total = 0
        self.cam_f = open(self.dir / "cam.jsonl", "a")
        self.pred_f = None
        self.closed = False     # the session stays visible for a moment after stop: ignore late writes

    def counts(self):
        return {"csi": self.csi_total, "radar": self.radar_total, "cam": self.cam_total}

    def csi(self, t, rx, tx, seq, rssi, csi):
        self.csi_rows.append((t, rx, tx, seq, rssi, csi))
        self.csi_total += 1

    def radar(self, t, n, xy, raw):
        self.radar_rows.append((t, n, xy, raw))
        self.radar_total += 1

    def cam(self, obj):
        if self.closed:
            return
        self.cam_f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self.cam_total += 1

    def pred(self, obj):
        if self.closed:
            return
        if self.pred_f is None:
            self.pred_f = open(self.dir / "pred.jsonl", "a")
        self.pred_f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    async def flush(self):
        csi, self.csi_rows = self.csi_rows, []
        radar, self.radar_rows = self.radar_rows, []
        if csi:
            path = self.dir / f"csi_{self.csi_i:04d}.npz"
            self.csi_i += 1
            await asyncio.to_thread(_save_csi, path, csi)
        if radar:
            path = self.dir / f"radar_{self.radar_i:04d}.npz"
            self.radar_i += 1
            await asyncio.to_thread(_save_radar, path, radar)
        self.cam_f.flush()
        if self.pred_f:
            self.pred_f.flush()

    async def close(self):
        await self.flush()
        self.closed = True
        self.cam_f.close()
        if self.pred_f:
            self.pred_f.close()


class Session:
    """One recording: the coach walks through the steps, the recorder stores every stream."""

    def __init__(self, room, kind, protocol):
        self.id = time.strftime("s%Y%m%d-%H%M%S")
        self.room, self.kind, self.protocol = room, kind, protocol
        self.steps = protocol_steps(protocol)
        self.dir = DATA / "sessions" / self.id
        self.rec = Recorder(self.dir)
        self.t_start = time.time()
        self.idx = 0
        self.phase = "prep"         # prep | run | done
        self.paused = False
        self.remaining = 0.0
        self.cmd = None
        self.say, self.say_id = "", 0
        self.done = []
        self.task = None            # keeps a reference, so the coach task is not garbage-collected

    def announce(self, text):
        self.say, self.say_id = text, self.say_id + 1

    async def wait(self, seconds):
        """Count down; returns 'ok', or the command that interrupted it ('skip' | 'redo' | 'stop')."""
        self.remaining = float(seconds)
        last = time.time()
        while self.remaining > 0:
            await asyncio.sleep(0.1)
            now = time.time()
            if not self.paused:
                self.remaining -= now - last
            last = now
            if self.cmd:
                cmd, self.cmd = self.cmd, None
                return cmd
        return "ok"

    def meta(self, final=False):
        nodes = sorted(int(k) for k in (self.room.get("nodes") or {}) if int(k) < 100)   # never the radar
        return {"session_id": self.id, "room_id": self.room["id"], "kind": self.kind,
                "protocol": self.protocol, "t_start": self.t_start, "t_end": time.time() if final else None,
                "room": self.room, "nodes": nodes, "rate_hz": S.settings["rate_hz"],
                "counts": self.rec.counts(), "steps_done": len(self.done)}

    def view(self):
        st = self.steps[self.idx] if self.idx < len(self.steps) else None
        nxt = self.steps[self.idx + 1] if self.idx + 1 < len(self.steps) else None
        return {"id": self.id, "kind": self.kind, "protocol": self.protocol, "room_id": self.room["id"],
                "idx": self.idx, "n_steps": len(self.steps), "phase": self.phase, "paused": self.paused,
                "remaining": round(max(self.remaining, 0), 1), "step": st, "next": nxt and nxt["say"],
                "say": self.say, "say_id": self.say_id, "elapsed": round(time.time() - self.t_start),
                "counts": self.rec.counts(), "done": [d["step"] for d in self.done]}


class State:
    def __init__(self):
        self.devices = {int(k): v for k, v in jload(DATA / "devices.json", {}).items()}
        self.rooms = jload(DATA / "rooms.json", {})
        self.settings = {"rate_hz": 50, "csi_on": 1, "lock_bssid": "", "active_room": None,
                         "active_model": None, **jload(DATA / "settings.json", {})}
        self.rt = {}                                # dev_id -> Dev
        self.links = collections.defaultdict(Link)  # (rx, tx) -> Link
        self.radar = None
        self.pose = PoseActivity()
        self.cam = {"last": 0.0, "people": [], "aspect": 0.75, "thumb_t": 0.0}
        self.session = None
        self.clients = set()
        self.predictor = None
        self.pred = None
        self.jobs = {}              # model_id -> Popen
        self.udp = None
        self.unknown = 0
        self.model_err = None

    def save_devices(self):
        jsave(DATA / "devices.json", self.devices)

    def save_settings(self):
        jsave(DATA / "settings.json", self.settings)

    def room(self):
        return self.rooms.get(self.settings.get("active_room") or "")


S = State()


def radar_to_room(room, x, y):
    """Radar frame (x to the radar's right, y straight ahead, metres) -> room coordinates."""
    r = (room or {}).get("radar") or {}
    if r.get("mirror"):
        x = -x
    yaw = math.radians(r.get("yaw_deg", 0))     # 0 = radar looks along +y, 90 = along +x
    return (r.get("x", 0) + x * math.cos(yaw) + y * math.sin(yaw),
            r.get("y", 0) - x * math.sin(yaw) + y * math.cos(yaw))


# ------------------------------------------------------------------ UDP ingest
def send_config(dev):
    s = S.settings
    # Radar boxes (kind & 2) are label sources inside the room, never WiFi links: they must not send
    # sensing frames (rate 0) and must not report CSI (csi_on 0). Only the pure sensing boxes make links.
    sense = (dev.kind & 1) and not (dev.kind & 2)
    S.udp.sendto(pack_config(dev.id, dev.kind, TOKEN,
                             s["rate_hz"] if sense else 0, s["csi_on"] if sense else 0,
                             dev.identify_s, dev.reboot, s.get("lock_bssid") or "", dev.cfg_seq), dev.addr)


class Ingest(asyncio.DatagramProtocol):
    def connection_made(self, transport):
        S.udp = transport

    def datagram_received(self, data, addr):
        now = time.time()
        p = parse_header(data, TOKEN)
        if p is None or p[1] not in S.devices:     # not ours, or a box that was never provisioned
            S.unknown += 1
            return
        typ, dev_id, kind, count, now_us, body = p
        dev = S.rt.get(dev_id)
        if dev is None:
            dev = S.rt[dev_id] = Dev(dev_id, kind)
        dev.addr, dev.last, dev.kind = addr, now, kind
        dev.clock(now_us, now)
        if typ == T_HELLO:
            h = parse_hello(body)
            if h:
                dev.h = h
                send_config(dev)
        elif typ == T_CSI:
            self.on_csi(dev, count, now_us, body)
        elif typ == T_RADAR:
            self.on_radar(dev, count, now_us, body)

    def on_csi(self, dev, count, now_us, body):
        if dev.kind & 2:            # a radar box never takes part in WiFi links
            return
        off = 0
        rec = S.session.rec if S.session else None
        for _ in range(count):
            if off + CSI_REC.size > len(body):
                break
            tx, rssi, _noise, clen, seq, rx_us = CSI_REC.unpack_from(body, off)
            off += CSI_REC.size
            csi = body[off:off + clen]
            off += clen
            if len(csi) != clen:
                break
            if int((S.devices.get(tx) or {}).get("kind", 1)) & 2:     # heard a radar box: not a link
                continue
            t = dev.hub_time(now_us, rx_us)
            S.links[(dev.id, tx)].add(t, seq, rssi, csi)
            if clen == 128:
                if rec:
                    rec.csi(t, dev.id, tx, seq, rssi, csi)
                if S.predictor:
                    S.predictor.push_csi(t, dev.id, tx, rssi, np.frombuffer(csi, np.int8))

    def on_radar(self, dev, count, now_us, body):
        room = S.room()
        for i in range(min(count, len(body) // RADAR_REC.size)):
            v = RADAR_REC.unpack_from(body, i * RADAR_REC.size)
            t = dev.hub_time(now_us, v[0])
            raw = [list(v[3 + 4 * k: 7 + 4 * k]) for k in range(3)]     # 3 targets: x_mm, y_mm, v_cms, res
            targets, xy = [], []
            for x_mm, y_mm, v_cms, res in raw:
                if x_mm == 0 and y_mm == 0 and v_cms == 0 and res == 0:
                    xy.append([float("nan")] * 2)
                    continue
                rx, ry = radar_to_room(room, x_mm / 1000, y_mm / 1000)
                xy.append([rx, ry])
                targets.append({"x": round(rx, 2), "y": round(ry, 2), "v": v_cms / 100,
                                "rx": x_mm / 1000, "ry": y_mm / 1000})
            S.radar = {"t": t, "dev": dev.id, "targets": targets}
            fan(json.dumps({"type": "radar", "t": round(t, 3), "dev": dev.id, "targets": targets},
                           separators=(",", ":")))
            if S.session:
                S.session.rec.radar(t, len(targets), xy, raw)


# ------------------------------------------------------------------ coach
async def run_session(sess):
    """Each step: say the instruction, wait the "get ready" time, record. A recorded step is a label."""
    try:
        i = 0
        while i < len(sess.steps):
            st = sess.steps[i]
            sess.idx, sess.phase = i, "prep"
            sess.announce(st["say"] if i == 0 else "Next. " + st["say"])
            r = await sess.wait(st["prep"])
            if r == "ok":
                sess.phase = "run"
                sess.announce("Start.")
                t0 = time.time()
                r = await sess.wait(st["secs"])
                t1 = time.time()
                if r == "ok" or (r == "stop" and t1 - t0 > 5):     # a stopped step counts if long enough
                    sess.done.append({"step": st["step"], "t0": t0, "t1": t1, "activity": st["activity"],
                                      "count": st["count"], "say": st["say"]})
                    jsave(sess.dir / "steps.json", sess.done)
            if r == "stop":
                break
            if r != "redo":     # "ok" and "skip" go on to the next step, "redo" repeats this one
                i += 1
        sess.phase = "done"
        sess.announce("All done. Thank you.")
    finally:
        await sess.rec.close()
        jsave(sess.dir / "steps.json", sess.done)
        jsave(sess.dir / "meta.json", sess.meta(final=True))
        await asyncio.sleep(2.5)            # let the last sentence reach the clients
        if S.session is sess:
            S.session = None


def list_sessions():
    out = []
    for d in sorted((DATA / "sessions").iterdir(), reverse=True):
        m = jload(d / "meta.json", None)
        if m:
            m = {k: v for k, v in m.items() if k != "room"} | {"room_name": m.get("room", {}).get("name")}
            m["size_mb"] = round(sum(f.stat().st_size for f in d.glob("*") if f.is_file()) / 1e6, 1)
            out.append(m)
    return out


# ------------------------------------------------------------------ models / training
def start_training(session_ids, epochs=None):
    """Run wisense/train.py on this machine as a separate process; it reports progress in status.json."""
    if any(p.poll() is None for p in S.jobs.values()):
        raise HTTPException(409, "A training job is already running")
    if not session_ids:
        raise HTTPException(400, "No sessions to train on")
    mid = time.strftime("m%Y%m%d-%H%M%S")
    out = DATA / "models" / mid
    out.mkdir(parents=True)
    cmd = [sys.executable, "-m", "wisense.train", "--data", str(DATA), "--sessions", ",".join(session_ids),
           "--out", str(out), "--status-file", str(out / "status.json")]
    if epochs:
        cmd += ["--epochs", str(int(epochs))]
    jsave(out / "status.json", {"state": "starting", "started": time.time(), "updated": time.time(),
                                "sessions": session_ids})
    S.jobs[mid] = subprocess.Popen(cmd, cwd=REPO, env=dict(os.environ, PYTHONUNBUFFERED="1"),
                                   stdout=open(out / "launch.log", "w"), stderr=subprocess.STDOUT)
    return mid


def list_models():
    out = []
    for d in sorted((DATA / "models").iterdir(), reverse=True):
        st = jload(d / "status.json", {})
        job = S.jobs.get(d.name)
        if job is not None and job.poll() is not None and st.get("state") not in ("done", "error"):
            st = st | {"state": "error",
                       "message": f"training process ended with code {job.returncode}; see launch.log"}
        out.append({"id": d.name, "status": st, "metrics": jload(d / "metrics.json", None),
                    "ready": (d / "model.onnx").exists(), "active": S.settings.get("active_model") == d.name})
    return out


def load_predictor():
    S.predictor, S.pred, S.model_err = None, None, None
    mid = S.settings.get("active_model")
    if not mid:
        return
    try:
        room = S.room()
        # The active room's node layout (it may be a room the model has not seen yet), and its last
        # empty-room calibration if there is one; otherwise the baseline stored in the model is used.
        S.predictor = LivePredictor(str(DATA / "models" / mid), room_id=room and room["id"], room=room)
        b = room and jload(DATA / "baselines" / f"{room['id']}.json", None)
        if b:
            S.predictor.set_baseline(b)
    except Exception as e:      # the dashboard shows the reason
        S.model_err = f"{type(e).__name__}: {e}"


def set_active_room(rid):
    """Switch the room in use; the live model then uses that room's node layout and calibration."""
    if S.settings.get("active_room") != rid:
        S.settings["active_room"] = rid
        S.save_settings()
        load_predictor()


def model_score(mid):
    """One number to compare models: presence + count + activity accuracy, minus localisation error.
    Leave-one-session-out numbers are used when present (they show how well a model handles a new day)."""
    m = jload(DATA / "models" / mid / "metrics.json", None) or {}
    m = m.get("loso") or m
    return (m.get("presence_acc") or 0) + (m.get("count_acc") or 0) + (m.get("activity_acc") or 0) \
        - 0.3 * (m.get("loc_median_m") or 1.5)


async def predict_loop():
    while True:
        await asyncio.sleep(0.25)
        p = S.predictor
        if not p:
            continue
        try:
            out = await asyncio.to_thread(p.predict, time.time())
        except Exception as e:
            S.model_err = f"{type(e).__name__}: {e}"
            continue
        S.pred = out
        if out and S.session and S.session.kind == "test":
            n, act = S.pose.current(time.time())
            radar = S.radar if S.radar and time.time() - S.radar["t"] < 1 else None
            S.session.rec.pred({"t": out["t"], "pred": out, "radar": radar and radar["targets"],
                                "cam": {"n": n, "activity": act}})


async def housekeeping():
    tick = 0
    while True:
        await asyncio.sleep(3)
        tick += 1
        if S.session and tick % 10 == 0:
            await S.session.rec.flush()
            jsave(S.session.dir / "meta.json", S.session.meta())
        for mid, job in list(S.jobs.items()):
            if job.poll() is not None:
                del S.jobs[mid]
                if not (DATA / "models" / mid / "model.onnx").exists():
                    continue
                # Continuous learning: a new model was trained on all recordings so far, starting from the
                # active one. It replaces the active model unless it is clearly worse.
                cur = S.settings.get("active_model")
                if not cur or model_score(mid) >= model_score(cur) - 0.05:
                    S.settings["active_model"] = mid
                    S.save_settings()
                    load_predictor()


# ------------------------------------------------------------------ dashboard snapshot
HELLO_FIELDS = ("rssi", "ch", "bssid", "fw", "uptime", "rate", "tx", "csi", "heap", "ip", "radar_ok")


def snapshot():
    now = time.time()
    devs = []
    for dev_id, d in sorted(S.devices.items()):
        rt = S.rt.get(dev_id)
        h = rt.h if rt else {}
        devs.append({**d, "online": bool(rt and now - rt.last < 6),
                     "age": round(now - rt.last, 1) if rt else None, **{k: h.get(k) for k in HELLO_FIELDS}})
    links = []
    for (rx, tx), link in S.links.items():
        st = link.stats(now)
        if st:
            links.append({"rx": rx, "tx": tx, **st})
    radar = None
    if S.radar and now - S.radar["t"] < 1.5:
        radar = {"dev": S.radar["dev"], "targets": S.radar["targets"]}
    cam_online = now - S.cam["last"] < 3
    n, act = S.pose.current(now) if cam_online else (None, "unknown")
    return {"type": "state", "t": now, "devices": devs, "links": links, "radar": radar,
            "cam": {"online": cam_online, "n": n, "activity": act, "aspect": S.cam["aspect"],
                    "people": S.cam["people"] if cam_online else [], "video": now - S.cam["thumb_t"] < 3},
            "session": S.session.view() if S.session else None,
            "pred": S.pred if S.pred and now - S.pred["t"] < 2 else None,
            "model": {"active": S.settings.get("active_model"), "loaded": S.predictor is not None,
                      "error": S.model_err, "training": [m for m, j in S.jobs.items() if j.poll() is None]},
            "settings": S.settings, "unknown": S.unknown}


_busy = set()


async def _send(ws, data):
    try:
        if isinstance(data, bytes):
            await ws.send_bytes(data)
        else:
            await ws.send_text(data)
    except Exception:
        S.clients.discard(ws)
    finally:
        _busy.discard(ws)


def fan(data):
    """Send to every dashboard without waiting. A viewer that is still busy with the previous message skips
    this one: live video and radar stay current instead of building up a delay, and one slow phone never
    slows the rest."""
    for ws in list(S.clients):
        if ws in _busy:
            continue
        _busy.add(ws)
        asyncio.create_task(_send(ws, data))


async def broadcast_loop():
    while True:
        await asyncio.sleep(0.25)
        if S.clients:
            fan(json.dumps(snapshot(), separators=(",", ":")))


# ------------------------------------------------------------------ app
@contextlib.asynccontextmanager
async def lifespan(app):
    loop = asyncio.get_running_loop()
    transport, _ = await loop.create_datagram_endpoint(Ingest, local_addr=("0.0.0.0", UDP_PORT))
    load_predictor()
    tasks = [asyncio.create_task(f()) for f in (broadcast_loop, housekeeping, predict_loop)]
    yield
    for t in tasks:
        t.cancel()
    if S.session:
        await S.session.rec.close()
        jsave(S.session.dir / "meta.json", S.session.meta(final=True))
    transport.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def authed(conn):
    return (hmac.compare_digest(conn.cookies.get("wisense", ""), COOKIE)
            or hmac.compare_digest(conn.headers.get("x-token", ""), CFG["token"]))


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path != "/api/login" and not authed(request):
        return JSONResponse({"detail": "login required"}, status_code=401)
    return await call_next(request)


# ---- spoken coach voice: MP3 made on the server (free Microsoft Edge voices via edge-tts), cached on disk.
# Browser speechSynthesis is silent in some browsers (Opera), an <audio> element plays everywhere.
TTS_DIR = DATA / "tts"
TTS_VOICE = "en-US-AndrewNeural"
_tts_locks = {}
_tts_sem = asyncio.Semaphore(4)


async def tts_file(text):
    text = " ".join(str(text).split())[:400]
    f = TTS_DIR / (hashlib.sha1((TTS_VOICE + "|" + text).encode()).hexdigest() + ".mp3")
    async with _tts_locks.setdefault(f.name, asyncio.Lock()):
        if not f.exists():
            import edge_tts     # only needed the first time a sentence is spoken
            TTS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            async with _tts_sem:
                await asyncio.wait_for(edge_tts.Communicate(text, TTS_VOICE, rate="-5%").save(str(tmp)), 20)
            tmp.replace(f)
    _tts_locks.pop(f.name, None)
    return f


def tts_phrases(protocol):
    """Everything voice.js will say during this protocol, so it can be made before it is needed."""
    out = ["Voice is on.", "Paused. Press resume when you are ready.", "All done. Thank you.", "1", "2", "3"]
    steps = protocol_steps(protocol)
    for i, st in enumerate(steps):
        out += [st["say"], "Next. " + st["say"], "Start. " + st["say"]]
        if i + 1 < len(steps):
            out.append("8 seconds left. Next: " + steps[i + 1]["say"])
        for n in range(10, int(st["secs"]) + 1, 10):
            sec = f"{n // 60} minute{'s' if n > 60 else ''}" if n >= 60 and n % 60 == 0 else f"{n} seconds"
            out.append(f"{sec} left." + (" " + st["say"] if n % 20 == 0 else ""))
    for n in range(4, 61):
        out += [f"{n} seconds left.", f"Starting in {n} seconds.", f"Get ready. Starting in {n} seconds."]
    return list(dict.fromkeys(out))


async def tts_warm(protocol):
    await asyncio.gather(*(tts_file(t) for t in tts_phrases(protocol)), return_exceptions=True)


@app.get("/api/tts")
async def tts(t: str):
    try:
        f = await tts_file(t)
    except Exception as e:
        raise HTTPException(502, f"voice failed: {e}")
    return FileResponse(f, media_type="audio/mpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.post("/api/tts/warm")
async def tts_warm_api(body: dict):
    asyncio.create_task(tts_warm(body.get("protocol") or "classroom"))
    return {"ok": True}


@app.post("/api/login")
async def login(body: dict):
    await asyncio.sleep(0.4)
    if not hmac.compare_digest(str(body.get("password", "")), CFG["password"]):
        raise HTTPException(401, "Wrong password")
    r = JSONResponse({"ok": True})
    r.set_cookie("wisense", COOKIE, max_age=180 * 86400, httponly=True, secure=True, samesite="lax")
    return r


@app.get("/api/info")
async def info():
    return {"protocols": protocol_summary(), "rooms": S.rooms}


# ---- devices
@app.post("/api/devices/claim")
async def claim(body: dict):
    """Called by the provisioning tool: returns the id for this MAC (a new one the first time)."""
    mac = str(body["mac"]).lower()
    kind = int(body["kind"])
    for d in S.devices.values():
        if d["mac"] == mac:
            d["kind"] = kind
            S.save_devices()
            return d
    lo, hi = (101, 120) if kind & 2 else (1, 99)
    dev_id = next(i for i in range(lo, hi + 1) if i not in S.devices)
    d = {"id": dev_id, "kind": kind, "mac": mac, "name": f"R{dev_id - 100}" if kind & 2 else f"N{dev_id}",
         "antenna": body.get("antenna", ""), "goal": body.get("goal", ""), "place": "",
         "created": time.time()}
    S.devices[dev_id] = d
    S.save_devices()
    return d


@app.post("/api/devices/{dev_id}")
async def device_update(dev_id: int, body: dict):
    d = S.devices.get(dev_id)
    if not d:
        raise HTTPException(404)
    for k in ("goal", "place", "antenna"):
        if k in body:
            d[k] = str(body[k])[:200]
    rt = S.rt.get(dev_id)
    if rt and (body.get("identify") or body.get("reboot")):
        rt.identify_s = 10 if body.get("identify") else 0
        rt.reboot = 1 if body.get("reboot") else 0
        rt.cfg_seq += 1
        if rt.addr and S.udp:
            send_config(rt)

        def clear():        # later HELLO replies must not blink or reboot the box again
            rt.identify_s = rt.reboot = 0
        asyncio.get_running_loop().call_later(6, clear)
    S.save_devices()
    return d


@app.delete("/api/devices/{dev_id}")
async def device_delete(dev_id: int):
    S.devices.pop(dev_id, None)
    S.rt.pop(dev_id, None)
    for k in [k for k in S.links if dev_id in k]:
        del S.links[k]
    S.save_devices()
    return {"ok": True}


@app.post("/api/settings")
async def settings(body: dict):
    for k in ("rate_hz", "csi_on"):
        if k in body:
            S.settings[k] = max(0, min(100, int(body[k])))
    if "lock_bssid" in body:
        S.settings["lock_bssid"] = str(body["lock_bssid"])
    if "active_room" in body:
        set_active_room(body["active_room"])
    S.save_settings()
    return S.settings


@app.post("/api/baseline")
async def baseline():
    """Empty-room calibration: the last 20 s of CSI become the reference for 'nobody here'."""
    room, p = S.room(), S.predictor
    if not room or not p:
        raise HTTPException(409, "Needs an active room and a trained model")
    b = await asyncio.to_thread(p.baseline_from_buffer, time.time(), 20.0)
    p.set_baseline(b)
    jsave(DATA / "baselines" / f"{room['id']}.json", b)
    return {"ok": True, "links": p.baseline_links}


# ---- rooms
@app.post("/api/rooms")
async def room_save(body: dict):
    rid = body.get("id") or "r" + secrets.token_hex(3)
    room = {"id": rid, "name": str(body.get("name") or "Room")[:60],
            "width_m": float(body.get("width_m") or 3), "depth_m": float(body.get("depth_m") or 4),
            "nodes": body.get("nodes") or {}, "radar": body.get("radar"), "camera": body.get("camera"),
            "door": body.get("door"), "notes": str(body.get("notes") or "")[:500], "updated": time.time()}
    S.rooms[rid] = room
    jsave(DATA / "rooms.json", S.rooms)
    if not S.settings.get("active_room"):
        set_active_room(rid)
    elif S.settings["active_room"] == rid:
        load_predictor()        # node positions may have moved
    return room


@app.delete("/api/rooms/{rid}")
async def room_delete(rid: str):
    S.rooms.pop(rid, None)
    jsave(DATA / "rooms.json", S.rooms)
    if S.settings.get("active_room") == rid:
        set_active_room(next(iter(S.rooms), None))
    return {"ok": True}


# ---- sessions
@app.get("/api/sessions")
async def sessions():
    return await asyncio.to_thread(list_sessions)


@app.post("/api/sessions/start")
async def session_start(body: dict):
    if S.session:
        raise HTTPException(409, "A session is already running")
    room = S.rooms.get(body.get("room_id") or S.settings.get("active_room") or "")
    if not room:
        raise HTTPException(400, "Set up a room first")
    protocol = body.get("protocol", "new_room")
    if protocol not in PROTOCOLS:
        raise HTTPException(400, "Unknown protocol")
    kind = "test" if body.get("kind") == "test" else "collect"
    set_active_room(room["id"])
    sess = Session(room, kind, protocol)
    jsave(sess.dir / "meta.json", sess.meta())
    S.session = sess
    asyncio.create_task(tts_warm(protocol))
    sess.task = asyncio.create_task(run_session(sess))
    return sess.view()


@app.post("/api/sessions/control")
async def session_control(body: dict):
    sess = S.session
    if not sess:
        raise HTTPException(409, "No session is running")
    action = body.get("action")
    if action not in ("pause", "resume", "skip", "redo", "stop"):
        raise HTTPException(400, "Unknown action")
    sess.paused = action == "pause"     # every other action also resumes
    if action in ("skip", "redo", "stop"):
        sess.cmd = action               # picked up by Session.wait()
    return {"ok": True}


@app.delete("/api/sessions/{sid}")
async def session_delete(sid: str):
    if S.session and S.session.id == sid:
        raise HTTPException(409, "This session is running")
    d = DATA / "sessions" / Path(sid).name
    if d.is_dir():
        await asyncio.to_thread(shutil.rmtree, d)
    return {"ok": True}


# ---- models
@app.get("/api/models")
async def models():
    return await asyncio.to_thread(list_models)


@app.post("/api/train")
async def train(body: dict):
    ids = body.get("sessions") or [m["session_id"] for m in list_sessions()
                                   if m["kind"] == "collect" and m.get("steps_done")]
    return {"model_id": start_training(ids, body.get("epochs"))}


@app.post("/api/models/{mid}/activate")
async def model_activate(mid: str):
    if mid != "none" and not (DATA / "models" / Path(mid).name / "model.onnx").exists():
        raise HTTPException(404, "This model has no model.onnx")
    S.settings["active_model"] = None if mid == "none" else mid
    S.save_settings()
    load_predictor()
    return {"ok": S.model_err is None, "error": S.model_err}


@app.get("/api/models/{mid}/log")
async def model_log(mid: str):
    d = DATA / "models" / Path(mid).name
    text = ""
    for name in ("launch.log", "train_log.txt"):
        if (d / name).exists():
            text += f"--- {name} ---\n" + (d / name).read_text(errors="replace")[-6000:] + "\n"
    return {"log": text}


# ---- websockets
@app.websocket("/ws")
async def ws_dash(ws: WebSocket):
    if not authed(ws):
        await ws.close(code=4401)
        return
    await ws.accept()
    S.clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        S.clients.discard(ws)


@app.websocket("/ws/cam")
async def ws_cam(ws: WebSocket):
    """The camera phone: pose keypoints (about 10 per second) and small preview pictures."""
    if not authed(ws):
        await ws.close(code=4401)
        return
    await ws.accept()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            now = time.time()
            if msg.get("bytes") is not None:
                on_video(msg["bytes"], now)
                continue
            m = json.loads(msg.get("text") or "{}")
            if m.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong", "t0": m.get("t0"), "ts": now * 1000}))
            elif m.get("type") == "pose":
                t = float(m.get("t", 0)) / 1000
                if abs(t - now) > 2:
                    t = now
                people = m.get("people") or []
                aspect = float(m.get("aspect") or 0.75)
                S.pose.add(t, people, aspect)
                S.cam.update(last=now, people=people[:3], aspect=aspect)
                if S.session:
                    n, act = S.pose.current(t)
                    S.session.rec.cam({"t": round(t, 3), "n": len(people), "activity": act,
                                       "kp": [p.get("kp") for p in people[:3]]})
    except (WebSocketDisconnect, json.JSONDecodeError, RuntimeError):
        pass


def on_video(data, now):
    """One live video frame from the camera phone: [u32 header length][JSON header][JPEG]. Relayed unchanged
    to the dashboards (they draw the skeleton from the same header, so picture and skeleton always match)."""
    if len(data) < 8 or len(data) > 600_000:
        return
    hl = int.from_bytes(data[:4], "little")
    if hl > 20_000 or 4 + hl >= len(data):
        return
    S.cam["thumb_t"] = S.cam["last"] = now
    fan(bytes(data))
    if S.session:     # every frame goes into the recording (name = hub time), for labels and videos later
        (S.session.dir / "thumbs" / f"{now:.3f}.jpg").write_bytes(data[4 + hl:])


@app.get("/cam")
async def cam_page():
    return FileResponse(WEB / "cam.html")


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
