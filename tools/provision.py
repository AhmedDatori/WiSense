#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = ["pyserial", "requests"]
# ///
"""Set up one WiSense ESP32 that is plugged into this laptop over USB.

    uv run provision.py node            a mesh CSI node
    uv run provision.py radar           a node with the LD2450 radar wired to it

What it does: flash the firmware, read the board's MAC address, ask the hub for an id and
a name, write the WiFi and hub settings into the board, then wait until the board has joined
the WiFi and the hub answers it. At the end it prints the name to write on the box.

Settings come from ../secrets.json (hub_url, hub_host, udp_port, token, wifi_ssid, wifi_pass).
The WiFi password and the token are never printed.
"""
from __future__ import annotations

import argparse
import glob
import grp
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests
import serial
from serial.tools import list_ports

HERE = Path(__file__).resolve().parent
FIRMWARE_DIR = HERE.parent / "firmware"
SECRETS_PATH = HERE.parent / "secrets.json"
BAUD = 115200
KINDS = {"node": 1, "radar": 3}  # radar devices are also mesh nodes
REQUIRED_KEYS = ("hub_url", "hub_host", "udp_port", "token", "wifi_ssid", "wifi_pass")

# The lines the firmware prints (firmware/src/main.cpp, printBanner and the STAT line).
BANNER_RE = re.compile(
    r"WISENSE fw=(?P<fw>\d+) mac=(?P<mac>(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2})"
    r" id=(?P<id>\d+) kind=(?P<kind>\d+) cfg=(?P<cfg>[01])"
)
STAT_RE = re.compile(
    r"STAT wifi=(?P<wifi>\d) rssi=(?P<rssi>-?\d+) ch=(?P<ch>\d+) ip=(?P<ip>\d+\.\d+\.\d+\.\d+)"
    r" hub=(?P<hub>\d) tx=(?P<tx>\d+) csi=(?P<csi>\d+) radar=(?P<radar>\d+)"
)


class Fail(Exception):
    """A problem the user can do something about. The text is shown as it is."""


def say(msg: str = "") -> None:
    print(msg, flush=True)


def step(n: int, msg: str) -> None:
    say()
    say(f"[{n}/6] {msg}")


def parse_line(regex: re.Pattern, line: str) -> dict | None:
    """The named fields of a banner or STAT line (numbers as int), or None if the line does not match."""
    m = regex.search(line)
    if m is None:
        return None
    return {key: int(value) if value.lstrip("-").isdigit() else value for key, value in m.groupdict().items()}


# ---------------------------------------------------------------- settings


def load_secrets() -> dict:
    if not SECRETS_PATH.exists():
        raise Fail(
            f"Settings file not found: {SECRETS_PATH}\n"
            f"It must be a JSON file with the keys {', '.join(REQUIRED_KEYS)}."
        )
    try:
        data = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Fail(f"Could not read {SECRETS_PATH}: {type(e).__name__}. Check that it is valid JSON.")
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise Fail(f"{SECRETS_PATH} is missing: {', '.join(missing)}")

    s = {
        "hub_url": str(data["hub_url"]).strip().rstrip("/"),
        "hub_host": str(data["hub_host"]).strip(),
        "token": str(data["token"]).strip(),
        "wifi_ssid": str(data["wifi_ssid"]),
        "wifi_pass": str(data["wifi_pass"]),
    }
    try:
        s["udp_port"] = int(data["udp_port"])
    except (TypeError, ValueError):
        raise Fail("udp_port in secrets.json must be a number (normally 47800).")

    # The firmware checks the same limits, but checking here stops before flashing and claiming an id.
    if not 1 <= s["udp_port"] <= 65535:
        raise Fail("udp_port in secrets.json must be between 1 and 65535.")
    if not re.fullmatch(r"[0-9A-Fa-f]{16}", s["token"]):
        raise Fail("token in secrets.json must be exactly 16 hex characters (0-9, a-f).")
    if not s["hub_url"].startswith(("http://", "https://")):
        raise Fail("hub_url in secrets.json must start with http:// or https://")
    if not 1 <= len(s["hub_host"].encode()) <= 63:
        raise Fail("hub_host in secrets.json must be 1 to 63 characters (a name or an IP address).")
    if not 1 <= len(s["wifi_ssid"].encode()) <= 32:
        raise Fail("wifi_ssid in secrets.json must be 1 to 32 bytes long.")
    if len(s["wifi_pass"].encode()) > 64:
        raise Fail("wifi_pass in secrets.json is longer than 64 bytes; WiFi does not allow that.")
    if "\x00" in s["wifi_ssid"] + s["wifi_pass"] + s["hub_host"]:
        raise Fail("secrets.json contains a zero byte in a text value.")
    return s


# ---------------------------------------------------------------- serial port


def find_port(wanted: str | None) -> str:
    if wanted:
        if not os.path.exists(wanted):
            raise Fail(
                f"Port {wanted} does not exist.\n"
                "Check: is the board plugged in? Run  ls /dev/ttyUSB* /dev/ttyACM*  to see the ports."
            )
        return wanted
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    if not ports:
        raise Fail(
            "No ESP32 found (no /dev/ttyUSB* or /dev/ttyACM*).\n"
            "Check:\n"
            "  - the board is plugged in and its power LED is on\n"
            "  - the USB cable is a data cable (many cheap cables only charge)\n"
            "  - try another USB port, then run this again"
        )
    if len(ports) > 1:
        descriptions = {p.device: p.description for p in list_ports.comports()}
        listing = "\n".join(f"  {dev}    {descriptions.get(dev, '')}" for dev in ports)
        raise Fail(
            f"More than one serial device is plugged in:\n{listing}\n"
            f"Unplug the others, or say which one:  --port {ports[0]}"
        )
    return ports[0]


def check_access(port: str) -> None:
    if os.access(port, os.R_OK | os.W_OK):
        return
    try:
        group = grp.getgrgid(os.stat(port).st_gid).gr_name
    except (KeyError, OSError):
        group = "uucp"
    user = os.environ.get("USER", "$USER")
    raise Fail(
        f"No permission to use {port}.\n"
        f"Fix (once):   sudo usermod -aG {group} {user}\n"
        "then log out and log in again (or reboot), and run this again.\n"
        f"Quick fix for now only:   sudo chmod a+rw {port}"
    )


def open_serial(port: str) -> serial.Serial:
    ser = serial.Serial(baudrate=BAUD, timeout=0.1, write_timeout=3)  # no port given: not opened yet
    ser.port = port
    # DTR and RTS drive the board's EN (reset) and IO0 (bootloader) pins. Both released = run.
    # Setting them before open() makes pyserial apply them right when the port opens.
    ser.dtr = False
    ser.rts = False
    try:
        ser.open()
    except serial.SerialException as e:
        text = str(e)
        if "busy" in text.lower() or "Errno 16" in text:
            raise Fail(
                f"{port} is in use by another program. "
                "Close any serial monitor (pio device monitor, Arduino IDE) and try again."
            )
        raise Fail(f"Could not open {port}: {text}\nUnplug the board, plug it in again, and retry.")
    return ser


def reset_board(ser: serial.Serial) -> None:
    """Pulse EN low with IO0 released: a normal restart into the firmware."""
    try:
        ser.dtr = False
        ser.rts = True
        time.sleep(0.12)
        ser.rts = False
        time.sleep(0.05)
        ser.reset_input_buffer()
    except (serial.SerialException, OSError):
        pass  # some adapters have no control lines; INFO is used instead


class Lines:
    """Reads the serial port and yields complete text lines."""

    def __init__(self, ser: serial.Serial):
        self.ser = ser
        self.buf = b""

    def read(self, timeout: float) -> list[str]:
        """Wait up to `timeout` seconds; return the lines that arrived (maybe none)."""
        end = time.monotonic() + timeout
        out: list[str] = []
        while True:
            try:
                chunk = self.ser.read(256)
            except (serial.SerialException, OSError):
                raise Fail(
                    "The serial connection was lost. Was the board unplugged? Plug it in and run this again."
                )
            if chunk:
                self.buf += chunk
                while b"\n" in self.buf:
                    raw, self.buf = self.buf.split(b"\n", 1)
                    out.append(raw.decode("utf-8", "replace").strip("\r \t"))
                if len(self.buf) > 4096:  # garbage without line ends
                    self.buf = self.buf[-512:]
            if out or time.monotonic() >= end:
                return out


def send_line(ser: serial.Serial, text: str) -> None:
    try:
        # the leading newline ends any half line the board may have collected
        ser.write(b"\n" + text.encode("utf-8") + b"\n")
        ser.flush()
    except (serial.SerialException, OSError):
        raise Fail("Could not send to the board. Was it unplugged? Plug it in and run this again.")


def wait_banner(ser: serial.Serial, lines: Lines, timeout: float, want_cfg: int | None = None) -> dict | None:
    """Wait for the 'WISENSE ...' line. Sends INFO now and then in case the boot line was missed."""
    end = time.monotonic() + timeout
    next_info = time.monotonic() + 1.5
    while time.monotonic() < end:
        for line in lines.read(0.3):
            info = parse_line(BANNER_RE, line)
            if info and (want_cfg is None or info["cfg"] == want_cfg):
                return info
        if time.monotonic() >= next_info:
            send_line(ser, "INFO")
            next_info = time.monotonic() + 1.5
    return None


# ---------------------------------------------------------------- flashing


def find_pio() -> str:
    for cand in (
        shutil.which("pio"),
        str(Path.home() / ".local/bin/pio"),
        str(Path.home() / ".platformio/penv/bin/pio"),
    ):
        if cand and os.path.exists(cand):
            return cand
    raise Fail("PlatformIO (the 'pio' command) was not found. Install it, or flash by hand and use --no-flash.")


def flash(port: str) -> None:
    if not (FIRMWARE_DIR / "platformio.ini").exists():
        raise Fail(f"Firmware project not found at {FIRMWARE_DIR}")
    pio = find_pio()
    # Up to 3 tries: on these boards the first connection after plugging in often fails at
    # 'Running stub flasher', and the next try works.
    for attempt in range(1, 4):
        say("      (the first time this takes a minute or two; later about 20 seconds)")
        output = run_pio(pio, port)
        if output is None:
            return
        if attempt < 3:
            say(f"      the board did not answer the flasher, trying again ({attempt + 1}/3) ...")
            time.sleep(2)

    text = "\n".join(output)
    hints = []
    no_answer = ("Failed to connect", "No serial data received", "Timed out waiting for packet header")
    if any(s in text for s in no_answer):
        hints.append(
            "The board did not enter flashing mode. Hold the BOOT button on the board, run this again, "
            "and let go when you see it writing."
        )
    if "busy" in text.lower() or "could not open port" in text.lower():
        hints.append("The port may be in use. Close any serial monitor, unplug and replug the board.")
    if "error:" in text and "Compiling" in text:
        hints.append("The firmware did not compile. That is a code problem, not a problem with your board.")
    if not hints:
        hints.append(
            "Check the cable (it must be a data cable), try another USB port, "
            "and try holding the BOOT button while it connects."
        )
    tail = "\n".join("      | " + line.split("\r")[-1] for line in output[-25:] if line.strip())
    raise Fail(
        "Flashing failed. Last lines from PlatformIO:\n" + tail + "\n\n"
        "What to try:\n  - " + "\n  - ".join(hints)
    )


def run_pio(pio: str, port: str) -> list[str] | None:
    """Run 'pio run -t upload' and show its progress. Returns None on success, else all its output lines."""
    cmd = [pio, "run", "-t", "upload", "--upload-port", port]
    try:
        proc = subprocess.Popen(
            cmd, cwd=FIRMWARE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
    except OSError as e:
        raise Fail(f"Could not start PlatformIO: {e}")
    phases = {  # first line that contains the key -> message shown once
        "Compiling": "building the firmware ...",
        "Connecting": "connecting to the board ...",
        "Writing at": "writing to the board ...",
        "Hash of data verified": "checking what was written ...",
    }
    output: list[str] = []
    for raw in proc.stdout:
        output.append(raw.rstrip("\n"))
        for key, message in list(phases.items()):
            if key in raw:
                say("      " + message)
                del phases[key]
    proc.wait()
    return None if proc.returncode == 0 else output


# ---------------------------------------------------------------- hub


def claim(s: dict, mac: str, kind: int, antenna: str, goal: str) -> tuple[int, str]:
    url = s["hub_url"] + "/api/devices/claim"
    body = {"mac": mac, "kind": kind, "antenna": antenna, "goal": goal}
    try:
        r = requests.post(url, json=body, headers={"X-Token": s["token"]}, timeout=15)
    except requests.exceptions.SSLError:  # must come before ConnectionError, its parent class
        raise Fail(
            f"The hub at {s['hub_url']} has a certificate problem (HTTPS). "
            "Check hub_url in secrets.json and the date/time on this laptop."
        )
    except requests.exceptions.ConnectionError:
        raise Fail(
            f"Could not reach the hub at {s['hub_url']}.\n"
            "Check:\n"
            "  - this laptop has internet\n"
            "  - the hub program is running on the server\n"
            "  - hub_url in secrets.json is right (open it in a browser)"
        )
    except requests.exceptions.Timeout:
        raise Fail(f"The hub at {s['hub_url']} did not answer within 15 seconds. Is the hub program running?")
    except requests.exceptions.RequestException as e:
        raise Fail(f"Request to the hub failed: {type(e).__name__}")
    if r.status_code in (401, 403):
        raise Fail("The hub refused the token. The token in secrets.json is not the one the hub uses.")
    if r.status_code == 404:
        raise Fail(
            f"The hub at {s['hub_url']} has no /api/devices/claim. Is hub_url right, and is the hub up to date?"
        )
    if r.status_code != 200:
        detail = re.sub(r"\s+", " ", r.text or "")[:200]
        raise Fail(f"The hub answered with error {r.status_code}: {detail}")
    try:
        data = r.json()
        dev_id = int(data["id"])
        name = str(data["name"])
    except (ValueError, KeyError, TypeError):
        raise Fail(
            "The hub answered, but not with an id and a name. The hub and this script may be different versions."
        )
    if not 1 <= dev_id <= 255:
        raise Fail(f"The hub gave id {dev_id}, which is not a valid device id (1..255).")
    return dev_id, name


# ---------------------------------------------------------------- board configuration


def cfg_line(s: dict, dev_id: int, kind: int) -> str:
    fields = {
        "ssid": s["wifi_ssid"],
        "pass": s["wifi_pass"],
        "host": s["hub_host"],
        "port": str(s["udp_port"]),
        "token": s["token"].lower(),
        "id": str(dev_id),
        "kind": str(kind),
    }
    # percent-encode everything except letters, digits and _ . - ~  (so spaces, ; and = are safe)
    return "CFG " + ";".join(f"{key}={quote(value, safe='')}" for key, value in fields.items())


def write_config(ser: serial.Serial, lines: Lines, s: dict, dev_id: int, kind: int) -> None:
    line = cfg_line(s, dev_id, kind)
    for _ in range(3):
        send_line(ser, line)
        end = time.monotonic() + 4
        while time.monotonic() < end:
            for got in lines.read(0.3):
                if "CFG OK" in got:
                    return
                if "CFG ERR" in got:
                    reason = got.split("CFG ERR", 1)[1].strip()
                    raise Fail(
                        f"The board refused the settings: {reason}\n"
                        "Check wifi_ssid, wifi_pass, hub_host and token in secrets.json."
                    )
    raise Fail(
        "The board did not confirm the settings (no 'CFG OK').\n"
        "Unplug it, plug it in again and run this again. If it keeps happening, run without --no-flash."
    )


def wait_online(lines: Lines, s: dict, timeout: float = 60) -> dict:
    """Wait for a STAT line with wifi=1 and hub=1. Prints progress."""
    start = time.monotonic()
    wifi = hub = False
    last: dict | None = None
    next_note = 10.0
    say(f"      waiting for the board to join WiFi \"{s['wifi_ssid']}\" ...")
    while time.monotonic() - start < timeout:
        for line in lines.read(0.5):
            stat = parse_line(STAT_RE, line)
            if stat is None:
                continue
            last = stat
            t = int(time.monotonic() - start)
            if stat["wifi"] and not wifi:
                wifi = True
                say(f"      [{t:2d} s] WiFi joined: address {stat['ip']}, channel {stat['ch']}, "
                    f"signal {stat['rssi']} dBm")
                say("      waiting for the hub to answer the board ...")
            elif not stat["wifi"] and wifi:
                wifi = False
                say(f"      [{t:2d} s] WiFi connection dropped, waiting for it to come back ...")
            if stat["hub"] and not hub:
                hub = True
                say(f"      [{t:2d} s] hub is answering")
            if stat["wifi"] and stat["hub"]:
                return stat
        elapsed = time.monotonic() - start
        if elapsed >= next_note:
            what = "still waiting for the hub" if wifi else "still waiting for WiFi"
            say(f"      [{int(elapsed):2d} s] {what} ...")
            next_note += 10

    if last is None:
        raise Fail(
            "The board is not reporting its status (no STAT lines).\n"
            "Unplug it, plug it in again and run:  uv run provision.py <node|radar> --no-flash"
        )
    if not wifi:
        raise Fail(
            f"The board did not join the WiFi \"{s['wifi_ssid']}\" within {int(timeout)} seconds.\n"
            "Check:\n"
            "  - wifi_ssid and wifi_pass in secrets.json are exactly right (capital letters and spaces count)\n"
            "  - the router has 2.4 GHz switched on (the ESP32 cannot use 5 GHz)\n"
            "  - the board is close enough to the router, and its antenna is attached"
            " if it has a socket for one\n"
            "The settings are stored on the board; after fixing the cause run this again with --no-flash."
        )
    raise Fail(
        f"The board is on WiFi ({last['ip']}) but the hub does not answer it.\n"
        "Check:\n"
        f"  - the hub program is running and listens on UDP port {s['udp_port']}\n"
        f"  - the server's firewall allows UDP port {s['udp_port']} from the internet\n"
        f"  - hub_host in secrets.json ({s['hub_host']}) is the server's address\n"
        "  - the token in secrets.json is the one the hub uses\n"
        "The board keeps trying by itself: its on-board LED blinks slowly now and stays on once the hub answers."
    )


# ---------------------------------------------------------------- main


def ask_antenna() -> str:
    no_answer = Fail("Say which antenna this board has:  --antenna external   or   --antenna pcb")
    if not sys.stdin.isatty():
        raise no_answer
    say("Which antenna does this board have?")
    say("  1) external  - a small socket on the module with an antenna cable (ESP32-WROOM-32U)")
    say("  2) pcb       - a zig-zag line printed on the module itself (ESP32-WROOM-32)")
    while True:
        try:
            answer = input("Type 1 or 2 and press Enter: ").strip().lower()
        except EOFError:
            raise no_answer
        if answer in ("1", "e", "external"):
            return "external"
        if answer in ("2", "p", "pcb"):
            return "pcb"


def big(text_lines: list[str]) -> None:
    """Print the lines inside a large frame of # characters."""
    width = max(len(line) for line in text_lines) + 6
    empty_row = "#" + " " * (width - 2) + "#"
    say()
    say("#" * width)
    say(empty_row)
    for line in text_lines:
        say("#  " + line.ljust(width - 6) + "  #")
    say(empty_row)
    say("#" * width)
    say()


def run(args: argparse.Namespace) -> None:
    kind = KINDS[args.kind]
    s = load_secrets()
    antenna = args.antenna or ask_antenna()

    step(1, "Looking for the ESP32")
    port = find_port(args.port)
    check_access(port)
    say(f"      found {port}")

    if args.no_flash:
        step(2, "Flashing skipped (--no-flash)")
    else:
        step(2, "Flashing the firmware")
        flash(port)
        say("      firmware written")
        time.sleep(0.8)

    step(3, "Reading the board's address")
    ser = open_serial(port)
    try:
        lines = Lines(ser)
        reset_board(ser)
        info = wait_banner(ser, lines, 10)
        if not info:
            raise Fail(
                "The board does not answer like a WiSense device.\n"
                + ("Run this again without --no-flash so the firmware gets written.\n" if args.no_flash else "")
                + "Also try: unplug the board, plug it in again, run this again. "
                "If the board has an EN/RST button, press it once."
            )
        mac = info["mac"].lower()
        was = f"was already set up as id {info['id']}" if info["cfg"] else "not set up yet"
        say(f"      MAC {mac}, firmware version {info['fw']}, {was}")

        step(4, "Registering it with the hub")
        dev_id, name = claim(s, mac, kind, antenna, args.goal)
        say(f"      the hub named it {name} (id {dev_id})")

        step(5, "Writing WiFi and hub settings to the board")
        write_config(ser, lines, s, dev_id, kind)
        say("      stored, the board is restarting")
        after = wait_banner(ser, lines, 12, want_cfg=1)
        if not after:
            raise Fail(
                "The board did not come back after storing the settings. "
                "Unplug it, plug it in again and run this again with --no-flash."
            )
        if after["id"] != dev_id or after["kind"] != kind:
            raise Fail(
                f"The board reports id {after['id']} / kind {after['kind']} "
                f"but should be id {dev_id} / kind {kind}. Run this again."
            )

        step(6, "Checking that it comes online")
        st = wait_online(lines, s)
    finally:
        try:
            ser.close()
        except Exception:
            pass

    next_steps = [
        f"WRITE ON THIS BOX:   {name}",
        "",
        f"It is online (WiFi signal {st['rssi']} dBm, channel {st['ch']}).",
        "Its on-board LED is now on without blinking.",
        "",
        "Next:",
        "  1. Write the name on the box with a marker.",
        "  2. Unplug it from the laptop.",
    ]
    if args.kind == "radar":
        if st["radar"] == 0:
            next_steps.insert(4, "NOTE: no radar data seen yet. Is the radar connected?")
        next_steps += [
            "  3. Check the radar wires: radar TX -> GPIO16, radar RX -> GPIO17, 5V, GND.",
            "  4. Power it from a USB charger where the radar should look at the room.",
            "  5. Place it on the room map in the dashboard:",
        ]
    else:
        next_steps += [
            "  3. Power it from a USB charger at its place in the room.",
            "  4. Place it on the room map in the dashboard:",
        ]
    next_steps.append(f"     {s['hub_url']}")
    big(next_steps)


def main() -> int:
    ap = argparse.ArgumentParser(description="Flash and set up one WiSense ESP32 plugged in over USB.")
    ap.add_argument("kind", choices=sorted(KINDS),
                    help="node = mesh CSI node, radar = node with the LD2450 radar")
    ap.add_argument("--port",
                    help="serial port, for example /dev/ttyUSB0 (needed only if several are plugged in)")
    ap.add_argument("--no-flash", action="store_true",
                    help="do not write the firmware, only set the board up")
    ap.add_argument("--antenna", choices=["external", "pcb"],
                    help="which antenna the board has (asked if not given)")
    ap.add_argument("--goal", default="",
                    help='a note for the hub, for example --goal "corner near the window"')
    args = ap.parse_args()
    try:
        run(args)
    except Fail as e:
        say()
        say("=" * 64)
        say("  STOPPED - this needs your attention")
        say("=" * 64)
        say(str(e))
        say()
        return 1
    except KeyboardInterrupt:
        say("\nStopped by you (Ctrl+C). Nothing is broken; run it again when ready.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
