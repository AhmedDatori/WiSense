"""The voice coach: guided recording scripts. Each step is a spoken sentence, how long to record, and the
label it gives. The coach's steps are the activity labels of the recordings.

activity is one of wisense.config.ACTIVITIES ("empty", "still", "walk", "sit", "sit_stand", "wave", "jump",
"lie") or None for a free recording (no label). count = people in the room.
prep = seconds to get ready before recording starts (the sentence is spoken at the start of prep).
"""
import collections
import math
import statistics


def _s(step, say, secs, activity, count=1, prep=8):
    return {"step": step, "say": say, "secs": secs, "activity": activity, "count": count, "prep": prep}


NEW_ROOM = [
    _s("empty_1", "Leave the room and close the door. The room must stay empty.", 60, "empty", 0, 15),
    _s("still_center", "Come in, and stand still in the middle of the room.", 30, "still", 1, 12),
    _s("walk_slow", "Walk slowly around the whole room. Visit every corner.", 90, "walk"),
    _s("walk_normal", "Walk at normal speed in random directions. Use the whole room.", 90, "walk"),
    _s("still_corner_1", "Stand still near the first corner.", 20, "still"),
    _s("still_corner_2", "Stand still near the second corner.", 20, "still"),
    _s("still_corner_3", "Stand still near the third corner.", 20, "still"),
    _s("still_corner_4", "Stand still near the fourth corner.", 20, "still"),
    _s("sit", "Sit down on a chair or on the bed, and stay seated.", 40, "sit", 1, 10),
    _s("sit_stand", "Sit down and stand up, again and again, slowly.", 40, "sit_stand"),
    _s("wave", "Stand in the middle and wave both hands.", 30, "wave"),
    _s("jump", "Jump in place.", 20, "jump"),
    _s("lie", "Lie down on the bed or on the floor, and stay still.", 40, "lie", 1, 12),
    _s("walk_fast", "Walk around the room quickly.", 45, "walk"),
    _s("empty_2", "Leave the room again and close the door. Keep it empty.", 45, "empty", 0, 15),
]

QUICK = [
    _s("empty_1", "Leave the room and close the door. Keep it empty.", 30, "empty", 0, 12),
    _s("walk", "Come in and walk around the whole room.", 60, "walk", 1, 10),
    _s("still", "Stand still anywhere you like.", 20, "still"),
    _s("sit", "Sit down and stay seated.", 20, "sit"),
    _s("wave", "Stand up and wave both hands.", 15, "wave"),
    _s("jump", "Jump in place.", 10, "jump"),
    _s("empty_2", "Leave the room and close the door.", 20, "empty", 0, 12),
]

# Classroom (Room A): two boxes behind the left wall, two behind the right one. Only the centre square counts.
CLASSROOM = [
    _s("empty_1", "Leave the classroom and close the door. Stay outside until you hear the next instruction.",
       60, "empty", 0, 20),
    _s("still_center", "Come in, and stand still in the middle of the square.", 30, "still", 1, 15),
    _s("still_n1", "Stand still inside the square, at the corner closest to box one.", 20, "still"),
    _s("still_n2", "Stand still inside the square, at the corner closest to box two.", 20, "still"),
    _s("still_n4", "Stand still inside the square, at the corner closest to box four.", 20, "still"),
    _s("still_n3", "Stand still inside the square, at the corner closest to box three.", 20, "still"),
    _s("walk_slow", "Walk slowly around the whole square, between the chairs. Stay inside the square.",
       60, "walk"),
    _s("walk_across", "Walk back and forth between wall one and wall two, across the square.", 45, "walk"),
    _s("walk_normal", "Walk at normal speed in random directions inside the square.", 60, "walk"),
    _s("sit", "Sit on a chair in the middle of the square, and stay seated.", 40, "sit", 1, 10),
    _s("sit_stand", "Stand up and sit down, again and again, slowly.", 30, "sit_stand"),
    _s("wave", "Stand in the middle of the square and wave both hands.", 20, "wave"),
    _s("jump", "Jump in place.", 15, "jump"),
    _s("walk_fast", "Walk quickly around the square.", 30, "walk"),
    _s("empty_2", "Leave the classroom again and close the door. Keep it empty.", 60, "empty", 0, 20),
]

FREE = [_s("free", "Free recording. Do anything you like. Press stop when you are done.",
           1800, None, None, 3)]

PROTOCOLS = {
    "classroom": {"name": "Classroom", "steps": CLASSROOM,
                  "about": "Centre square of the classroom, boxes behind the side walls. About 11 minutes."},
    "new_room": {"name": "New room (full)", "steps": NEW_ROOM,
                 "about": "First recording of a room. About 13 minutes."},
    "quick": {"name": "Quick top-up", "steps": QUICK,
              "about": "Extra data for a room that already has a model. About 4 minutes."},
    "free": {"name": "Free", "steps": FREE,
             "about": "No instructions. Labels come from the radar and the camera only."},
}


def protocol_steps(key):
    return [dict(s) for s in PROTOCOLS[key]["steps"]]


def protocol_summary():
    """The protocols as the dashboard's Record tab shows them."""
    out = []
    for key, p in PROTOCOLS.items():
        total = sum(s["secs"] + s["prep"] for s in p["steps"])
        steps = [{k: s[k] for k in ("step", "say", "secs", "activity")} for s in p["steps"]]
        out.append({"key": key, "name": p["name"], "about": p["about"], "minutes": round(total / 60, 1),
                    "steps": steps})
    return out


# ------------------------------------------------------------------ camera second opinion
# A rough activity guess from the camera phone's pose keypoints (MediaPipe Pose, 33 points, y down), shown on
# the dashboard next to the coach's instruction. Rule based, so it can be re-run on stored keypoints.
L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 15, 16, 23, 24, 25, 26, 27, 28


def _frame_features(kp, aspect):
    def mid(a, b):
        return ((kp[a][0] + kp[b][0]) / 2 * aspect, (kp[a][1] + kp[b][1]) / 2)

    vis = sum(kp[i][2] for i in (L_SH, R_SH, L_HIP, R_HIP)) / 4
    if vis < 0.4:
        return None
    sh, hip, knee, ank = mid(L_SH, R_SH), mid(L_HIP, R_HIP), mid(L_KNEE, R_KNEE), mid(L_ANK, R_ANK)
    torso = max(math.dist(sh, hip), 1e-3)
    # 0 = upright, 90 = flat
    lean = math.degrees(math.atan2(abs(sh[0] - hip[0]), abs(hip[1] - sh[1]) + 1e-6))
    wrists = [(kp[i][0] * aspect, kp[i][1]) for i in (L_WR, R_WR) if kp[i][2] > 0.4]
    top = min(wrists, key=lambda w: w[1]) if wrists else None
    return {"hip": hip, "torso": torso, "lean": lean, "thigh": (knee[1] - hip[1]) / torso, "ank_y": ank[1],
            "wr_up": bool(top and top[1] < sh[1] - 0.1 * torso), "wr_x": top[0] if top else hip[0]}


def _area(person):
    xs = [p[0] for p in person["kp"]]
    ys = [p[1] for p in person["kp"]]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


class PoseActivity:
    def __init__(self):
        self.rows = collections.deque()     # (t, n_people, features | None)

    def add(self, t, people, aspect=0.75):
        f = None
        people = [p for p in people if len(p.get("kp", [])) >= 29]
        if people:
            f = _frame_features(max(people, key=_area)["kp"], aspect)
        self.rows.append((t, len(people), f))
        while self.rows and self.rows[0][0] < t - 4:
            self.rows.popleft()

    def current(self, now, window=1.5):
        rows = [r for r in self.rows if now - window < r[0] <= now + 0.5]
        if not rows:
            return None, "unknown"
        n = int(round(statistics.median(r[1] for r in rows)))
        if n == 0:
            return 0, "empty"
        fs = [r[2] for r in rows if r[2]]
        if len(fs) < 4:
            return n, "unknown"
        torso = statistics.median(f["torso"] for f in fs)
        span = max(rows[-1][0] - rows[0][0], 0.3)
        if statistics.median(f["lean"] for f in fs) > 55:
            return n, "lie"
        hx = [f["hip"][0] for f in fs]
        hy = [f["hip"][1] for f in fs]
        ay = [f["ank_y"] for f in fs]
        x_range = (max(hx) - min(hx)) / torso
        if (max(hy) - min(hy)) / torso > 0.30 and x_range < 0.5 and (max(ay) - min(ay)) / torso > 0.12:
            return n, "jump"
        path = sum(abs(b - a) for a, b in zip(hx, hx[1:])) / torso
        if path / span > 0.6 and x_range > 0.35:
            return n, "walk"
        hands_up = sum(f["wr_up"] for f in fs) / len(fs)
        if hands_up > 0.4 and statistics.pstdev(f["wr_x"] for f in fs) / torso > 0.12:
            return n, "wave"
        if statistics.median(f["thigh"] for f in fs) < 0.45:
            return n, "sit"
        return n, "still"
