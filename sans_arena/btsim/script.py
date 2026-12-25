"""Compile Bad Time Simulator attack scripts (third_party/c2-sans-fight/Files/*.csv) into schedules.

Follows docs/real_game_spec.md (the mechanics spec read from the game's event sheets). The script VM
runs here, on the CPU, at a fixed 60 Hz, together with the combat-zone (box) resize logic that its
TLPause/TLResume waits depend on. What it produces is everything the batched torch simulator needs:

- hazard rows (bones, bone stabs + warning strips, gaster blaster skulls + beams, platforms) with
  closed-form motion, so the simulator never has to run the script;
- the box rectangle for every tick;
- heart events (teleport, red/blue mode, slams, max fall speed, freeze between attacks).

The only thing that depends on what the player does is GetHeartPos (randomblaster1/2 and one line of
sans_final). Values derived from it are kept symbolic (affine in the heart position); a blaster built
from them becomes an AIM row that the simulator resolves on its spawn tick, with the script's clamp.

Variety (so an agent can't memorise the fight): attacks can be chained in any order, mirrored left-right,
and time-scaled (all hazard speeds x s, all script delays / s; heart physics unchanged).
"""
import math
import os
import random

import numpy as np

DT = 1.0 / 60.0
FPS = 60
SCRIPT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "c2-sans-fight", "Files")
MENU_BOX = (33.0, 251.0, 608.0, 391.0)
LAYOUT_BOX = (32.0, 240.0, 608.0, 384.0)  # box when the battle screen first loads (single-attack recordings)
SCREEN_W, SCREEN_H = 640.0, 480.0
MIRROR_X = 641.0  # x -> MIRROR_X - x keeps the standard boxes (e.g. 133..508) in place

# ---------------------------------------------------------------- hazard row layout
(KIND, MOT, COLOR, T0, T1, TA, TB, TC, TD, X0, Y0, W, H, VX, VY,
 P0, P1, P2, P3, P4, P5, P6, P7, AIM, SRC) = range(25)
NF = 25
# kinds (observation categories)
K_BONE, K_STAB, K_WARN, K_SKULL, K_BEAM, K_PLAT = range(6)
N_KINDS = 6
# motion models
M_LINEAR, M_TRAP, M_PING, M_SKULL, M_BEAM = range(5)
WHITE, BLUE, ORANGE = 0, 1, 2
NEVER = 1e9

# heart events: (tick, type, a, b)
E_TELEPORT, E_TELEPORT_X, E_MODE, E_SLAM, E_MAXFALL, E_SLAMDMG, E_FREEZE = range(7)

# blaster constants (spec section 5)
BLASTER_LERP = 10.0          # per second, exponential glide toward the end point / angle
BLASTER_SNAP = 3.0           # px or degrees
BLASTER_FIRE_DELAY = 0.1     # s after the post-arrival wait
BEAM_LEN = 1000.0
SKULL_W, SKULL_H = 57.0, 44.0
SIZE_SCALE = {0: (2.0, 1.0), 1: (2.0, 2.0), 2: (3.0, 3.0)}  # skull width / height multipliers
AIM_CLAMP = (50.0, 590.0, 40.0, 440.0)                      # randomblaster's EndX/EndY clamp



def _countdown(k0, seconds):
    """Tick on which a timer started at tick k0 reaches <= 0, decremented by the bridge's float dt each
    tick (the engine's warn/stay/move timers; float error usually adds one tick, e.g. 0.4 s -> 25 ticks)."""
    w, k = seconds, k0
    while True:
        k += 1
        w -= ((10000 + k * 1000 / 60) - (10000 + (k - 1) * 1000 / 60)) / 1000
        if w <= 0:
            return k

class Aff:
    """A value affine in the heart position: c + kx * HeartX + ky * HeartY (from GetHeartPos)."""
    NOMINAL = (320.0, 300.0)  # used only to pick branches when a comparison involves the heart

    def __init__(self, c=0.0, kx=0.0, ky=0.0):
        self.c, self.kx, self.ky = float(c), float(kx), float(ky)

    def nominal(self):
        return self.c + self.kx * self.NOMINAL[0] + self.ky * self.NOMINAL[1]

    def __add__(self, o):
        o = _aff(o)
        return Aff(self.c + o.c, self.kx + o.kx, self.ky + o.ky)

    __radd__ = __add__

    def __sub__(self, o):
        o = _aff(o)
        return Aff(self.c - o.c, self.kx - o.kx, self.ky - o.ky)

    def __rsub__(self, o):
        return _aff(o) - self

    def __mul__(self, o):
        if isinstance(o, Aff):
            if o.kx or o.ky:
                if self.kx or self.ky:
                    raise ValueError("product of two heart-dependent values")
                return o * self.c
            o = o.c
        return Aff(self.c * o, self.kx * o, self.ky * o)

    __rmul__ = __mul__


class AimAngle:
    """ANGLE from a (possibly heart-relative) point to the heart: resolved by the simulator."""

    def __init__(self, x, y):
        self.x, self.y = x, y


def _aff(v):
    return v if isinstance(v, Aff) else Aff(float(v))


def _num(v):
    """Plain float for comparisons/arguments (heart-dependent values use the nominal heart)."""
    if isinstance(v, Aff):
        return v.nominal()
    if isinstance(v, AimAngle):
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _is_sym(v):
    return isinstance(v, AimAngle) or (isinstance(v, Aff) and (v.kx or v.ky))


def load_script(name):
    path = os.path.join(SCRIPT_DIR, name if name.endswith(".csv") else name + ".csv")
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("\r", "")
    lines = [ln.split(",") for ln in text.split("\n")]
    while lines and lines[-1] == [""]:
        lines.pop()
    labels = {ln[1][1:]: i + 1 for i, ln in enumerate(lines) if len(ln) > 1 and ln[1].startswith(":")}
    return lines, labels


SCRIPTS = ["sans_intro", "sans_bonegap1", "sans_bluebone", "sans_bonegap2", "sans_platforms1", "sans_platforms2",
           "sans_platforms3", "sans_platforms4", "sans_platformblaster", "sans_platforms4hard", "sans_bonegap1fast",
           "sans_boneslideh", "sans_platformblasterfast", "sans_multi1", "sans_randomblaster1", "sans_multi2",
           "sans_bonestab1", "sans_bonestab2", "sans_randomblaster2", "sans_boneslidev", "sans_multi3",
           "sans_bonestab3", "sans_final", "sans_spare"]
# the real fight's fixed order (spec section 6): phase 1 list, then phase 2 list, then the final
FIGHT_ORDER = ["sans_intro", "sans_bonegap1", "sans_bluebone", "sans_bonegap2", "sans_platforms1", "sans_platforms2",
               "sans_platforms3", "sans_platforms4", "sans_platformblaster", "sans_platforms4hard",
               "sans_bonegap1fast", "sans_boneslideh", "sans_bonegap2", "sans_platformblasterfast",
               "sans_multi1", "sans_randomblaster1", "sans_multi2", "sans_bonestab1", "sans_bonestab2",
               "sans_randomblaster2", "sans_boneslidev", "sans_multi3", "sans_bonestab3", "sans_final"]


TIMER_ROWS, TIMER_LEN = 16384, 256
_TIMER = None


def timer_table():
    """TT[t, j] = a C2 instance timer that starts at 0 and adds the engine's dt on ticks t, t+1, ..., t+j, summed
    one tick at a time in float64 exactly as the game does (dt from wall time 10000 + k*1000/60 ms, see sim.ENGINE_DT).
    Timer thresholds in the game sit exactly on tick boundaries (e.g. 5/30 + 0.4 s), so whether a state change happens
    on tick N or N+1 is decided by this float noise."""
    global _TIMER
    if _TIMER is None:
        k = np.arange(TIMER_ROWS + TIMER_LEN + 1, dtype=np.float64)
        a = 10000.0 + k * 1000.0 / 60.0
        dt = np.zeros_like(a)
        dt[1:] = (a[1:] - a[:-1]) / 1000.0
        win = np.lib.stride_tricks.sliding_window_view(dt, TIMER_LEN)[:TIMER_ROWS]
        _TIMER = np.cumsum(win, axis=1)   # numpy cumsum adds left to right, like the game's Timer += dt
    return _TIMER


def beam_timing(tc, blast):
    """Ticks after the beam's first tick (TC) at which, in the real game, (a) the beam starts shrinking
    (Timer > 5/30 + BlastTime) and (b) its damage is switched off (opacity = 100 - ((Timer - BlastTime)*30 - 5)*10
    drops to <= 80). Battle.xml GasterBlast1 events; the timer gets dt before the checks on every tick."""
    row = timer_table()[min(int(tc), TIMER_ROWS - 1)]
    js = int(np.searchsorted(row, 5.0 / 30.0 + blast, side="right"))
    op = 100.0 - ((row - blast) * 30.0 - 5.0) * 10.0
    off = np.nonzero((op <= 80.0) & (np.arange(TIMER_LEN) >= js))[0]
    return js, int(off[0]) if off.size else TIMER_LEN - 1


def blaster_arrival_ticks(dx, dy, dang, xp=math):
    """Ticks until the exponential glide snaps all of x, y, angle onto their targets (>= 1)."""
    r = 1.0 - BLASTER_LERP * DT
    out = 1
    for d in (dx, dy, dang):
        d = abs(d)
        if d >= BLASTER_SNAP:
            out = max(out, int(math.ceil(math.log(BLASTER_SNAP / d) / math.log(r))))
    return out


class Schedule:
    """One episode: rows, per-tick box, heart events. Built by running one or more scripts in a row."""

    def __init__(self, max_rows=512):
        self.rows = []
        self.events = []
        self.box = []          # per tick (L, T, R, B)
        self.attack_spans = []  # (name, start_tick, end_tick)
        self.max_rows = max_rows

    def arrays(self, h_max, e_max, t_max):
        haz = np.zeros((h_max, NF), np.float32)
        haz[:, T0] = haz[:, T1] = haz[:, TA] = NEVER
        if len(self.rows) > h_max:
            raise ValueError(f"{len(self.rows)} hazard rows > {h_max}")
        if self.rows:
            haz[:len(self.rows)] = np.stack(self.rows)
        ev = np.full((e_max, 4), -1.0, np.float32)
        if len(self.events) > e_max:
            raise ValueError(f"{len(self.events)} events > {e_max}")
        if self.events:
            ev[:len(self.events)] = np.array(self.events, np.float32)
        box = np.array(self.box, np.float32)
        if len(box) > t_max:
            raise ValueError(f"{len(box)} ticks > {t_max}")
        box = np.concatenate([box, np.repeat(box[-1:], t_max - len(box), 0)]) if len(box) < t_max else box
        return haz, ev, box, len(self.box)


class Compiler:
    """Runs one attack script tick by tick, appending to a Schedule."""

    def __init__(self, sched, name, rng, speed=1.0, mirror=False):
        self.s, self.name, self.rng = sched, name, rng
        self.speed, self.mirror = float(speed), bool(mirror)
        self.lines, self.labels = load_script(name)
        self.vars = {"pi": math.pi}
        self.src = SCRIPTS.index(name) if name in SCRIPTS else -1

    # ------------------------------------------------------------- transforms (variety)
    def mx(self, x):
        return MIRROR_X - x if self.mirror else x

    def mrect_x(self, x, w):
        return MIRROR_X - x - w if self.mirror else x

    def mdir(self, d):
        return {0: 2, 2: 0}.get(d, d) if self.mirror else d

    def mang(self, a):
        return 180.0 - a if self.mirror else a

    # ------------------------------------------------------------- helpers
    @property
    def tick(self):
        return len(self.s.box)

    def add_row(self, **kw):
        r = np.zeros(NF, np.float32)
        r[T0] = r[T1] = r[TA] = NEVER
        r[SRC] = self.src
        for k, v in kw.items():
            r[globals()[k]] = v
        self.s.rows.append(r)
        return len(self.s.rows) - 1

    def event(self, typ, a=0.0, b=0.0, tick=None):
        self.s.events.append((self.tick if tick is None else tick, typ, a, b))

    def sub(self, tok):
        tok = tok.strip()
        if tok.startswith("$"):
            return self.vars.get(tok[1:], "")
        return tok

    # ------------------------------------------------------------- hazards
    def bone(self, vertical, x, y, size, d, speed, color=0):
        x, y, size, d, speed = int(_num(x)), int(_num(y)), int(_num(size)), int(_num(d)), int(_num(speed))
        w, h = (10, size) if vertical else (size, 10)
        x = self.mrect_x(x, w)
        d = self.mdir(d)
        sp = speed * self.speed
        vx, vy = math.cos(d * math.pi / 2) * sp, math.sin(d * math.pi / 2) * sp
        vx, vy = round(vx, 6), round(vy, 6)
        t0 = self.tick
        # despawn when it leaves the layout in its direction of motion (spec section 5)
        t1 = NEVER
        if d == 0 and vx > 0:
            t1 = t0 + max(0.0, (SCREEN_W - x) / vx) * FPS + 1
        elif d == 1 and vy > 0:
            t1 = t0 + max(0.0, (SCREEN_H - y) / vy) * FPS + 1
        elif d == 2 and vx < 0:
            t1 = t0 + max(0.0, (x + w) / -vx) * FPS + 1
        elif d == 3 and vy < 0:
            t1 = t0 + max(0.0, (y + h) / -vy) * FPS + 1
        self.add_row(KIND=K_BONE, MOT=M_LINEAR, COLOR=int(_num(color)), T0=t0, T1=math.ceil(t1) if t1 < NEVER else NEVER,
                     TA=t0, X0=x, Y0=y, W=w, H=h, VX=vx, VY=vy)

    def bone_repeat(self, vertical, sx, sy, size, d, speed, count, spacing):
        sx, sy, d, count, spacing = _num(sx), _num(sy), int(_num(d)), int(_num(count)), _num(spacing)
        ux, uy = round(math.cos(d * math.pi / 2)), round(math.sin(d * math.pi / 2))
        for i in range(count):
            self.bone(vertical, sx - ux * spacing * i, sy - uy * spacing * i, size, d, speed, 0)

    def sine_bones(self, count, spacing, speed, height):
        L, T, R, B = self.s.box[-1] if self.s.box else MENU_BOX
        if self.mirror:  # work in the script's own (unmirrored) frame; bone() mirrors again
            L, R = MIRROR_X - R, MIRROR_X - L
        count, spacing, speed, height = int(_num(count)), _num(spacing), _num(speed), _num(height)
        for i in range(count):
            if spacing > 0:
                x, d = R + spacing * i, 2
            else:
                x, d = L + spacing * i, 0
            s = math.floor(math.sin(i / 3.0) * 28)
            y2 = T + 6 + height + s + 39
            self.bone(True, x, T + 6, height + s, d, speed)
            self.bone(True, x, y2, (B - 5) - y2, d, speed)

    def bone_stab(self, d, dist, warn, stay):
        L, T, R, B = self.s.box[-1] if self.s.box else MENU_BOX
        d, dist = self.mdir(int(_num(d))), int(_num(dist))
        warn_t, stay_t = _num(warn) / self.speed, _num(stay) / self.speed
        W, H = R - L, B - T
        t0 = self.tick
        t_stab = _countdown(t0, warn_t)
        # warning strip (harmless)
        if d in (0, 2):
            ww, wh = dist - 3, H - 16
            wx = R - 8 - ww if d == 0 else L + 8
            wy = T + 8
        else:
            ww, wh = W - 16, dist - 3
            wx = L + 8
            wy = B - 8 - wh if d == 1 else T + 8
        self.add_row(KIND=K_WARN, MOT=M_LINEAR, T0=t0, T1=t_stab, X0=wx, Y0=wy, W=ww, H=wh)
        # the stab: hidden behind the inner border line, slides `dist` px inward in 0.1 s, stays, retracts
        th = dist + 8
        if d == 1:
            x, y, w, h, dx, dy = L, B - 5, W, th, 0, -dist
        elif d == 3:
            x, y, w, h, dx, dy = L, T + 5 - th, W, th, 0, dist
        elif d == 0:
            x, y, w, h, dx, dy = R - 5, T, th, H, -dist, 0
        else:
            x, y, w, h, dx, dy = L + 5 - th, T, th, H, dist, 0
        # measured in the browser: it moves 10*dist px/s from its first visible tick (6 moves of dist/6),
        # stay counts down from the 6th move, then it moves back out at the same speed and keeps going
        # (harmless, behind the border) until it is fully outside the 640x480 layout
        rate = self.speed / 6.0  # fraction of dist per tick
        tb = t_stab + int(math.ceil(1.0 / rate - 1e-9)) - 1
        # the slide-in adds 10*dist*speed px/s * dt to the float position each tick; when that sum falls a
        # hair short of the target (float error) it needs one more tick to arrive, which shows as a 1-tick hold
        # (farm, sans_final seed 0: stab from tick 99 arrives on tick 104, the one from tick 145 on tick 151)
        p0 = y if dy else x
        dd = dy if dy else dx
        p, tgt, v, k = float(p0), float(p0) + dd, 10.0 * dd * self.speed, t_stab
        while True:
            p += v * (((10000 + k * 1000 / 60) - (10000 + (k - 1) * 1000 / 60)) / 1000)
            if (p - tgt) * (1 if dd > 0 else -1) >= 0 or k > t_stab + 60:
                break
            k += 1
        tb = max(tb, k)
        tc = _countdown(tb, stay_t)
        td = tc - 1 + int(math.ceil(1.0 / rate - 1e-9))
        out = {0: 640 - x, 2: x + w, 1: 480 - y, 3: y + h}[d]
        t_gone = tc + int(math.floor((1.0 + max(out, 0) / dist) / rate + 1e-9))
        self.add_row(KIND=K_STAB, MOT=M_TRAP, T0=t_stab, T1=t_gone, TA=t_stab, TB=tb, TC=tc, TD=td, P2=rate,
                     X0=x, Y0=y, W=w, H=h, P0=dx, P1=dy)

    def blaster(self, size, sx, sy, ex, ey, ang, spin, blast):
        size = int(_num(size))
        mw, mh = SIZE_SCALE.get(size, (2.0, 1.0))
        S = mh / 2.0
        m = size + 1
        spin_t, blast_t = _num(spin) / self.speed, _num(blast) / self.speed
        t0 = self.tick
        aim = any(_is_sym(v) for v in (sx, sy, ex, ey, ang))
        common = dict(T0=t0, P6=spin_t, P7=blast_t, W=SKULL_W * mw, H=SKULL_H * mh, VX=S, VY=m)
        if aim:
            # resolved by the simulator on the spawn tick: offsets relative to the heart, script's clamp
            sx, sy, ex, ey = _aff(sx), _aff(sy), _aff(ex), _aff(ey)
            for v in (sx, sy, ex, ey):
                if (v.kx, v.ky) not in ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)):
                    raise ValueError("unsupported heart-relative blaster")
            mir = -1.0 if self.mirror else 1.0
            rows = dict(X0=mir * sx.c, Y0=sy.c, P2=mir * ex.c, P3=ey.c, AIM=1.0)
            skull = self.add_row(KIND=K_SKULL, MOT=M_SKULL, **common, **rows)
            self.add_row(KIND=K_BEAM, MOT=M_BEAM, **common, **rows)
            return skull
        sx, sy, ex, ey, ang = self.mx(_num(sx)), _num(sy), self.mx(_num(ex)), _num(ey), self.mang(_num(ang))
        a0 = 90.0
        if (sx, sy) == (ex, ey):
            a0 = ang
        k_arr = blaster_arrival_ticks(ex - sx, ey - sy, ang - a0)
        # Battle.xml: arrival -> STATE_WAIT (Timer = spin) -> STATE_FIRE (Fire animation, Timer = 0.1) -> STATE_LEAVE
        # (beam visible); each wait counts down by min(dt, Timer) from the next tick, i.e. _countdown exactly
        t_wait_end = _countdown(t0 + k_arr - 1, spin_t)   # countdown already runs on the arrival tick (farm: beam frames)
        k_fire = _countdown(t_wait_end, BLASTER_FIRE_DELAY) - t0
        js, off = beam_timing(t0 + k_fire, blast_t)
        k_end = k_fire + off                       # damage off from this tick (engine timer, see beam_timing)
        geo = dict(X0=sx, Y0=sy, P2=ex, P3=ey, P4=a0, P5=ang, TB=t0 + k_arr, TC=t0 + k_fire, TD=t0 + k_end,
                   P0=t0 + k_fire + js,            # P0: first shrinking tick
                   P1=t_wait_end)                  # P1: Fire animation from this tick (skull hotspot flips)
        self.add_row(KIND=K_SKULL, MOT=M_SKULL, T1=t0 + k_end + 30, TA=NEVER, **common, **geo)
        self.add_row(KIND=K_BEAM, MOT=M_BEAM, T1=t0 + k_end, TA=t0 + k_fire, **common, **geo)

    def platform(self, x, y, w, d, speed, reverse=0):
        x, y, w, d, speed = int(_num(x)), int(_num(y)), int(_num(w)), self.mdir(int(_num(d))), int(_num(speed))
        x = self.mrect_x(x, w)
        sp = speed * self.speed
        vx, vy = round(math.cos(d * math.pi / 2) * sp, 6), round(math.sin(d * math.pi / 2) * sp, 6)
        L, T, R, B = self.s.box[-1] if self.s.box else MENU_BOX
        if int(_num(reverse)) and sp > 0:
            # ping-pong of the top-left corner between the box edges along the motion axis
            lo, hi = (L, R - w) if d in (0, 2) else (T, B - 7)
            self.add_row(KIND=K_PLAT, MOT=M_PING, T0=self.tick, T1=NEVER, X0=x, Y0=y, W=w, H=7, VX=vx, VY=vy,
                         P0=lo, P1=hi)
        else:
            self.add_row(KIND=K_PLAT, MOT=M_LINEAR, T0=self.tick, T1=NEVER, X0=x, Y0=y, W=w, H=7, VX=vx, VY=vy)

    def platform_repeat(self, sx, sy, w, d, speed, count, spacing):
        sx, sy, d, count, spacing = _num(sx), _num(sy), int(_num(d)), int(_num(count)), _num(spacing)
        ux, uy = round(math.cos(d * math.pi / 2)), round(math.sin(d * math.pi / 2))
        for i in range(count):
            self.platform(sx - ux * spacing * i, sy - uy * spacing * i, w, d, speed, 0)

    def clear_hazards(self, tick):
        for r in self.s.rows:
            if r[T0] <= tick and r[T1] > tick:
                r[T1] = tick
            elif r[T0] > tick:
                pass

    # ------------------------------------------------------------- run
    def run(self, box, max_ticks=5000):
        """Simulate until EndAttack. `box` = [L,T,R,B] current; returns the box at the end."""
        L = list(box)
        # every attack starts with the box heading for the menu box (real game: from the layout box it
        # visibly shrinks to (33,251,608,391) at 480 px/s until the script's first resize)
        target, resize_speed, finish = list(MENU_BOX), 480.0 * self.speed, ""
        line, T, running = 1, 0.0, True
        n = len(self.lines)
        ended = False
        start_tick = self.tick
        self.event(E_FREEZE, 0.0)
        heart = {"mode": 0}
        text_until = None

        def delay_of(i):
            return _num(self.sub(self.lines[i - 1][0])) / self.speed if self.lines[i - 1][0].strip() else 0.0

        for _ in range(max_ticks):
            runs = 0
            while running and not ended and 1 <= line <= n and T >= delay_of(line):
                cur = line
                d = delay_of(cur)
                cols = self.lines[cur - 1]
                cmd = cols[1].strip() if len(cols) > 1 else ""
                args = [self.sub(c) for c in cols[2:]]
                nxt = cur + 1
                if cmd and not cmd.startswith(":"):
                    res = self.exec(cmd, args, cur, heart, L, target)
                    if res is not None:
                        kind, val = res
                        if kind == "jump":
                            nxt = val
                        elif kind == "pause":
                            running = False
                        elif kind == "resume":
                            running = True
                        elif kind == "end":
                            ended = True
                        elif kind == "resize":
                            target[:] = val[0]
                            finish = val[1]
                        elif kind == "resize_now":
                            L[:] = val
                            target[:] = val
                        elif kind == "speed":
                            resize_speed = val * self.speed
                        elif kind == "text":
                            running = False
                            text_until = self.tick + int(val)
                T -= d
                line = nxt
                runs += 1
                if runs > 1000:
                    ended = True
            if ended:
                break
            # the real game's dt is wall-clock milliseconds / 1000; reproduce its float rounding.
            # Tick 0 is the zero-time start-up frame (as in the real-game bridge): script lines at time 0
            # run, nothing moves.
            k = self.tick - start_tick
            dt = ((10000 + k * 1000 / 60) - (10000 + (k - 1) * 1000 / 60)) / 1000 if k > 0 else 0.0
            if text_until is not None and self.tick >= text_until:
                running, text_until = True, None
            if running:
                T += dt
            # box tick: each edge moves linearly toward its target
            for i in range(4):
                diff = target[i] - L[i]
                step = min(resize_speed * dt, abs(diff))
                L[i] += math.copysign(step, diff) if diff else 0.0
            if finish and all(L[i] == target[i] for i in range(4)):
                if finish == "TLResume":
                    running = True
                finish = ""
            self.s.box.append(tuple(L))
        end_tick = self.tick
        self.clear_hazards(end_tick)
        self.s.attack_spans.append((self.name, start_tick, end_tick))
        self.event(E_FREEZE, 1.0)
        return L

    def exec(self, cmd, a, line, heart, box, target):
        def A(i, default=0.0):
            return a[i] if i < len(a) and a[i] != "" else default

        def jump_target(t):
            t = str(_num(t)) if not isinstance(t, str) else t.strip()
            if t.replace(".0", "").isdigit():
                return int(float(t))
            return self.labels[t]

        v = self.vars
        if cmd == "SET":
            v[a[0]] = A(1)
        elif cmd in ("ADD", "SUB", "MUL", "DIV", "MOD"):
            x, y = A(1), A(2)
            if _is_sym(x) or _is_sym(y):
                x, y = (x if isinstance(x, Aff) else _num(x)), (y if isinstance(y, Aff) else _num(y))
                v[a[0]] = {"ADD": lambda: _aff(x) + y, "SUB": lambda: _aff(x) - y, "MUL": lambda: _aff(x) * y}[cmd]()
            else:
                x, y = _num(x), _num(y)
                v[a[0]] = {"ADD": x + y, "SUB": x - y, "MUL": x * y,
                           "DIV": x / y if y else 0.0, "MOD": math.fmod(x, y) if y else 0.0}[cmd]
        elif cmd == "FLOOR":
            v[a[0]] = math.floor(_num(A(1)))
        elif cmd == "SIN":
            v[a[0]] = math.sin(math.radians(_num(A(1))))
        elif cmd == "COS":
            v[a[0]] = math.cos(math.radians(_num(A(1))))
        elif cmd == "DEG":
            v[a[0]] = math.degrees(_num(A(1)))
        elif cmd == "RAD":
            v[a[0]] = math.radians(_num(A(1)))
        elif cmd == "ANGLE":
            x1, y1, x2, y2 = A(1), A(2), A(3), A(4)
            if any(_is_sym(q) for q in (x1, y1, x2, y2)):
                v[a[0]] = AimAngle(x1, y1)  # only used as "point from (x1,y1) to the heart"
            else:
                v[a[0]] = math.degrees(math.atan2(_num(y2) - _num(y1), _num(x2) - _num(x1)))
        elif cmd == "RND":
            v[a[0]] = math.floor(self.rng.random() * int(_num(A(1))))
        elif cmd == "GetHeartPos":
            v[a[0]], v[a[1]] = Aff(0, 1, 0), Aff(0, 0, 1)
        elif cmd == "JMPABS":
            return "jump", jump_target(A(0))
        elif cmd == "JMPREL":
            return "jump", line + int(_num(A(0)))
        elif cmd in ("JMPZ", "JMPNZ"):
            z = _num(A(1)) == 0
            if z == (cmd == "JMPZ"):
                return "jump", jump_target(A(0))
        elif cmd in ("JMPE", "JMPNE", "JMPL", "JMPNL", "JMPG", "JMPNG"):
            x, y = _num(A(1)), _num(A(2))
            ok = {"JMPE": x == y, "JMPNE": x != y, "JMPL": x < y, "JMPNL": x >= y,
                  "JMPG": x > y, "JMPNG": x <= y}[cmd]
            if ok:
                return "jump", jump_target(A(0))
        elif cmd == "TLPause":
            return "pause", None
        elif cmd == "TLResume":
            return "resume", None
        elif cmd == "EndAttack":
            return "end", None
        elif cmd in ("CombatZoneResize", "CombatZoneResizeInstant"):
            l, t, r, b = (_num(A(i)) for i in range(4))
            if self.mirror:
                l, r = MIRROR_X - r, MIRROR_X - l
            if cmd == "CombatZoneResizeInstant":
                return "resize_now", [l, t, r, b]
            return "resize", ([l, t, r, b], str(A(4, "")).strip())
        elif cmd == "CombatZoneSpeed":
            return "speed", float(int(_num(A(0))))
        elif cmd == "BoneV":
            self.bone(True, A(0), A(1), A(2), A(3), A(4), A(5, 0))
        elif cmd == "BoneH":
            self.bone(False, A(0), A(1), A(2), A(3), A(4), A(5, 0))
        elif cmd == "BoneVRepeat":
            self.bone_repeat(True, *[A(i) for i in range(7)])
        elif cmd == "BoneHRepeat":
            self.bone_repeat(False, *[A(i) for i in range(7)])
        elif cmd == "SineBones":
            self.sine_bones(*[A(i) for i in range(4)])
        elif cmd == "BoneStab":
            self.bone_stab(*[A(i) for i in range(4)])
        elif cmd == "GasterBlaster":
            self.blaster(*[A(i) for i in range(8)])
        elif cmd == "Platform":
            self.platform(*[A(i) for i in range(6)])
        elif cmd == "PlatformRepeat":
            self.platform_repeat(*[A(i) for i in range(7)])
        elif cmd == "HeartMode":
            heart["mode"] = int(_num(A(0)))
            self.event(E_MODE, heart["mode"])
        elif cmd == "HeartTeleport":
            x, y = A(0), A(1)
            if _is_sym(x) or _is_sym(y):
                raise ValueError("heart-relative teleport x not supported")
            self.event(E_TELEPORT, self.mx(int(_num(x))), int(_num(y)))
        elif cmd == "HeartMaxFallSpeed":
            self.event(E_MAXFALL, int(_num(A(0))))
        elif cmd == "SansSlam":
            self.event(E_SLAM, self.mdir(int(_num(A(0)))))
        elif cmd == "SansSlamDamage":
            self.event(E_SLAMDMG, int(_num(A(0))))
        elif cmd == "BlackScreen":
            if int(_num(A(0))) == 1:
                self.clear_hazards(self.tick)
        elif cmd == "SansText":
            # interactive speech bubble: the timeline waits while it types and until Z is pressed (the
            # bridge auto-confirms as soon as typing ends). Browser: "ready?" at tick 0 -> confirm at 14.
            return "text", 2 * len(str(A(0, ""))) + 3
        # Sound, Music, other Sans*, Debug: no gameplay effect
        return None


def _teleport_x_patch(comp):
    """sans_final line 43-44: GetHeartPos then HeartTeleport 40,$HeartY (x set, y kept)."""
    orig = comp.exec

    def exec_(cmd, a, line, heart, box, target):
        if cmd == "HeartTeleport" and len(a) > 1 and _is_sym(a[1]) and not _is_sym(a[0]):
            comp.event(E_TELEPORT_X, comp.mx(int(_num(a[0]))))
            return None
        return orig(cmd, a, line, heart, box, target)

    comp.exec = exec_


class GameRNG:
    """The real-game bridge's seeded Math.random (xorshift32), so RND draws match recordings exactly."""

    def __init__(self, seed):
        self.s = ((seed ^ 0x9E3779B9) & 0xFFFFFFFF) or 1

    def random(self):
        s = self.s
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        self.s = s & 0xFFFFFFFF
        return self.s / 4294967296


def compile_episode(names, seed=0, speed=1.0, mirror=False, gap_ticks=0, start_box=MENU_BOX, game_rng=False):
    """Run scripts back to back (endless-mode style: box returns to the menu rect at 480 px/s between).
    game_rng=True draws RND from the bridge's seeded generator (to replay a recording)."""
    rng = GameRNG(seed) if game_rng else random.Random(seed)
    s = Schedule()
    box = list(start_box)
    for i, name in enumerate(names):
        sp = speed[i] if isinstance(speed, (list, tuple)) else speed
        mi = mirror[i] if isinstance(mirror, (list, tuple)) else mirror
        comp = Compiler(s, name, rng, speed=sp, mirror=mi)
        _teleport_x_patch(comp)
        box = comp.run(box)
        # return to the menu box between attacks (heart frozen)
        target = list(MENU_BOX)
        while any(abs(box[j] - target[j]) > 1e-9 for j in range(4)):
            for j in range(4):
                diff = target[j] - box[j]
                box[j] += math.copysign(min(480.0 * DT, abs(diff)), diff) if diff else 0.0
            s.box.append(tuple(box))
        for _ in range(gap_ticks):
            s.box.append(tuple(box))
    return s
