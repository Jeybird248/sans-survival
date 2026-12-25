"""Batched (torch) simulator of Bad Time Simulator's battle box, fed by schedules from script.py.

Physics at 60 Hz (docs/real_game_spec.md), the agent acts every 2 ticks (30 Hz), like the real-game
bridge. Per tick: heart moves (solid box border, one-way platforms) -> script events (teleport, mode,
slam ...) -> heart velocity from input (red: free 8-way at 150 px/s; blue: gravity, variable jump,
platform riding) -> clamp into the box -> damage (4x4 hitbox; white always, blue only while moving,
orange only while still; at most one hit per 2 ticks; no other invulnerability).

Observation = what a player sees right now: the heart, the box, and the nearest on-screen objects
(bones, stabs, warning strips, blaster skulls, beams, platforms) with their size, angle, colour and
velocity (velocity from the last two frames, as a screen reader would measure it). No schedule, no
future positions, no timers.
"""
import math

import numpy as np
import torch

from .script import (timer_table, TIMER_ROWS, TIMER_LEN, KIND, MOT, COLOR, T0, T1, TA, TB, TC, TD, X0, Y0, W, H, VX, VY,
                     P0, P1, P2, P3, P4, P5, P6, P7, AIM, NF, NEVER, DT, FPS,
                     K_BONE, K_STAB, K_WARN, K_SKULL, K_BEAM, K_PLAT, N_KINDS,
                     M_LINEAR, M_TRAP, M_PING, M_SKULL, M_BEAM, WHITE, BLUE, ORANGE,
                     E_TELEPORT, E_TELEPORT_X, E_MODE, E_SLAM, E_MAXFALL, E_SLAMDMG, E_FREEZE,
                     BLASTER_LERP, BLASTER_SNAP, BEAM_LEN, AIM_CLAMP)

# actions: 0 none, 1 up, 2 down, 3 left, 4 right, 5 up-left, 6 up-right, 7 down-left, 8 down-right
DIRS = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)]
N_ACTIONS = len(DIRS)
HEART_SPEED = 150.0
HEART_HALF = 8.0       # 16x16 sprite, used against solids
LAYOUT_W, LAYOUT_H = 640.0, 480.0   # BattleScreen layout
STEP_MAX = 48          # most sub-steps a heart move can take in one frame (slams ~ 1000 px/s -> 17)
HIT_HALF = 2.0         # 4x4 damage hitbox
BORDER_IN = 13.0       # heart centre stays in [L+13, R-13] x [T+13, B-13]
JUMP = 180.0
JUMP_CUT = 30.0
GDIR = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])  # 0 right, 1 down, 2 left, 3 up
R_LERP = 1.0 - BLASTER_LERP * DT


def gravity_accel(v):
    """Spec section 3: acceleration by speed band along gravity (+ = falling). (Browser frames at exactly
    -120 or -30 px/s sometimes take the other band: the bridge's float dt makes v land a hair either side
    of the edge. Matching that needs the browser's per-tick float64 dt; the spec bands fit traces best.)"""
    g = torch.full_like(v, 540.0)
    g = torch.where(v <= 15, torch.full_like(v, 180.0), g)
    g = torch.where(v <= -30, torch.full_like(v, 450.0), g)
    g = torch.where(v <= -120, torch.full_like(v, 180.0), g)
    # the browser reaches 240 by adding float64 540*dt steps and lands a hair below it, so it takes one more
    # 540 step (to 249) before stopping (checked on the exact-engine farm, compare.py)
    return torch.where(v > 240.01, torch.zeros_like(v), g)


def _engine_dt(n=1 << 17):
    """dt the engine sees on tick k when stepped at wall time 10000 + k*1000/60 ms (bridge.js frames()):
    float64 exactly as C2 computes it, (a_k - a_{k-1}) / 1000."""
    k = np.arange(n, dtype=np.float64)
    a = 10000.0 + k * 1000.0 / 60.0
    dt = np.zeros(n)
    dt[1:] = (a[1:] - a[:-1]) / 1000.0
    return torch.as_tensor(dt, dtype=torch.float64)


ENGINE_DT = _engine_dt()


def gravity_band64(v):
    """Battle.xml heart gravity (blue mode), exactly: DownSpeed bands with the game's strict/non-strict edges."""
    g = torch.zeros_like(v)
    g = torch.where((v < 240) & (v > 15), torch.full_like(v, 540.0), g)
    g = torch.where((v <= 15) & (v > -30), torch.full_like(v, 180.0), g)
    g = torch.where((v <= -30) & (v > -120), torch.full_like(v, 450.0), g)
    return torch.where(v <= -120, torch.full_like(v, 180.0), g)


class BTArena:
    def __init__(self, num_envs, device="cpu", k_near=24, max_hits=6, seed=0, hit_penalty=1.0,
                 alive_bonus=0.0, count_slam_hits=False, act_noise=0.0, obs_jitter=0.0):
        self.n, self.device = num_envs, torch.device(device)
        self.k = k_near
        self.max_hits, self.hit_penalty, self.alive_bonus = max_hits, hit_penalty, alive_bonus
        self.count_slam_hits = count_slam_hits
        # training only: with this probability the env executes a random move instead of the chosen one,
        # so the policy learns to recover from small slips (it broke on 0.2-px sim/real differences)
        self.act_noise = act_noise
        self.obs_jitter = obs_jitter   # training only: +-px uniform noise on every seen object position
        self._jit = None
        self.dirs = torch.tensor(DIRS, dtype=torch.float32, device=self.device)
        self.gdir = GDIR.to(self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.per_slot = 22
        self.obs_dim = 26 + N_ACTIONS + self.per_slot * k_near
        self.bank = None

    # ------------------------------------------------------------------ bank / reset
    def set_bank(self, haz, ev, box, lens, starts=None):
        dev = self.device
        self.bank = (torch.as_tensor(haz, device=dev), torch.as_tensor(ev, device=dev),
                     torch.as_tensor(box, device=dev), torch.as_tensor(lens, device=dev).float())
        self.starts = (torch.zeros(len(lens), device=dev) if starts is None
                       else torch.as_tensor(starts, device=dev).float())   # mid-attack start tick per episode
        # bank generation: episodes still running when a new bank is swapped in keep their old bank's index,
        # so info reports (episode, gen) and the caller must look the name up in that generation's list
        self.bank_gen = getattr(self, "bank_gen", -1) + 1

    def reset(self):
        n, dev = self.n, self.device
        Hn = self.bank[0].shape[1]
        self.haz = torch.zeros((n, Hn, NF), device=dev)
        self.ev = torch.zeros((n,) + self.bank[1].shape[1:], device=dev)
        self.ep = torch.zeros(n, dtype=torch.long, device=dev)
        self.ep_gen = torch.zeros(n, dtype=torch.long, device=dev)
        self.tick = torch.zeros(n, device=dev)
        self.ep_len = torch.zeros(n, device=dev)
        self.pos = torch.zeros((n, 2), device=dev)
        self.vel = torch.zeros((n, 2), device=dev)
        self.vsh = torch.zeros(n, dtype=torch.float64, device=dev)   # float64 speed along gravity (see _tick)
        self.edt = ENGINE_DT.to(dev)
        self._step_idx = torch.arange(1, STEP_MAX + 1, device=dev, dtype=torch.float64)
        self.tt = torch.as_tensor(timer_table(), device=dev)
        self.mode = torch.zeros(n, device=dev)
        self.gd = torch.ones(n, dtype=torch.long, device=dev)
        self.maxfall = torch.full((n,), 750.0, device=dev)
        self.frozen = torch.ones(n, dtype=torch.bool, device=dev)
        self.slammed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.slamdmg = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_hit = torch.full((n,), -100.0, device=dev)
        self.hits = torch.zeros(n, device=dev)
        self.slam_hits = torch.zeros(n, device=dev)
        self.jump_prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self.on_plat = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_action = torch.zeros(n, dtype=torch.long, device=dev)
        self._reset_mask(torch.ones(n, dtype=torch.bool, device=dev))
        return self.observe()

    def _reset_mask(self, mask, fixed=None):
        idx = mask.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return
        if fixed is None:
            b = torch.randint(0, self.bank[0].shape[0], (idx.numel(),), device=self.device, generator=self.gen)
        else:
            b = fixed.to(self.device)[idx]
        self.ep[idx] = b
        self.ep_gen[idx] = self.bank_gen
        self.haz[idx] = self.bank[0][b]
        self.ev[idx] = self.bank[1][b]
        self.ep_len[idx] = self.bank[3][b]
        self.tick[idx] = self.starts[b]
        self.pos[idx] = torch.tensor([320.0, 320.0], device=self.device)
        self.vel[idx] = 0
        self.vsh[idx] = 0
        self.mode[idx] = 0
        self.gd[idx] = 1
        self.maxfall[idx] = 750.0
        self.frozen[idx] = True
        self.slammed[idx] = False
        self.slamdmg[idx] = False
        self.last_hit[idx] = -100.0
        self.hits[idx] = 0
        self.slam_hits[idx] = 0
        self.jump_prev[idx] = False
        self.on_plat[idx] = False
        self.last_action[idx] = 0
        m = torch.zeros(self.n, dtype=torch.bool, device=self.device).index_fill_(0, idx, True)
        self._apply_events(m, upto=True)
        # a mid-attack start replays earlier slams/teleports for the state they leave, not for their motion
        mid = m & (self.tick > 0)
        self.vel = torch.where(mid[:, None], torch.zeros_like(self.vel), self.vel)
        self.slammed = self.slammed & ~mid
        box = self.box_at(self.tick)
        clamped = self.pos.clamp(min=box[:, 0:2] + 13.0, max=box[:, 2:4] - 13.0)
        self.pos = torch.where((m & ~self.frozen)[:, None], clamped, self.pos)

    def reset_fixed(self, bank_idx):
        """Env i plays bank episode bank_idx[i] (evaluation)."""
        if not hasattr(self, "ep"):
            self.reset()
        self._reset_mask(torch.ones(self.n, dtype=torch.bool, device=self.device), fixed=bank_idx)
        return self.observe()

    def box_at(self, t):
        bx = self.bank[2]
        ti = t.long().clamp(0, bx.shape[1] - 1)
        return bx[self.ep, ti]  # [n,4]

    # ------------------------------------------------------------------ hazards
    def _resolve_aims(self, t):
        h = self.haz
        now = (h[..., AIM] > 0) & (h[..., T0] <= t[:, None])
        if not bool(now.any()):
            return
        hx = self.pos[:, 0:1].expand_as(now)
        hy = self.pos[:, 1:2].expand_as(now)
        sx, sy = hx + h[..., X0], hy + h[..., Y0]
        ex = (hx + h[..., P2]).clamp(AIM_CLAMP[0], AIM_CLAMP[1])
        ey = (hy + h[..., P3]).clamp(AIM_CLAMP[2], AIM_CLAMP[3])
        a1 = torch.rad2deg(torch.atan2(hy - ey, hx - ex))
        a0 = torch.full_like(a1, 90.0)
        k = torch.ones_like(a1)
        for d in (ex - sx, ey - sy, a1 - a0):
            ad = d.abs().clamp_min(1e-6)
            kk = torch.ceil(torch.log(BLASTER_SNAP / ad) / math.log(R_LERP))
            k = torch.maximum(k, torch.where(ad >= BLASTER_SNAP, kk, torch.ones_like(kk)))
        t0 = h[..., T0]
        tb = t0 + k
        tw = self._countdown(tb - 1, h[..., P6])       # exact engine countdowns (script._countdown, from arrival - 1)
        tc = self._countdown(tw, torch.full_like(tb, 0.1))
        js, off = self._beam_timing(tc, h[..., P7])
        td = tc + off
        is_beam = h[..., KIND] == K_BEAM
        upd = {X0: sx, Y0: sy, P2: ex, P3: ey, P4: a0, P5: a1, TB: tb, TC: tc, TD: td, P0: tc + js, P1: tw,
               T1: torch.minimum(h[..., T1], torch.where(is_beam, td, td + 30)),
               TA: torch.where(is_beam, tc, torch.full_like(tc, NEVER)), AIM: torch.zeros_like(tc)}
        for f, v in upd.items():
            h[..., f] = torch.where(now, v, h[..., f])

    def geometry(self, t):
        """Oriented rectangles of every row at tick t (float tensor [n]): centre, half sizes, angle."""
        h = self.haz
        t = t[:, None]
        k = t - h[..., T0]
        mot = h[..., MOT]
        x0, y0, w, hh_ = h[..., X0], h[..., Y0], h[..., W], h[..., H]
        # linear (bones, platforms, warning strips): top-left moves with velocity
        # bones move in the event sheet right after the script spawns them (so already on the spawn tick);
        # platforms move in the behaviour step, which runs before the script (first move on the next tick)
        kl = torch.where(h[..., KIND] == K_PLAT, k, k + 1)
        lx = x0 + h[..., VX] * kl * DT
        ly = y0 + h[..., VY] * kl * DT
        # trapezoid (bone stab): slide in, hold, slide out
        up = ((t - h[..., TA] + 1) * h[..., P2]).clamp(0, 1)  # moves on its first visible tick
        down = (1 - (t - h[..., TC] + 1) * h[..., P2]).clamp(max=1)  # keeps going out until destroyed
        frac = torch.where(t < h[..., TC], up, down)
        sx_ = x0 + h[..., P0] * frac
        sy_ = y0 + h[..., P1] * frac
        # ping-pong platform: unfold, reflect
        horiz = h[..., VX] != 0
        p0 = torch.where(horiz, x0, y0)
        v = torch.where(horiz, h[..., VX], h[..., VY])
        lo, hi = h[..., P0], h[..., P1]
        span = (hi - lo).clamp_min(1e-3)
        z = torch.remainder(p0 - lo + v * k * DT, 2 * span)
        pp = lo + torch.where(z <= span, z, 2 * span - z)
        ping_v = torch.where(z <= span, v, -v)
        px_ = torch.where(horiz, pp, x0)
        py_ = torch.where(horiz, y0, pp)
        # blaster skull: exponential glide (snapping within 3 px / 3 deg), wait, then recede after firing
        j = (k + 1).clamp_min(0)
        decay = torch.pow(torch.full_like(j, R_LERP), j)

        def glide(a, b):
            d = (a - b) * decay
            return torch.where(d.abs() < BLASTER_SNAP, b, b + d)

        bx = glide(x0, h[..., P2])
        by = glide(y0, h[..., P3])
        ang = glide(h[..., P4], h[..., P5])
        arrived = t >= h[..., TB]
        bx = torch.where(arrived, h[..., P2], bx)
        by = torch.where(arrived, h[..., P3], by)
        ang = torch.where(arrived, h[..., P5], ang)
        rad = torch.deg2rad(ang)
        ux, uy = torch.cos(rad), torch.sin(rad)
        jj = (t - h[..., TC]).clamp_min(0)
        back = torch.where(t >= h[..., TC], 0.25 * (jj + 1) * (jj + 2), torch.zeros_like(jj))  # LeaveSpeed += 30/tick (measured)
        # Battle.xml: "GasterBlaster is outside layout -> LeaveSpeed = 0" is checked before each tick's move, so the
        # skull (and its beam) stops at the first position whose bounding box lies entirely off the 640x480 layout
        sw, shh = h[..., W], h[..., H]
        ex = ux.abs() * sw / 2 + uy.abs() * shh / 2
        ey = uy.abs() * sw / 2 + ux.abs() * shh / 2
        cx0, cy0 = bx - ux * (0.008772 * sw), by - uy * (0.008772 * sw)      # image centre (Fire hotspot 29/57)
        inf = torch.full_like(bx, 1e9)
        lvx_ = torch.where(ux > 1e-6, (ex + cx0) / ux.clamp_min(1e-6),
                          torch.where(ux < -1e-6, (LAYOUT_W + ex - cx0) / (-ux).clamp_min(1e-6), inf))
        lvy_ = torch.where(uy > 1e-6, (ey + cy0) / uy.clamp_min(1e-6),
                          torch.where(uy < -1e-6, (LAYOUT_H + ey - cy0) / (-uy).clamp_min(1e-6), inf))
        breq = torch.minimum(lvx_, lvy_).clamp_min(0)
        n0 = torch.floor((-3.0 + torch.sqrt(1.0 + 16.0 * breq)) / 2.0)
        v0 = 0.25 * (n0 + 1) * (n0 + 2)
        cap = torch.where(v0 > breq, v0, 0.25 * (n0 + 2) * (n0 + 3))
        back = torch.minimum(back, cap)
        bx, by = bx - ux * back, by - uy * back
        S, m = h[..., VX], h[..., VY]
        # beam: 1000 px from the skull's mouth, thickness ramps up over 4/30 s
        # measured against the real game: grows floor(35m/4)/2 px of base size per tick for 7 ticks, then 35m;
        # shrinks by 0.8^0.5 per tick from round((5/30 + blast) * 60) - 1 ticks after firing
        jb = t - h[..., TC]
        base = torch.where(jb < 7, torch.floor(35.0 * m / 4.0) * 0.5 * (jb + 1), 35.0 * m)
        js = h[..., P0] - h[..., TC]                     # first shrinking tick (engine timer, script.beam_timing)
        base = base * torch.where(jb >= js, torch.pow(torch.full_like(jb, 0.8), 0.5 * (jb - js + 1)), torch.ones_like(jb))
        beam_half = 0.75 * base.clamp_min(0) / 2
        ox, oy = bx + ux * 70.0 * S, by + uy * 70.0 * S

        is_lin, is_trap, is_ping = mot == M_LINEAR, mot == M_TRAP, mot == M_PING
        is_skull, is_beam = mot == M_SKULL, mot == M_BEAM
        tlx = torch.where(is_trap, sx_, torch.where(is_ping, px_, lx))
        tly = torch.where(is_trap, sy_, torch.where(is_ping, py_, ly))
        # skull image hotspot is 28/57 of its width while it glides in and 29/57 once it fires (Fire animation), so
        # its centre sits 1 px ahead of / behind the anchor along its facing; 0.009 = 0.5 - hotspot as the bridge
        # rounds it (3 decimals), which is what the real-game player sees
        hs = torch.where(t < h[..., P1], 0.009, -0.009) * w   # P1: tick the Fire animation starts
        cx = torch.where(is_skull, bx + ux * hs, torch.where(is_beam, ox + ux * BEAM_LEN / 2, tlx + w / 2))
        cy = torch.where(is_skull, by + uy * hs, torch.where(is_beam, oy + uy * BEAM_LEN / 2, tly + hh_ / 2))
        hw = torch.where(is_beam, torch.full_like(w, BEAM_LEN / 2), w / 2)
        hh = torch.where(is_beam, beam_half, hh_ / 2)
        a = torch.where(is_skull | is_beam, rad, torch.zeros_like(rad))
        visible = (t >= h[..., T0]) & (t < h[..., T1]) & (h[..., AIM] == 0)
        visible = visible & ~(is_beam & (t < h[..., TC]))
        kind = h[..., KIND]
        dangerous = (kind == K_BONE) | (kind == K_STAB) | (kind == K_BEAM)
        active = visible & dangerous & (t >= h[..., TA])
        plat_vx = torch.where(is_ping & horiz, ping_v, torch.where(is_ping, torch.zeros_like(v), h[..., VX]))
        plat_vy = torch.where(is_ping & ~horiz, ping_v, torch.where(is_ping, torch.zeros_like(v), h[..., VY]))
        return dict(cx=cx, cy=cy, hw=hw, hh=hh, a=a, visible=visible, active=active,
                    tlx=tlx, tly=tly, pvx=plat_vx, pvy=plat_vy)

    # ------------------------------------------------------------------ events
    def _apply_events(self, mask_env=None, upto=False):
        """Apply heart events scheduled for the current tick (in order); upto=True: every event up to and
        including it (episode start, possibly mid-attack)."""
        ev = self.ev
        now = ((ev[..., 0] >= 0) & (ev[..., 0] <= self.tick[:, None])) if upto else (ev[..., 0] == self.tick[:, None])
        if mask_env is not None:
            now = now & mask_env[:, None]
        if not bool(now.any()):
            return
        for e in now.any(0).nonzero(as_tuple=True)[0].tolist():
            m = now[:, e]
            typ, a, b = ev[:, e, 1], ev[:, e, 2], ev[:, e, 3]
            mm = m[:, None]
            tp = m & (typ == E_TELEPORT)
            self.pos = torch.where(tp[:, None], torch.stack([a, b], 1), self.pos)
            tx = m & (typ == E_TELEPORT_X)
            self.pos[:, 0] = torch.where(tx, a, self.pos[:, 0])
            md = m & (typ == E_MODE)
            self.mode = torch.where(md, a, self.mode)
            self.gd = torch.where(md & (a == 1), torch.ones_like(self.gd), self.gd)
            mf = m & (typ == E_MAXFALL)
            self.maxfall = torch.where(mf, a, self.maxfall)
            sd = m & (typ == E_SLAMDMG)
            self.slamdmg = torch.where(sd, a > 0, self.slamdmg)
            fr = m & (typ == E_FREEZE)
            self.frozen = torch.where(fr, a > 0, self.frozen)
            self.maxfall = torch.where(fr & (a == 0), torch.full_like(self.maxfall, 750.0), self.maxfall)
            self.slamdmg = torch.where(fr & (a == 0), torch.zeros_like(self.slamdmg), self.slamdmg)
            sl = m & (typ == E_SLAM)
            gd = a.long().clamp(0, 3)
            self.mode = torch.where(sl, torch.ones_like(self.mode), self.mode)
            self.gd = torch.where(sl, gd, self.gd)
            g = self.gdir[gd]
            self.vel = torch.where(sl[:, None], g * self.maxfall[:, None], self.vel)
            self.slammed = self.slammed | sl
            del mm

    def _countdown(self, k0, seconds):
        """Torch script._countdown: tick on which a timer set at tick k0 reaches <= 0, minus the engine dt per tick."""
        w = torch.round(seconds.double() * 1e6) / 1e6
        k = k0.double().clone()
        done = torch.zeros_like(w, dtype=torch.bool)
        for _ in range(int(float(w.max()) * FPS) + 4):
            kn = k + 1
            d = self.edt[kn.long().clamp(0, self.edt.numel() - 1)]
            w = torch.where(done, w, w - d)
            k = torch.where(done, k, kn)
            done = done | (w <= 0)
        return k.to(k0.dtype)

    def _beam_timing(self, tc, blast):
        """Torch version of script.beam_timing for heart-aimed blasters resolved at run time: the engine-timer
        crossing is within one tick of the nominal one, so only those three ticks are checked."""
        B = torch.round(blast.double() * 1e6) / 1e6
        tcl = tc.long().clamp(0, TIMER_ROWS - 1)
        flat = self.tt.view(-1)
        tt = lambda j: flat[tcl * TIMER_LEN + j.clamp(0, TIMER_LEN - 1)]
        thr = 5.0 / 30.0 + B
        jn = torch.round(thr * FPS).long() - 1
        js = torch.where(tt(jn - 1) > thr, jn - 1, torch.where(tt(jn) > thr, jn, jn + 1))
        op = lambda j: 100.0 - ((tt(j) - B) * 30.0 - 5.0) * 10.0
        jo = torch.round((B + 7.0 / 30.0) * FPS).long() - 1
        ok = lambda j: (op(j) <= 80.0) & (j >= js)
        off = torch.where(ok(jo - 1), jo - 1, torch.where(ok(jo), jo, jo + 1))
        return js.to(tc.dtype), off.to(tc.dtype)

    # ------------------------------------------------------------------ one physics tick
    def _tick(self, action, first):
        n = self.n
        box_prev = self.box_at(self.tick)
        self.tick = self.tick + 1
        t = self.tick
        live = ~self.frozen
        # 1. behaviours: move, collide with the border (and one-way platforms below)
        g = self.gdir[self.gd]
        old = self.pos
        lo = box_prev[:, 0:2] + 13.0
        hi = box_prev[:, 2:4] - 13.0
        # C2 Custom Movement ("horizontal then vertical", 1 px per step), read from the exported runtime:
        # per axis the frame's move d = speed * dt (float64, the engine's own dt) is cut into
        # f = Math.round(|d|) equal sub-steps; the first sub-step that touches a border solid is undone, so the
        # heart stops at the previous sub-step (e.g. 254.1667 when 3 steps of 0.833 px, 255.0 when 2 of 1.25).
        # Whether f is 2 or 3 for 150 px/s depends on dt's float64 jitter (2.4999 vs 2.5001 px).
        dt64 = self.edt[t.long().clamp(0, self.edt.numel() - 1)]
        v64 = self.vel.double()
        vg = (self.vel * g).sum(1).double()
        use_sh = (self.mode > 0) & ((vg - self.vsh).abs() < 1e-3)
        v64 = torch.where(use_sh[:, None], v64 + g.double() * (self.vsh - vg)[:, None], v64)
        disp = v64 * dt64[:, None]
        o64, lo64, hi64 = old.double(), lo.double(), hi.double()
        f = torch.floor(disp.abs() + 0.5).clamp(1, STEP_MAX)
        a = self._step_idx                                                        # 1..STEP_MAX
        p = o64[..., None] + disp[..., None] * (a / f[..., None])
        coll = (a <= f[..., None]) & ((p < lo64[..., None]) | (p > hi64[..., None]))
        hit_any = coll.any(-1)
        back = coll.double().argmax(-1).double()                                  # (a - 1) of the first hit
        stepped = torch.where(hit_any, o64 + disp * (back / f), o64 + disp)
        new = torch.where(live[:, None], stepped.float(), self.pos)
        hit_wall = hit_any & live[:, None]
        # slam ends on the wall it flies into
        # real game: any 1-px step collision (either axis) clears Slammed
        along_wall = hit_wall.any(1)
        if self.count_slam_hits:
            sh = self.slammed & along_wall & self.slamdmg & ((self.vel * g).sum(1) >= 330)
            self.slam_hits += sh.float()
        self.slammed = self.slammed & ~along_wall
        self.vel = torch.where(hit_wall, torch.zeros_like(self.vel), self.vel)
        self.pos = new
        # one-way platforms (blue heart, gravity down/up only). Moving into one from the solid side stops
        # the heart where it was (C2 step collision); riding is decided after input (see below).
        blue = self.mode > 0
        vert = (self.gd == 1) | (self.gd == 3)
        self.on_plat = torch.zeros(n, dtype=torch.bool, device=self.device)
        plat_vel = torch.zeros((n, 2), device=self.device)
        has_plat = (self.haz[..., KIND] == K_PLAT).any(1) & blue & vert & live
        pg = None
        if bool(has_plat.any()):
            geo = self.geometry(t)
            isp = (self.haz[..., KIND] == K_PLAT) & geo["visible"] & has_plat[:, None]
            top, bot = geo["tly"], geo["tly"] + 7.0
            left, right = geo["tlx"], geo["tlx"] + self.haz[..., W]
            pg = (isp, top, bot, left, right, geo["pvx"], geo["pvy"])
            hx, hy, ohy = self.pos[:, 0:1], self.pos[:, 1:2], old[:, 1:2]
            xo = (hx + HEART_HALF > left) & (hx - HEART_HALF < right)
            down = (self.gd == 1)[:, None]
            vy = self.vel[:, 1:2]
            cross_d = down & (hy + HEART_HALF >= top) & (ohy + HEART_HALF < top) & (vy >= geo["pvy"])
            cross_u = ~down & (hy - HEART_HALF <= bot) & (ohy - HEART_HALF > bot) & (vy <= geo["pvy"])
            hitp = isp & xo & (cross_d | cross_u)
            crossed = hitp.any(1)
            # same C2 sub-stepping as the border: stop at the last sub-step before overlapping the platform's solid
            # side (then the riding check below snaps it on when within 0.5 px)
            top_c = torch.where(hitp, top, torch.full_like(top, 1e9)).min(1).values
            bot_c = torch.where(hitp, bot, torch.full_like(bot, -1e9)).max(1).values
            py_ = o64[:, 1:2] + disp[:, 1:2] * (a[None, :] / f[:, 1:2])
            ovl = (a[None, :] <= f[:, 1:2]) & torch.where(down, py_ + HEART_HALF > top_c[:, None].double(),
                                                          py_ - HEART_HALF < bot_c[:, None].double())
            backy = ovl.double().argmax(1).double()
            ystop = (o64[:, 1] + disp[:, 1] * (backy / f[:, 1])).float()
            self.pos[:, 1] = torch.where(crossed, ystop, self.pos[:, 1])
            self.vel[:, 1] = torch.where(crossed, torch.zeros_like(self.vel[:, 1]), self.vel[:, 1])
        # 2. script events (teleport, mode, slam, ...) for this tick
        self._apply_events()
        live = ~self.frozen
        g = self.gdir[self.gd]
        # 3. velocity from input
        d = self.dirs[action]
        red_vel = d * HEART_SPEED
        lat_axis = torch.stack([g[:, 1].abs(), g[:, 0].abs()], 1)       # unit lateral axis
        lat_in = (d * lat_axis).sum(1)
        against = (d * g).sum(1) < 0                                       # pressing opposite gravity
        press = against & ~self.jump_prev if first else torch.zeros_like(against)
        release = ~against & self.jump_prev if first else torch.zeros_like(against)
        self.jump_prev = against
        # riding: within 0.5 px above a platform (gravity side) and not rising away from it
        plat_gap = torch.full((n,), 1e9, device=self.device)
        if pg is not None:
            isp, top, bot, left, right, pvx, pvy = pg
            hx, hy = self.pos[:, 0:1], self.pos[:, 1:2]
            xo = (hx + HEART_HALF > left) & (hx - HEART_HALF < right)
            down = (self.gd == 1)[:, None]
            vy = self.vel[:, 1:2]
            # gap between the heart and each platform's solid side (one-way conditions included)
            gap_d = torch.where(down & (hy + HEART_HALF <= top + 2) & (vy >= pvy), top - (hy + HEART_HALF),
                                torch.full_like(top, 1e9))
            gap_u = torch.where(~down & (hy - HEART_HALF >= bot - 2) & (vy <= pvy), (hy - HEART_HALF) - bot,
                                torch.full_like(top, 1e9))
            gap = torch.where(isp & xo & (self.mode > 0)[:, None], torch.minimum(gap_d, gap_u), torch.full_like(top, 1e9))
            plat_gap = gap.min(1).values
            land = gap <= 0.5
            any_land = land.any(1)
            idx = land.float().argmax(1)
            ar = torch.arange(n, device=self.device)
            snap_y = torch.where(self.gd == 1, top[ar, idx] - 8.05, bot[ar, idx] + 8.05)
            self.pos[:, 1] = torch.where(any_land, snap_y, self.pos[:, 1])
            plat_vel = torch.where(any_land[:, None], torch.stack([pvx[ar, idx], pvy[ar, idx]], 1), plat_vel)
            self.on_plat = any_land
        v = (self.vel * g).sum(1)
        # the border solids still sit where last tick's box put them (the box moves after this)
        wlo = box_prev[:, 0:2] + 13.0
        whi = box_prev[:, 2:4] - 13.0
        wall = torch.where(g.sum(1) > 0, ((whi - self.pos) * g).sum(1), ((self.pos - wlo) * -g).sum(1))
        box = self.box_at(t)
        lo = box[:, 0:2] + 13.0
        hi = box[:, 2:4] - 13.0
        grounded1 = (wall <= 1.0) | self.on_plat | (plat_gap <= 1.0)
        grounded02 = (wall <= 0.2) | self.on_plat | (plat_gap <= 0.2)
        # the game keeps the heart's speed in float64 and picks the gravity band from it, so at band edges
        # (e.g. exactly 15 or 240 px/s on paper) which band applies depends on float64 rounding of dt. A float64
        # copy follows the game's arithmetic; it resyncs whenever other code set the speed (landing, walls, ...).
        sh = torch.where((v.double() - self.vsh).abs() > 1e-3, v.double(), self.vsh)
        sh = torch.where(press & grounded1, sh - JUMP, sh)
        sh = torch.where(release & (sh < -JUMP_CUT), torch.full_like(sh, -JUMP_CUT), sh)
        v = sh.float()
        # no gravity on the frame a jump starts: the real game sets -180 px/s and starts slowing it the
        # next frame (exact-engine farm: -177 after 2 frames, the old sim gave -174)
        # ...but only off the box border: a one-way platform stops counting as solid once the heart rises faster than
        # it (HeartCheckSolid needs dy >= platform dy), so a platform jump gets gravity at once (-174 after 2 frames)
        fall = (~grounded02 | (v < 0)) & ~(press & grounded1 & (wall <= 0.2))
        dt64 = self.edt[t.long().clamp(0, self.edt.numel() - 1)]
        sh = torch.where(fall, torch.minimum(sh + gravity_band64(sh) * dt64, self.maxfall.double()), sh)
        self.vsh = sh
        v = sh.float()
        # resting within 0.2 px of the floor stops gravity but not the heart: the real game keeps the speed it
        # had and creeps the last fraction of a pixel until it touches (checked in the browser traces)
        on_p = self.on_plat & ~(press & grounded1)
        v = torch.where(on_p, (plat_vel * g).sum(1), v)
        blue_vel = g * v[:, None] + lat_axis * (lat_in * HEART_SPEED)[:, None] + \
            torch.where(on_p[:, None], plat_vel * lat_axis, torch.zeros_like(plat_vel))
        # slams: the real game keeps applying normal blue physics (constant MaxFallSpeed since g=0 at
        # >=240 px/s) and lateral input, so the heart can steer sideways while it flies (checked in the browser)
        vel = torch.where((self.mode > 0)[:, None], blue_vel, red_vel)
        self.vel = torch.where(live[:, None], vel, torch.zeros_like(vel))
        # 4. box clamp
        self.pos = torch.where(live[:, None], self.pos.clamp(min=lo, max=hi), self.pos)
        # 5. damage
        self._resolve_aims(t)
        geo = self.geometry(t)
        moving = (self.vel != 0).any(1)
        color = self.haz[..., COLOR]
        harm = geo["active"] & ((color == WHITE) | ((color == BLUE) & moving[:, None])
                                | ((color == ORANGE) & ~moving[:, None]))
        c, s = torch.cos(geo["a"]), torch.sin(geo["a"])
        px, py = self.pos[:, 0:1] - geo["cx"], self.pos[:, 1:2] - geo["cy"]
        lxx, lyy = c * px + s * py, -s * px + c * py
        reach = HIT_HALF * (c.abs() + s.abs())  # the 4x4 square's extent along a rotated axis
        touch = (lxx.abs() <= geo["hw"] + reach) & (lyy.abs() <= geo["hh"] + reach)
        gate = (t - self.last_hit) >= 2
        hit = (harm & touch).any(1) & gate & live
        self.last_hit = torch.where(hit, t, self.last_hit)
        self.hits += hit.float()
        self._geo = geo
        return hit

    def step(self, action):
        action = action.to(self.device).long()
        if self.act_noise > 0:
            flip = torch.rand(action.shape, device=self.device) < self.act_noise
            action = torch.where(flip, torch.randint_like(action, N_ACTIONS), action)
        h0 = self.hits.clone()
        for i in range(2):
            self._tick(action, first=(i == 0))
        self.last_action = action
        gained = self.hits - h0
        reward = -self.hit_penalty * gained + self.alive_bonus
        done = (self.tick >= self.ep_len) | (self.hits >= self.max_hits)
        info = None
        if bool(done.any()):
            info = dict(hits=self.hits[done].clone(), survived=(self.tick[done] >= self.ep_len[done]).clone(),
                        length=self.tick[done].clone(), episode=self.ep[done].clone(), gen=self.ep_gen[done].clone())
            obs = self.observe()
            self._reset_mask(done)
            obs = torch.where(done[:, None], self.observe(), obs)
            return obs, reward, done, info
        return self.observe(), reward, done, info

    # ------------------------------------------------------------------ observation
    def observe(self):
        t = self.tick
        geo = self.geometry(t)
        prev = self.geometry(t - 2)
        cx, cy, pcx, pcy = geo["cx"], geo["cy"], prev["cx"], prev["cy"]
        if self.obs_jitter > 0:
            # fresh noise each decision; the previous position reuses last decision's noise, so the speed the agent
            # infers is consistent with the positions it saw (no sub-pixel timing to memorise)
            j = (torch.rand((2,) + cx.shape, device=cx.device) * 2 - 1) * self.obs_jitter
            last = self._jit if (self._jit is not None and self._jit.shape == j.shape) else torch.zeros_like(j)
            cx, cy, pcx, pcy = cx + j[0], cy + j[1], pcx + last[0], pcy + last[1]
            self._jit = j
        return build_obs(self.k, self.pos, self.vel, self.mode, self.gd, self.frozen, self.slammed, self.jump_prev,
                         self.last_action, self.box_at(t), cx, cy, geo["hw"], geo["hh"], geo["a"],
                         geo["visible"], geo["active"], self.haz[..., KIND], self.haz[..., COLOR],
                         pcx, pcy, prev["visible"])


GDIR_ = GDIR


def build_obs(k, pos, vel, mode, gd, frozen, slammed, jump_prev, last_action, box, cx, cy, hw, hh, a,
              visible, active, kind, color, pcx, pcy, pvis):
    """Observation from what is on screen now (and 2 frames ago, for velocities). Shared by the simulator
    and the real-game adapter, so both produce identical inputs. Shapes: per-env [n], objects [n, M]."""
    n, dev = pos.shape[0], pos.device
    gdir = GDIR_.to(dev)
    L, T, R, B = box.unbind(1)
    bw, bh = (R - L).clamp_min(1), (B - T).clamp_min(1)
    hx, hy = pos[:, 0], pos[:, 1]
    g = gdir[gd]
    wall = torch.where(g.sum(1) > 0, ((box[:, 2:4] - 13.0 - pos) * g).sum(1),
                       ((pos - box[:, 0:2] - 13.0) * -g).sum(1))
    # standing on something (border or a platform under the heart), from geometry only
    isp = (kind == K_PLAT) & visible
    xo = (hx[:, None] + HEART_HALF > cx - hw) & (hx[:, None] - HEART_HALF < cx + hw)
    gap_d = (cy - hh) - (hy[:, None] + HEART_HALF)
    gap_u = (hy[:, None] - HEART_HALF) - (cy + hh)
    gap = torch.where((gd == 1)[:, None], gap_d, torch.where((gd == 3)[:, None], gap_u, torch.full_like(gap_d, 1e9)))
    on_plat = (isp & xo & (gap >= -1.0) & (gap <= 1.0)).any(1)
    grounded = ((wall <= 1.0) | on_plat) & (mode > 0)
    heart = torch.stack([(hx - L) / bw * 2 - 1, (hy - T) / bh * 2 - 1, bw / 320, bh / 240,
                         (hx - 320) / 320, (hy - 300) / 180,
                         (hx - L - 13) / 100, (R - 13 - hx) / 100, (hy - T - 13) / 100, (B - 13 - hy) / 100,
                         vel[:, 0] / 300, vel[:, 1] / 300, mode,
                         (wall.clamp(0, 100) / 100) * mode, on_plat.float() * mode, frozen.float(),
                         grounded.float(), slammed.float(), jump_prev.float(),
                         (vel != 0).any(1).float(), torch.zeros_like(hx), torch.zeros_like(hx)], 1)
    heart = torch.cat([heart, torch.nn.functional.one_hot(gd.long(), 4).float() * mode[:, None],
                       torch.nn.functional.one_hot(last_action.long(), N_ACTIONS).float()], 1)
    # nearest visible objects (signed distance from the heart centre to each oriented rectangle)
    c, s = torch.cos(a), torch.sin(a)
    px, py = hx[:, None] - cx, hy[:, None] - cy
    lx, ly = c * px + s * py, -s * px + c * py
    qx, qy = lx.abs() - hw, ly.abs() - hh
    sd = torch.sqrt(qx.clamp_min(0) ** 2 + qy.clamp_min(0) ** 2) + torch.maximum(qx, qy).clamp_max(0)
    sd = torch.where(visible, sd, torch.full_like(sd, 1e5))
    kk = min(k, sd.shape[1])
    # rank by distance (to 0.001 px), ties broken by the object's centre, so equally near objects (mirrored bones,
    # blaster pairs) get the same slots whatever order the simulator or the real game lists them in
    q = torch.round(sd.double().clamp(max=2e4) * 1000).long()
    cxq = torch.round((cx.double() + 8192) * 4).long().clamp(0, 65535)
    cyq = torch.round((cy.double() + 8192) * 4).long().clamp(0, 65535)
    _, idx = torch.topk(q * (1 << 32) + cxq * (1 << 16) + cyq, kk, dim=1, largest=False)
    near = torch.gather(sd, 1, idx)
    take = lambda x: torch.gather(x, 1, idx)
    valid = (near < 1e4).float()
    vx = (take(cx) - take(pcx)) * (FPS / 2)
    vy = (take(cy) - take(pcy)) * (FPS / 2)
    newly = take(pvis.float()) < 0.5  # just appeared: no velocity yet
    vx, vy = torch.where(newly, torch.zeros_like(vx), vx), torch.where(newly, torch.zeros_like(vy), vy)
    kd = take(kind).long().clamp(0, N_KINDS - 1)
    col = take(color).long().clamp(0, 2)
    aa = take(a)
    per_slot = 22
    feats = torch.cat([
        torch.stack([((take(cx) - hx[:, None]) / 200).clamp(-3, 3),
                     ((take(cy) - hy[:, None]) / 200).clamp(-3, 3),
                     (take(hw) / 200).clamp_max(2.5), (take(hh) / 200).clamp_max(2.5),
                     torch.cos(aa), torch.sin(aa), (vx / 300).clamp(-4, 4), (vy / 300).clamp(-4, 4),
                     (take(lx) / 200).clamp(-3, 3), (take(ly) / 200).clamp(-3, 3),
                     (near / 200).clamp(-1, 3), take(active.float())], -1),
        torch.nn.functional.one_hot(kd, N_KINDS).float(),
        torch.nn.functional.one_hot(col, 3).float(),
        valid[..., None]], -1) * valid[..., None]
    if kk < k:
        feats = torch.cat([feats, torch.zeros((n, k - kk, per_slot), device=dev)], 1)
    return torch.cat([heart, feats.reshape(n, -1)], 1)
