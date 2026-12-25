"""Engine farm: many copies of the real Bad Time Simulator engine (the pinned C2 export, unmodified),
stepped in lockstep, one decision (2 frames) at a time, without drawing.

Each copy is its own headless browser context (own renderer process, so copies run on separate cores).
The game ticks with drawing skipped (the runtime's background tick), and per decision each copy returns
only what the agent sees (bridge.js lean()). Observations are built in one batch by the same
build_obs the simulator uses, with the same rounding, so a policy sees identical inputs.

  farm = EngineFarm(n=12); farm.start()
  obs = farm.reset([("sans_bonegap1", 0), ...])          # one (attack, seed) per copy
  obs, hits, done = farm.step(actions)                     # actions: [n] long
  farm.close()
  python -m sans_arena.real_game.farm --ckpt checkpoints/bt-e_stage1.pt --copies 12 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from ..agent import load_agent
from ..btsim.script import K_BONE, K_STAB, K_WARN, K_SKULL, K_BEAM, K_PLAT
from ..btsim.sim import build_obs, DIRS, GDIR
from .session import ATTACKS, EXPORT_DIR, _Handler, _Server, verify_and_map
from . import splits

ARGS = ["--disable-gpu", "--disable-webgl", "--mute-audio", "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows"]


REAL_KIND = {"BoneV": K_BONE, "BoneH": K_BONE, "BoneStabV": K_STAB, "BoneStabH": K_STAB,
             "BoneStabWarn": K_WARN, "Platform1": K_PLAT, "GasterBlastHit": K_BEAM, "GasterBlaster": K_SKULL}
ANG_TO_GD = {0: 0, 90: 1, 180: 2, 270: 3}


class EngineFarm:
    def __init__(self, n, k_near=24, browsers=1, browser_path=None, fresh=False, video=False):
        """video=True: WebGL on (the game tints blue/orange bones with a WebGL effect) and the real 92 HP."""
        self.video = video
        self.sync_rnd = False   # True: script RND gets its own stream (matches the simulator; see bridge.js)
        self.n, self.k = n, k_near
        self.n_browsers = max(1, min(browsers, n))
        self.browser_path = browser_path   # None: playwright's own Chromium
        self.meta = verify_and_map()
        self.bridge = Path(__file__).with_name("bridge.js").read_text(encoding="utf-8")
        self.loop = asyncio.new_event_loop()
        self.pages = []
        self.last_action = torch.zeros(n, dtype=torch.long)
        self.jump_prev = torch.zeros(n, dtype=torch.bool)
        self.prev = [dict() for _ in range(n)]   # uid -> (cx, cy, visible) at the previous decision
        self.job = [None] * n
        # fresh: reload a copy before each new fight (slower; reuse was checked bit-exact against fresh
        # pages on 69 fights once begin() resets LastDamageTime, so it is off by default)
        self.fresh = fresh
        self.used = [False] * n

    # ---------------------------------------------------------------- lifecycle
    def run(self, coro):
        return self.loop.run_until_complete(coro)

    def gather(self, coros):
        async def g():
            return await asyncio.gather(*coros)
        return self.run(g())

    def start(self):
        self.server = _Server(("127.0.0.1", 0), functools.partial(_Handler, directory=str(EXPORT_DIR)))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.run(self._start())
        return self

    async def _start(self):
        from playwright.async_api import async_playwright
        self.pw = await async_playwright().start()
        kw = dict(headless=True, args=[x for x in ARGS if x not in ("--disable-gpu", "--disable-webgl")]
                  + ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if self.video else ARGS)
        if self.browser_path:
            kw["executable_path"] = self.browser_path
        self.browsers = [await self.pw.chromium.launch(**kw) for _ in range(self.n_browsers)]
        sem = asyncio.Semaphore(8)   # loading many copies at once starves the loopback server

        async def one(i):
            async with sem:
                return await self._new_page(self.browsers[i % self.n_browsers])
        self.pages = await asyncio.gather(*[one(i) for i in range(self.n)])

    async def _new_page(self, browser):
        port = self.server.server_port
        ctx = await browser.new_context(viewport={"width": 640, "height": 480}, service_workers="block")

        async def route(r):
            if r.request.url.startswith(f"http://127.0.0.1:{port}/"):
                await r.continue_()
            else:
                await r.abort()
        await ctx.route("**/*", route)
        page = await ctx.new_page()
        await page.goto(f"http://127.0.0.1:{port}/index.html")
        await page.wait_for_function("typeof cr_getC2Runtime==='function'&&cr_getC2Runtime()?.ba?.name==='MainMenu'",
                                     polling=100, timeout=60000)
        await page.wait_for_function("i=>JSON.stringify(cr_getC2Runtime().p[i].d[0].Fb()).includes('sans_spare')",
                                     arg=self.meta["types"]["AttackList"], timeout=60000)
        await page.evaluate("async()=>{await Promise.all(cr_getC2Runtime().Wg.map(image=>image.decode()));}")
        await page.evaluate(self.bridge)
        await page.evaluate("m=>realBridge.init(m)", self.meta)
        await page.evaluate("k=>realBridge.initLean(k)", REAL_KIND)
        return page

    def close(self):
        async def _close():
            for b in self.browsers:
                await b.close()
            await self.pw.stop()
        try:
            self.run(_close())
        finally:
            self.server.shutdown()
            self.server.server_close()

    # ---------------------------------------------------------------- stepping
    def reset(self, jobs, idx=None):
        """Start (attack, seed) jobs on copies idx (default all). Returns obs for all copies."""
        idx = list(range(self.n)) if idx is None else list(idx)
        if self.fresh:
            stale = [i for i in idx if self.used[i]]
            if stale:
                async def renew(i):
                    await self.pages[i].context.close()
                    self.pages[i] = await self._new_page(self.browsers[i % self.n_browsers])
                self.gather([renew(i) for i in stale])
        if not hasattr(self, "hp"):
            self.hp = [(None, 0.0)] * self.n
        for i in idx:
            self.used[i] = True
            self.hp[i] = (None, 0.0)
        outs = self.gather([self.pages[i].evaluate("a=>realBridge.startLean(a[0],a[1],a[2],a[3])", list(j) + [self.video, self.sync_rnd])
                            for i, j in zip(idx, jobs)])
        for i, j, o in zip(idx, jobs, outs):
            self.job[i] = j
            self.prev[i] = {}
            self.last_action[i] = 0
            self.jump_prev[i] = False
            self._cur[i] = o
        return self.observe()

    @property
    def _cur(self):
        if not hasattr(self, "_c"):
            self._c = [None] * self.n
        return self._c

    def step(self, actions, idx=None):
        """Advance copies idx (default all) by one decision. Returns (obs [n], hits [n], ended [n]);
        copies not stepped report 0 hits and ended False."""
        idx = list(range(self.n)) if idx is None else list(idx)
        acts = actions.tolist() if torch.is_tensor(actions) else list(actions)
        outs = self.gather([self.pages[i].evaluate("a=>realBridge.step(a)", int(acts[i])) for i in idx])
        hits = torch.zeros(self.n)
        ended = torch.zeros(self.n, dtype=torch.bool)
        for i, o in zip(idx, outs):
            a = int(acts[i])
            self.prev[i] = self._objs(self._cur[i])
            # like the simulator: pressing against gravity as it is after the step (a slam can flip it)
            g = GDIR[ANG_TO_GD.get(int(round(o["h"][5])) % 360, 1)]
            self.jump_prev[i] = (DIRS[a][0] * float(g[0]) + DIRS[a][1] * float(g[1])) < 0
            self.last_action[i] = a
            self._cur[i] = o
            hits[i] = o["hits"]
            ended[i] = bool(o["ended"])
            self.hp[i] = (o.get("died"), float(o.get("hp_lost", 0)) + float(o.get("kr", 0)))
        return self.observe(), hits, ended

    @staticmethod
    def _objs(c):
        o = c["o"]
        return {o[j]: (o[j + 2], o[j + 3], o[j + 9]) for j in range(0, len(o), 10)}

    def observe(self):
        """build_obs for every copy, each with exactly its own object list.
        Padding copies to a common object count is NOT used: it can reorder equally near objects and
        change the policy's move (seen once in 69 fights)."""
        return torch.cat([self._observe([i]) for i in range(self.n)])

    def _observe(self, ids):
        cur = [self._cur[i] for i in ids]
        prevs = [self.prev[i] for i in ids]
        n = len(ids)
        M = max(1, max(len(c["o"]) // 10 for c in cur))
        arr = np.zeros((n, M, 10), np.float64)
        valid = np.zeros((n, M), bool)
        pc = np.zeros((n, M, 2), np.float64)
        pv = np.zeros((n, M), bool)
        H = np.zeros((n, 7), np.float64)
        Z = np.zeros((n, 4), np.float64)
        for i, c in enumerate(cur):
            m = len(c["o"]) // 10
            if m:
                a = np.asarray(c["o"], np.float64).reshape(m, 10)
                arr[i, :m] = a
                valid[i, :m] = True
                pr = prevs[i]
                for r in range(m):
                    p = pr.get(c["o"][r * 10])
                    if p is not None and p[2]:
                        pc[i, r] = p[:2]
                        pv[i, r] = True
            H[i] = c["h"]
            Z[i] = c["z"]
        gd = torch.tensor([ANG_TO_GD.get(int(round(h[5])) % 360, 1) for h in H], dtype=torch.long)
        f = lambda x: torch.as_tensor(x, dtype=torch.float32)
        return build_obs(
            self.k, f(H[:, 0:2]), f(H[:, 2:4]), f((H[:, 4] == 1).astype(np.float32)), gd,
            torch.zeros(n, dtype=torch.bool), torch.as_tensor(H[:, 6] > 0), self.jump_prev[ids].clone(),
            self.last_action[ids].clone(), f(Z),
            f(arr[..., 2]), f(arr[..., 3]), f(arr[..., 4]), f(arr[..., 5]), f(arr[..., 6]),
            torch.as_tensor((arr[..., 9] > 0) & valid), torch.as_tensor(arr[..., 8] > 0), f(arr[..., 1]),
            f(arr[..., 7]), f(pc[..., 0]), f(pc[..., 1]), torch.as_tensor(pv))


@torch.no_grad()
def evaluate(farm, agent, jobs, greedy=True, max_steps=2000, log=None, record=None):
    """Play every (attack, seed) job once on the farm; returns list of dicts, one per job.
    record (dict, optional): filled with job -> dict(obs [T, D], act [T], hits [T]) per decision."""
    queue = list(jobs)
    n = farm.n
    first = queue[:n]
    queue = queue[n:]
    active = [True] * len(first) + [False] * (n - len(first))
    obs = farm.reset(first + [first[0]] * (n - len(first)))
    hits = [0] * n
    steps = [0] * n
    first_hit = [None] * n
    results = []
    while any(active):
        idx = [i for i in range(n) if active[i]]
        a = agent.act(obs, greedy=greedy)
        if record is not None:
            for i in idx:
                r_ = record.setdefault(tuple(farm.job[i]), dict(obs=[], act=[], hits=[]))
                r_["obs"].append(obs[i].clone()); r_["act"].append(int(a[i]))
        obs, h, ended = farm.step(a, idx)
        if record is not None:
            for i in idx:
                record[tuple(farm.job[i])]["hits"].append(int(h[i]))
        restart = []
        for i in idx:
            steps[i] += 1
            if h[i] > 0:
                hits[i] += int(h[i])
                first_hit[i] = first_hit[i] if first_hit[i] is not None else steps[i]
            if ended[i] or steps[i] >= max_steps:
                atk, seed = farm.job[i]
                died, lost = farm.hp[i]
                # survived: a real 92-HP player would end the attack alive; hp_lost counts pending KR too
                r = dict(attack=atk, seed=seed, hits=hits[i], first_hit=first_hit[i], steps=steps[i],
                         survived=died is None, hp_lost=round(lost, 3))
                results.append(r)
                if log:
                    log(r)
                if queue:
                    restart.append((i, queue.pop(0)))
                else:
                    active[i] = False
                hits[i], steps[i], first_hit[i] = 0, 0, None
        if restart:
            obs = farm.reset([j for _, j in restart], [i for i, _ in restart])
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--copies", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--browsers", type=int, default=1)
    p.add_argument("--attacks", nargs="+", default=["all"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", default="results/farm_play.json")
    p.add_argument("--fresh", action="store_true", help="reload each copy before every fight (slower)")
    p.add_argument("--split", choices=["val69", "val49", "locked"], default=None,
                   help="named fight set from splits.py (overrides --attacks/--seeds)")
    p.add_argument("--locked-reason", default=None,
                   help="required with --split locked: why this checkpoint is a final candidate")
    a = p.parse_args()
    if a.split == "locked":
        if not a.locked_reason:
            p.error("--split locked needs --locked-reason (the locked set is for final candidates only)")
        prev = splits.locked_uses(a.ckpt)
        if prev:
            print(f"NOTE: {a.ckpt} was already scored on the locked set {len(prev)}x (last {prev[-1]['time_utc']})")
    elif a.split is None and set(a.seeds) & set(splits.LOCKED_SEEDS):
        p.error("--seeds overlaps the locked test seeds; use --split locked --locked-reason ...")
    agent, k = load_agent(a.ckpt)
    torch.set_num_threads(2)
    attacks = [x for x in ATTACKS if x != "sans_spare"] if a.attacks == ["all"] else a.attacks
    jobs = splits.jobs(a.split) if a.split else [(atk, s) for s in a.seeds for atk in attacks]
    t0 = time.time()
    farm = EngineFarm(a.copies, k_near=k, browsers=a.browsers, fresh=a.fresh).start()
    t1 = time.time()
    try:
        res = evaluate(farm, agent, jobs, log=lambda r: print(json.dumps(r), flush=True))
    finally:
        farm.close()
    t2 = time.time()
    dec = sum(r["steps"] for r in res)
    summary = dict(ckpt=a.ckpt, split=a.split,
                   survival_rate=round(float(np.mean([r["survived"] for r in res])), 3),
                   mean_hits=round(float(np.mean([r["hits"] for r in res])), 3),
                   mean_hp_lost=round(float(np.mean([r["hp_lost"] for r in res])), 3),
                   no_hit_rate=round(float(np.mean([r["hits"] == 0 for r in res])), 3), runs=len(res),
                   startup_s=round(t1 - t0, 1), play_s=round(t2 - t1, 1), decisions_per_s=round(dec / (t2 - t1)),
                   results=sorted(res, key=lambda r: (r["attack"], r["seed"])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1))
    if a.split == "locked":
        splits.log_locked(a.ckpt, a.locked_reason, summary)
    print(json.dumps({k_: v for k_, v in summary.items() if k_ != "results"}))


if __name__ == "__main__":
    main()
