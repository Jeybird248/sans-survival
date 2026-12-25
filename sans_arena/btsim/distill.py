"""Teach the no-look-ahead agent by copying the look-ahead teacher (teacher.py), DAgger style.

Default (--mode corrective), each round:
  1. the student plays from states it reached itself (with random slips and a nudge of up to 1 px);
  2. from each, it plays greedily for 1.5 s; where it gets hit, the teacher searches 2 s ahead for a
     better line, and its moves up to just past the student's hit become labels;
  3. train: copy the teacher on those labels, and stay close to the starting policy (KL) on the states
     the student already handled cleanly, so good habits are not overwritten.
(--mode full copies the teacher everywhere; it made the student worse in the first L4 run.)
Checkpoints use train.py's format (best.pt / latest.pt), so agent.load_agent and train.py --init-from
work unchanged.

  python -m sans_arena.btsim.distill --run-dir runs/distill --max-minutes 35 --init-from checkpoints/bt-e_stage1.pt
"""
import argparse
import csv
import json
import os
import signal
import time

import numpy as np
import torch
import torch.nn as nn

from ..agent import Agent
from .bank import make_bank, eval_bank, TRAIN_POOL
from .sim import BTArena, N_ACTIONS
from .teacher import plan, take, raw_step, state_tensors
from .train import evaluate, by_attack


def cat_envs(envs):
    o = take(envs[0], torch.arange(envs[0].n, device=envs[0].device))
    for k in state_tensors(envs[0]):
        setattr(o, k, torch.cat([getattr(e, k) for e in envs], 0))
    o.n = sum(e.n for e in envs)
    return o


@torch.no_grad()
def student_starts(agent, bank, n, device, k_near, gen, act_noise, nudge):
    """Let the student play n random bank episodes; snapshot each at a random point."""
    env = BTArena(n, device, k_near=k_near, max_hits=10 ** 9)
    env.set_bank(*bank)
    nb = bank[0].shape[0]
    obs = env.reset_fixed(torch.randint(0, nb, (n,), device=device, generator=gen))
    steps = ((env.ep_len / 2).floor() - 2).clamp_min(1)
    at = (torch.rand(n, device=device, generator=gen) * steps).long()
    snaps, got = [], torch.zeros(n, dtype=torch.bool, device=device)
    for t in range(int(at.max()) + 1):
        now = (at == t) & ~got
        if bool(now.any()):
            idx = now.nonzero().flatten()
            snaps.append(take(env, idx))
            got |= now
        if bool(got.all()):
            break
        a = agent.act(obs, greedy=False)
        if act_noise > 0:
            flip = torch.rand(n, device=device, generator=gen) < act_noise
            a = torch.where(flip, torch.randint(0, N_ACTIONS, (n,), device=device, generator=gen), a)
        raw_step(env, a)
        obs = env.observe()
    s = cat_envs(snaps)
    if nudge > 0:  # sim/real differ by fractions of a pixel: practise from slightly-off positions
        s.pos = s.pos + (torch.rand(s.pos.shape, device=device, generator=gen) * 2 - 1) * nudge
    return s


def fresh_starts(bank, n, device, k_near, gen):
    env = BTArena(n, device, k_near=k_near, max_hits=10 ** 9)
    env.set_bank(*bank)
    env.reset_fixed(torch.randint(0, bank[0].shape[0], (n,), device=device, generator=gen))
    return env


@torch.no_grad()
def label(starts, beam, chunk, w_clear, policy=None, gamma=0.99):
    """Teacher plans from every start (guided by `policy`); replay and return (obs, actions, value targets =
    -discounted future hits along the teacher's path, teacher hits per start)."""
    O, A, R, H = [], [], [], []
    for c in range(0, starts.n, chunk):
        sub = take(starts, torch.arange(c, min(c + chunk, starts.n), device=starts.device))
        acts, hits = plan(sub, beam=beam, w_clear=w_clear, policy=policy)
        rep = take(sub, torch.arange(sub.n, device=sub.device))
        obs, oks, gains = [], [], []
        for k in range(acts.shape[1]):
            a = acts[:, k]
            ok = a >= 0
            if not bool(ok.any()):
                break
            obs.append(rep.observe())
            oks.append(ok)
            gains.append(raw_step(rep, a.clamp_min(0)) * ok)
        ret = torch.zeros(sub.n, device=sub.device)
        rets = [None] * len(gains)
        for k in reversed(range(len(gains))):
            ret = -gains[k] + gamma * ret
            rets[k] = ret
        for k, (o, ok, r) in enumerate(zip(obs, oks, rets)):
            O.append(o[ok])
            A.append(acts[:, k][ok])
            R.append(r[ok])
        H.append(hits)
    return torch.cat(O), torch.cat(A), torch.cat(R), torch.cat(H)


@torch.no_grad()
def corrective(agent, starts, beam, chunk, w_clear, horizon, extra, gamma=0.99):
    """Intervention-style labels. The student plays greedily for `horizon` steps from each start; where it
    gets hit, the teacher plans (horizon + extra steps, guided by the student) and, if it does better, its
    moves up to just past the student's first hit become labels. States the student handled cleanly are
    returned as anchors (keep behaving as now), so good habits are not overwritten by the teacher's
    arbitrary choices among equally safe moves."""
    dev = starts.device
    n = starts.n
    remaining = ((starts.ep_len - starts.tick) / 2).ceil().long()
    sim = take(starts, torch.arange(n, device=dev))
    hits = torch.zeros(n, device=dev)
    first = torch.full((n,), horizon, dtype=torch.long, device=dev)
    s_obs, s_ok = [], []
    for k in range(horizon):
        ok = remaining > k
        if not bool(ok.any()):
            break
        o = sim.observe()
        s_obs.append(o); s_ok.append(ok)
        g = raw_step(sim, agent.act(o, greedy=True)) * ok
        first = torch.where((g > 0) & (first == horizon), torch.full_like(first, k), first)
        hits += g
    bad = hits > 0
    anchors = torch.cat([o[ok & ~bad] for o, ok in zip(s_obs, s_ok)]) if s_obs else None
    O, A = [], []
    fixed = torch.zeros(0, device=dev)
    th_all = []
    bidx = bad.nonzero().flatten()
    for c in range(0, bidx.numel(), chunk):
        ids = bidx[c:c + chunk]
        sub = take(starts, ids)
        acts, th = plan(sub, beam=beam, w_clear=w_clear, policy=agent, max_steps=horizon + extra)
        th_all.append(th)
        better = th < hits[ids]
        rep = take(sub, torch.arange(sub.n, device=dev))
        lim = (first[ids] + 2).clamp_max(horizon)
        for k in range(min(acts.shape[1], horizon)):
            a = acts[:, k]
            ok = (a >= 0) & better & (k < lim)
            if not bool(((a >= 0) & (k < lim)).any()):
                break
            o = rep.observe()
            O.append(o[ok]); A.append(a[ok])
            raw_step(rep, a.clamp_min(0))
        fixed = torch.cat([fixed, better.float()])
    th_all = torch.cat(th_all) if th_all else torch.zeros(0, device=dev)
    stats = dict(student_bad=round(float(bad.float().mean()), 3), student_hits=round(float(hits.mean()), 3),
                 teacher_fix=round(float(fixed.mean()), 3) if fixed.numel() else 0.0,
                 teacher_hits=round(float(th_all.mean()), 3) if th_all.numel() else 0.0)
    o_t = torch.cat(O) if O else None
    a_t = torch.cat(A) if A else None
    return o_t, a_t, anchors, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-minutes", type=float, default=35)
    p.add_argument("--init-from", default="")
    p.add_argument("--k-near", type=int, default=24)
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 512, 256])
    p.add_argument("--beam", type=int, default=96)
    p.add_argument("--no-guide", action="store_true", help="teacher searches without the student's value/path")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--w-clear", type=float, default=0.02)
    p.add_argument("--chunk", type=int, default=16, help="start states planned together (GPU memory)")
    p.add_argument("--starts", type=int, default=96, help="start states per round")
    p.add_argument("--fresh-frac", type=float, default=0.25)
    p.add_argument("--act-noise", type=float, default=0.05)
    p.add_argument("--nudge", type=float, default=1.0)
    p.add_argument("--k-max", type=int, default=2)
    p.add_argument("--bank-size", type=int, default=1024)
    p.add_argument("--buffer", type=int, default=1_500_000)
    p.add_argument("--epochs", type=float, default=2.0, help="passes over new data's worth of samples per round")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--eval-minutes", type=float, default=8)
    p.add_argument("--eval-seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="corrective", choices=["corrective", "full"],
                   help="corrective: label only where the student gets hit (default); full: copy the teacher everywhere")
    p.add_argument("--horizon", type=int, default=45, help="corrective: student look window, decisions (1.5 s)")
    p.add_argument("--extra", type=int, default=15, help="corrective: teacher plans this much past the window")
    p.add_argument("--w-anchor", type=float, default=1.0, help="corrective: weight of staying close to the starting policy")
    p.add_argument("--anchor-buffer", type=int, default=1_000_000)
    p.add_argument("--anchor-from", default="",
                   help="corrective: anchor to this checkpoint's policy instead of the starting one")
    p.add_argument("--final-p", type=float, default=0.0,
                   help="share of bank episodes that are sans_final; start states are then spread over the attack")
    p.add_argument("--final-span", type=int, default=4000, help="sans_final pieces start this many ticks before the end")
    p.add_argument("--final-slack", type=float, default=0.03,
                   help="best_final.pt may trail the best overall eval no-hit rate by at most this much")
    args = p.parse_args()
    dev = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.run_dir, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    probe = BTArena(1, dev, k_near=args.k_near)
    agent = Agent(probe.obs_dim, tuple(args.hidden), n_actions=N_ACTIONS).to(dev)
    agent.env_kw = dict(k_near=args.k_near, sim="btsim")
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    state = dict(step=0, it=0, best=-1.0, history=[], bank_round=0, labels=0)
    ckpt = os.path.join(args.run_dir, "latest.pt")
    buf_o = buf_a = buf_r = None
    if os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location=dev, weights_only=False)
        agent.load_state_dict(blob["agent"]); opt.load_state_dict(blob["opt"]); state = blob["state"]
        print(f"resumed at round {state['it']}", flush=True)
    elif args.init_from and os.path.exists(args.init_from):
        blob = torch.load(args.init_from, map_location=dev, weights_only=False)
        agent.load_state_dict(blob["agent"])
        print(f"warm start from {args.init_from}", flush=True)

    def save(name="latest.pt"):
        tmp = os.path.join(args.run_dir, name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), state=state, args=vars(args),
                        obs_dim=probe.obs_dim), tmp)
        os.replace(tmp, os.path.join(args.run_dir, name))

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    ev_bank, ev_names = eval_bank(args.eval_seeds, attacks=TRAIN_POOL, final=args.final_p > 0)
    mpath = os.path.join(args.run_dir, "metrics.csv")
    new = not os.path.exists(mpath)
    mf = open(mpath, "a", newline="")
    w = csv.writer(mf)
    if new:
        w.writerow(["round", "wall_s", "labels", "teacher_hits", "teacher_clean", "loss", "acc", "eval_perfect", "eval_hits"])
    import copy
    ref = copy.deepcopy(agent).eval()          # the starting policy: anchor for states the student already handles
    if args.anchor_from:
        ref.load_state_dict(torch.load(args.anchor_from, map_location=dev, weights_only=False)["agent"])
        print(f"anchor policy from {args.anchor_from}", flush=True)
    for q in ref.parameters():
        q.requires_grad_(False)
    buf_x = None                               # anchor observations

    def run_eval(row):
        eh, _ = evaluate(agent, ev_bank, ev_names, dev, args.k_near)
        row["eval_perfect"] = round(float((eh == 0).float().mean()), 4)
        row["eval_hits"] = round(float(eh.mean()), 3)
        with open(os.path.join(args.run_dir, "eval_by_attack.json"), "w") as f:
            json.dump(dict(round=state["it"], overall=row["eval_perfect"], attacks=by_attack(eh, ev_names)), f, indent=1)
        if row["eval_perfect"] > state["best"]:
            state["best"] = row["eval_perfect"]
            save("best.pt")
        fh = by_attack(eh, ev_names).get("final", {}).get("hits")   # as in train.py: fewest sans_final hits
        row["final_hits"] = fh
        if fh is not None and fh < state.get("best_final", float("inf")) \
                and row["eval_perfect"] >= state["best"] - args.final_slack:
            state["best_final"] = fh
            save("best_final.pt")

    t0, t_eval = time.time(), time.time()
    if state["it"] == 0:                       # score the starting point in this same eval, before any training
        row0 = dict(round=0, wall_s=0, labels=0, teacher_hits="", teacher_clean="", loss="", acc="",
                    eval_perfect="", eval_hits="")
        run_eval(row0)
        print(json.dumps(row0), flush=True)
        row0.pop("final_hits", None)
        w.writerow(list(row0.values())); mf.flush()
    while not stop["flag"] and time.time() - t0 < args.max_minutes * 60:
        r0 = time.time()
        bank, names = make_bank(args.bank_size, 5000 + state["it"], None, attacks=TRAIN_POOL, k_max=args.k_max,
                                final_p=args.final_p, final_span=args.final_span)
        bank = tuple(torch.as_tensor(x, device=dev) for x in bank)
        extra = {}
        if args.mode == "corrective":
            starts = student_starts(agent, bank, args.starts, dev, args.k_near, gen, args.act_noise, args.nudge)
            o, a, anc, extra = corrective(agent, starts, args.beam, args.chunk, args.w_clear, args.horizon, args.extra)
            if anc is not None and anc.shape[0]:
                buf_x = anc if buf_x is None else torch.cat([buf_x, anc])[-args.anchor_buffer:]
            th = None
        else:
            nf = int(args.starts * args.fresh_frac) if state["it"] > 0 or args.init_from else args.starts
            parts = []
            if nf > 0:
                parts.append(fresh_starts(bank, nf, dev, args.k_near, gen))
            if args.starts - nf > 0:
                parts.append(student_starts(agent, bank, args.starts - nf, dev, args.k_near, gen, args.act_noise, args.nudge))
            starts = cat_envs(parts) if len(parts) > 1 else parts[0]
            o, a, ret, th = label(starts, args.beam, args.chunk, args.w_clear, policy=None if args.no_guide else agent)
            buf_r = ret if buf_r is None else torch.cat([buf_r, ret])[-args.buffer:]
        if a is not None and a.numel():
            buf_o = o if buf_o is None else torch.cat([buf_o, o])[-args.buffer:]
            buf_a = a if buf_a is None else torch.cat([buf_a, a])[-args.buffer:]
            state["labels"] += int(a.numel())
        t_lab = time.time() - r0
        tot, acc, n_upd = 0.0, 0.0, 0
        if buf_a is not None:
            agent.train()
            if state["it"] == 0 and not args.init_from:
                agent.norm.update(buf_o)
            n_new = int(a.numel()) if a is not None else 0
            n_upd = max(1, int(args.epochs * max(n_new, args.batch) / args.batch) * 2)
            for _ in range(n_upd):
                i = torch.randint(0, buf_a.numel(), (args.batch,), device=dev, generator=gen)
                x = agent.norm(buf_o[i])
                logits = agent.actor(x)
                loss = nn.functional.cross_entropy(logits, buf_a[i])
                if args.mode == "full":
                    v = agent.critic(x).squeeze(-1)
                    loss = loss + args.vf_coef * ((v - buf_r[i]) ** 2).mean()
                elif buf_x is not None and args.w_anchor > 0:
                    j = torch.randint(0, buf_x.shape[0], (args.batch,), device=dev, generator=gen)
                    xa = agent.norm(buf_x[j])
                    lp = torch.log_softmax(agent.actor(xa), -1)
                    with torch.no_grad():
                        lq = torch.log_softmax(ref.actor(ref.norm(buf_x[j])), -1)
                    loss = loss + args.w_anchor * (lq.exp() * (lq - lp)).sum(-1).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0); opt.step()
                tot += loss.item(); acc += (logits.argmax(-1) == buf_a[i]).float().mean().item()
            agent.eval()
        state["it"] += 1
        row = dict(round=state["it"], wall_s=round(time.time() - t0), labels=state["labels"],
                   teacher_hits=extra.get("teacher_hits", round(float(th.mean()), 3) if th is not None else ""),
                   teacher_clean=extra.get("teacher_fix", round(float((th == 0).float().mean()), 3) if th is not None else ""),
                   loss=round(tot / max(n_upd, 1), 4), acc=round(acc / max(n_upd, 1), 4), eval_perfect="", eval_hits="")
        if time.time() - t_eval > args.eval_minutes * 60:
            run_eval(row)
            t_eval = time.time()
        if "final_hits" in row:
            print(json.dumps({"final_hits": row.pop("final_hits")}), flush=True)
        w.writerow(list(row.values())); mf.flush()
        state["history"].append(row)
        print(json.dumps(row), json.dumps(extra), f"label {t_lab:.0f}s", flush=True)
        save()
    save()
    mf.close()


if __name__ == "__main__":
    main()
