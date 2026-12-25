"""PPO on BTArena (the real game's attacks, varied).

  python -m sans_arena.btsim.train --run-dir runs/train --num-envs 4096 --max-minutes 35
Eval = every attack exactly as in the real game (several random seeds each): share of attacks
survived without a hit, overall and per attack (metrics.csv + eval_by_attack.json).
"""
import argparse
import csv
import json
import os
import signal
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from ..agent import Agent
from .bank import make_bank, eval_bank, TRAIN_POOL
from .sim import BTArena, N_ACTIONS


@torch.no_grad()
def evaluate(agent, bank, names, device, k_near, greedy=True, record=None):
    """Each bank episode once. Returns hits per episode (and frames of episode `record`)."""
    from .render import render_frame
    n = bank[0].shape[0]
    env = BTArena(n, device, k_near=k_near, max_hits=10 ** 6)
    env.set_bank(*bank)
    obs = env.reset_fixed(torch.arange(n, device=env.device))
    hits = torch.full((n,), -1.0)
    frames = []
    for _ in range(int(bank[3].max()) // 2 + 4):
        if record is not None and hits[record] < 0:
            frames.append(render_frame(env, record, caption=names[record]))
        obs, _, done, info = env.step(agent.act(obs, greedy=greedy))
        if info is not None:
            for e, h in zip(info["episode"].tolist(), info["hits"].tolist()):
                pass
            idx = done.nonzero(as_tuple=True)[0].cpu()
            fresh = hits[idx] < 0
            hits[idx[fresh]] = info["hits"].cpu()[fresh]
        if bool((hits >= 0).all()):
            break
    return hits, frames


def plot_curves(run_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas  # noqa: F401  (optional)
    except Exception:
        pandas = None
    try:
        import matplotlib.pyplot as plt
        rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
        if not rows:
            return
        step = [int(r["step"]) / 1e6 for r in rows]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        ax[0].plot(step, [float(r["train_perfect"]) for r in rows], label="train (no-hit episodes)")
        ev = [(int(r["step"]) / 1e6, float(r["eval_perfect"])) for r in rows if r["eval_perfect"]]
        if ev:
            ax[0].plot(*zip(*ev), "o-", label="eval @ full difficulty")
        ax[0].set_title("No-hit episode rate"); ax[0].set_xlabel("env steps (M)"); ax[0].legend(); ax[0].set_ylim(0, 1)
        ax[1].plot(step, [float(r["train_hits"]) for r in rows], label="train")
        evh = [(int(r["step"]) / 1e6, float(r["eval_hits"])) for r in rows if r["eval_hits"]]
        if evh:
            ax[1].plot(*zip(*evh), "o-", label="eval")
        ax[1].set_title("Hits per episode"); ax[1].set_xlabel("env steps (M)"); ax[1].legend()
        ax[2].plot(step, [float(r["d_max"]) for r in rows])
        ax[2].set_title("Curriculum difficulty"); ax[2].set_xlabel("env steps (M)")
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "learning_curve.png"), dpi=110)
        plt.close(fig)
    except Exception as e:  # plotting must never kill training
        print("plot failed:", e, flush=True)


def by_attack(hits, names):
    d = defaultdict(list)
    for h, nm in zip(hits.tolist(), names):
        d[nm].append(h)
    return {k: dict(no_hit=round(float(np.mean([x == 0 for x in v])), 3), hits=round(float(np.mean(v)), 2), n=len(v))
            for k, v in sorted(d.items())}


def train(args):
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.run_dir, exist_ok=True)
    workers = max(1, min(16, (os.cpu_count() or 2) - 1))
    pool = ProcessPoolExecutor(workers) if args.workers else None
    attacks = args.attacks or TRAIN_POOL

    env = BTArena(args.num_envs, device, k_near=args.k_near, max_hits=args.max_hits, seed=args.seed,
                  act_noise=args.act_noise, obs_jitter=args.obs_jitter)
    agent = Agent(env.obs_dim, tuple(args.hidden), n_actions=N_ACTIONS).to(device)
    agent.env_kw = dict(k_near=args.k_near, sim="btsim")
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    state = dict(step=0, it=0, best=-1.0, history=[], bank_round=0, final_span=args.final_span0)
    ckpt = os.path.join(args.run_dir, "latest.pt")
    if os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        agent.load_state_dict(blob["agent"])
        opt.load_state_dict(blob["opt"])
        state = blob["state"]
        state.setdefault("final_span", args.final_span0)
        for g in opt.param_groups:
            g["lr"] = args.lr
        print(f"resumed from step {state['step']:,}", flush=True)
    elif args.init_from and os.path.exists(args.init_from):
        blob = torch.load(args.init_from, map_location=device, weights_only=False)
        agent.load_state_dict(blob["agent"])
        print(f"warm start from {args.init_from}", flush=True)

    def save(name="latest.pt"):
        tmp = os.path.join(args.run_dir, name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), state=state, args=vars(args),
                        obs_dim=env.obs_dim), tmp)
        os.replace(tmp, os.path.join(args.run_dir, name))

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    t0 = time.time()
    fkw = lambda: dict(final_p=args.final_p, final_span=state["final_span"])
    bank, names = make_bank(args.bank_size, 1000 + state["bank_round"], pool, attacks=attacks, k_max=args.k_max, **fkw())
    print(f"bank of {len(names)} episodes in {time.time() - t0:.0f}s", flush=True)
    env.set_bank(*bank)
    ev_bank, ev_names = eval_bank(args.eval_seeds, attacks=attacks, final=args.final_p > 0)
    nxt = pool.submit(make_bank, args.bank_size, 1001 + state["bank_round"], None, attacks, args.k_max, **fkw()) if pool else None
    nxt_span = state["final_span"]
    obs = env.reset()

    T, N = args.rollout, args.num_envs
    buf_obs = torch.zeros((T, N, env.obs_dim), device=device)
    buf_act = torch.zeros((T, N), dtype=torch.long, device=device)
    buf_logp = torch.zeros((T, N), device=device)
    buf_rew = torch.zeros((T, N), device=device)
    buf_done = torch.zeros((T, N), device=device)
    buf_val = torch.zeros((T, N), device=device)
    t_start, t_ckpt, t_eval = time.time(), time.time(), 0.0
    ep_hits = []
    names_by_gen = {env.bank_gen: names}   # episode names per bank generation (see BTArena.set_bank)
    span_by_gen = {env.bank_gen: state["final_span"]}   # curriculum span each bank was built with
    fin_hits = []     # training episodes that were sans_final pieces (reverse curriculum)
    metrics_path = os.path.join(args.run_dir, "metrics.csv")
    new_file = not os.path.exists(metrics_path)
    metrics = open(metrics_path, "a", newline="")
    writer = csv.writer(metrics)
    if new_file:
        writer.writerow(["step", "wall_s", "sps", "d_max", "train_perfect", "train_hits", "eval_perfect",
                         "eval_hits", "entropy", "value_loss", "approx_kl"])

    while state["step"] < args.total_steps and not stop["flag"]:
        it_t0 = time.time()
        with torch.no_grad():
            for t in range(T):
                agent.norm.update(obs)
                action, logp, _, value = agent.evaluate(obs)
                buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs, action, logp, value
                obs, rew, done, info = env.step(action)
                buf_rew[t], buf_done[t] = rew, done.float()
                if info is not None:
                    ep_hits.append(info["hits"].cpu())
                    if args.final_p > 0:
                        for e, g, hh in zip(info["episode"].tolist(), info["gen"].tolist(), info["hits"].tolist()):
                            # count only pieces built at the current span (older banks' pieces finish late)
                            if names_by_gen[g][e].startswith("final@") and span_by_gen[g] == state["final_span"]:
                                fin_hits.append(hh)
            next_val = agent.evaluate(obs)[3]
            adv = torch.zeros_like(buf_rew)
            last = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last = delta + args.gamma * args.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + buf_val
        b_obs, b_act, b_logp = buf_obs.reshape(T * N, -1), buf_act.reshape(-1), buf_logp.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        mb = T * N // args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(T * N, device=device)
            for s in range(0, T * N, mb):
                i = perm[s:s + mb]
                _, logp, ent, val = agent.evaluate(b_obs[i], b_act[i])
                ratio = (logp - b_logp[i]).exp()
                a = b_adv[i]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                vloss = 0.5 * ((val - b_ret[i]) ** 2).mean()
                loss = pg + args.vf_coef * vloss - args.ent_coef * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - ratio.log()).mean().item()
        state["step"] += T * N
        state["it"] += 1
        sps = T * N / (time.time() - it_t0)

        if state["it"] % args.bank_every == 0 and nxt is not None and nxt.done():
            bank, names = nxt.result()
            state["bank_round"] += 1
            env.bank = None
            env.set_bank(*bank)
            names_by_gen[env.bank_gen] = names
            span_by_gen[env.bank_gen] = nxt_span
            nxt = pool.submit(make_bank, args.bank_size, 1001 + state["bank_round"], None, attacks, args.k_max, **fkw())
            nxt_span = state["final_span"]

        if args.final_p > 0 and len(fin_hits) >= args.final_window:
            rate = sum(h <= args.final_hit_budget for h in fin_hits) / len(fin_hits)
            print(json.dumps(dict(final_span=state["final_span"], final_chunk_clean=round(rate, 3), n=len(fin_hits))), flush=True)
            if rate >= args.final_advance and state["final_span"] < 4000:
                state["final_span"] += args.final_step    # move the start point back (used by the next bank)
                if pool is not None and nxt is not None:
                    # the bank being built uses the old span, and only pieces at the current span count, so
                    # rebuild it now: the new span then arrives at the next swap instead of the one after
                    nxt.cancel()
                    nxt = pool.submit(make_bank, args.bank_size, 1001 + state["bank_round"], None, attacks,
                                      args.k_max, **fkw())
                    nxt_span = state["final_span"]
            fin_hits = []

        if state["it"] % args.log_every == 0:
            h = torch.cat(ep_hits) if ep_hits else torch.zeros(1)
            row = dict(step=state["step"], wall_s=round(time.time() - t_start), sps=round(sps), d_max=1.0,
                       train_perfect=round(float((h == 0).float().mean()), 4), train_hits=round(float(h.mean()), 3),
                       eval_perfect="", eval_hits="", entropy=round(ent.mean().item(), 4),
                       value_loss=round(vloss.item(), 4), approx_kl=round(approx_kl, 5))
            ep_hits = []
            if time.time() - t_eval > args.eval_minutes * 60:
                eh, _ = evaluate(agent, ev_bank, ev_names, device, args.k_near)
                row["eval_perfect"] = round(float((eh == 0).float().mean()), 4)
                row["eval_hits"] = round(float(eh.mean()), 3)
                t_eval = time.time()
                with open(os.path.join(args.run_dir, "eval_by_attack.json"), "w") as f:
                    json.dump(dict(step=state["step"], overall=row["eval_perfect"], attacks=by_attack(eh, ev_names)), f, indent=1)
                if row["eval_perfect"] > state["best"]:
                    state["best"] = row["eval_perfect"]
                    save("best.pt")
                # sans_final never ends hit-free yet, so best.pt cannot see progress on it: keep the checkpoint
                # with the fewest sans_final eval hits, as long as the other attacks stay within --final-slack
                fh = by_attack(eh, ev_names).get("final", {}).get("hits")
                if fh is not None and fh < state.get("best_final", float("inf")) \
                        and row["eval_perfect"] >= state["best"] - args.final_slack:
                    state["best_final"] = fh
                    save("best_final.pt")
                    print(json.dumps({"best_final_hits": fh, "step": state["step"]}), flush=True)
            writer.writerow(list(row.values()))
            metrics.flush()
            state["history"].append(row)
            print(json.dumps(row), flush=True)
        if time.time() - t_ckpt > args.ckpt_minutes * 60:
            save()
            t_ckpt = time.time()
            plot_curves(args.run_dir)
        if args.max_minutes and time.time() - t_start > args.max_minutes * 60:
            print("time limit reached", flush=True)
            break
    save()
    plot_curves(args.run_dir)
    metrics.close()
    if pool:
        pool.shutdown(cancel_futures=True)
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--total-steps", type=float, default=5e9)
    p.add_argument("--max-minutes", type=float, default=0)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 512, 256])
    p.add_argument("--k-near", type=int, default=24)
    p.add_argument("--max-hits", type=int, default=10 ** 6, help="episodes always run to the end (ending early on hits would reward taking hits)")
    p.add_argument("--bank-size", type=int, default=4096)
    p.add_argument("--bank-every", type=int, default=20)
    p.add_argument("--k-max", type=int, default=3, help="attacks chained per training episode (1..k)")
    p.add_argument("--attacks", nargs="*", default=None)
    p.add_argument("--eval-seeds", type=int, default=4)
    p.add_argument("--eval-minutes", type=float, default=5)
    p.add_argument("--ckpt-minutes", type=float, default=5)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-from", default="")
    p.add_argument("--act-noise", type=float, default=0.03, help="training only: chance per step that a random move is executed instead")
    p.add_argument("--obs-jitter", type=float, default=0.0, help="training only: +-px uniform noise on seen object positions")
    p.add_argument("--final-p", type=float, default=0.0, help="share of training episodes that are sans_final pieces")
    p.add_argument("--final-hit-budget", type=float, default=0,
                   help="a sans_final piece counts as passed with at most this many hits. The look-ahead teacher "
                        "takes about 21 hits in the full attack (19-22 s in), so 0 (hit-free) stops the "
                        "curriculum at the start point about 1800 ticks before the end")
    p.add_argument("--final-slack", type=float, default=0.03,
                   help="best_final.pt may trail the best overall eval no-hit rate by at most this much")
    p.add_argument("--final-span0", type=int, default=600, help="reverse curriculum: first piece = last N ticks")
    p.add_argument("--final-step", type=int, default=600, help="ticks the start point moves back per advance")
    p.add_argument("--final-advance", type=float, default=0.6, help="hit-free share of pieces needed to move back")
    p.add_argument("--final-window", type=int, default=200, help="pieces per curriculum check")
    train(p.parse_args())


if __name__ == "__main__":
    main()
