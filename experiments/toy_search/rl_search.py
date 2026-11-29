#!/usr/bin/env python3
"""Reinforcement-learning search agent for the toy test (cats and dogs), compared with the
rule-based agents of run_toy_search.py.

Windows lie on a fixed grid (centres every 125 px = 1/4 window; 10 x 10 positions per
1600 px scene). The classifier + Grad-CAM is run once on every grid window of every scene
and cached, so training never calls the model. All methods (rules and RL) use the same grid
and cache, so the comparison is fair.

Agent (PPO, small CNN)
  observation  6 maps at 40 x 40 (evidence canvas, explored area, belief, object region,
               search area, current window) + 8 numbers (step, p now, best p, combined
               evidence, region open?, no region?, distance to claimed point, canvas max)
  actions      shift 1/4 or 1/2 window in 8 directions, jump (most likely unexplored place),
               stop(found), stop(not found)
  reward       found: box IoU of the object region; correct "not there": +1;
               missed object: --miss (default -0.5); false alarm: --false-alarm (-0.5);
               each look: -0.02; budget used up: rule decision - 0.2

Training scenes use other animals than the test scenes. A new claimed point is drawn for
every training episode, so a few hundred scenes give unlimited episodes.

    HF_HUB_DISABLE_XET=1 python rl_search.py --pets val.parquet --out out_rl/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

import run_toy_search as T
from run_toy_search import CANVAS, CELL, K_MAX, R_MAX, THETA_HI, THETA_LO, WIN, SIGMA_ERR, ALPHA_V2, MARGIN

GRID = np.array([250, 375, 500, 625, 750, 875, 1000, 1125, 1250, 1350])   # window centres (px)
NG = len(GRID)
POOL = 4                                    # 160 x 160 cells -> 40 x 40 observation maps
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
N_ACT = 19                                  # 0-7 shift 1/4, 8-15 shift 1/2, 16 jump, 17 found, 18 not found
STEP_COST, TIMEOUT = 0.02, -0.2
REWARD = {"false_alarm": -0.5, "miss": -0.5}   # set from --false-alarm / --miss
N_SCALARS = 8


# ----------------------------------------------------------------------------- cache
def score_batch(scorer, crops):
    """Classifier p and Grad-CAM (cell resolution) for a batch of windows."""
    x = torch.stack([torch.from_numpy(np.asarray(c.resize((224, 224)), dtype=np.float32) / 255).permute(2, 0, 1)
                     for c in crops])
    x = (x - scorer.mean) / scorer.std
    prob = scorer.model(x).softmax(1)[:, T.TARGET].sum(1)
    act = scorer._act
    grad = torch.autograd.grad(torch.log(prob + 1e-8).sum(), act)[0]
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(WIN, WIN), mode="bilinear", align_corners=False)
    cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return prob.detach().numpy(), F.avg_pool2d(cam, CELL)[:, 0].detach().numpy()


def build_cache(scene, scorer):
    p = np.zeros((NG, NG), np.float32)
    cs = np.zeros((NG, NG, WIN // CELL, WIN // CELL), np.float16)
    for iy in range(NG):
        crops = [scene["image"].crop(T.window_box((GRID[ix], GRID[iy]))) for ix in range(NG)]
        p[iy], cs[iy] = score_batch(scorer, crops)
    return {"p": p, "cs": cs}


def snap(centre):
    c = T.clamp_centre(centre)
    return int(np.abs(GRID - c[0]).argmin()), int(np.abs(GRID - c[1]).argmin())


class GridEpisode(T.Episode):
    """Episode whose windows snap to the grid and whose model outputs come from the cache."""

    def look(self, centre):
        ix, iy = snap(centre)
        x0, y0, x1, y1 = T.window_box((GRID[ix], GRID[iy]))
        p, cs = float(self.scorer["p"][iy, ix]), self.scorer["cs"][iy, ix].astype(np.float32)
        sl = (slice(y0 // CELL, y1 // CELL), slice(x0 // CELL, x1 // CELL))
        self.C[sl] = np.maximum(self.C[sl], p * cs)
        self.E[sl] = True
        self.pi[sl] *= 0.05 + p * cs
        s = self.pi.sum()
        if s > 0:
            self.pi /= s
        self.path.append(((x0, y0, x1, y1), p))
        self.pos = (ix, iy)
        return p


T.Episode = GridEpisode                     # rule-based methods now use the grid and cache too


# ----------------------------------------------------------------------------- environment
def pool(a, how):
    a = a.reshape(a.shape[0] // POOL, POOL, a.shape[1] // POOL, POOL)
    return a.max(axis=(1, 3)) if how == "max" else a.mean(axis=(1, 3))


class Env:
    def __init__(self, scene, cache):
        self.scene = scene
        self.ep = GridEpisode(scene, cache)
        self.ep.look(scene["claimed"])
        self.done = False

    # -- state summaries
    def _region(self):
        return self.ep.region(ALPHA_V2, fill=True)

    def obs(self):
        ep = self.ep
        reg = self._region()
        n = CANVAS // CELL
        win = np.zeros((n, n), np.float32)
        x0, y0, x1, y1 = ep.path[-1][0]
        win[y0 // CELL:y1 // CELL, x0 // CELL:x1 // CELL] = 1
        maps = np.stack([pool(ep.C, "max"), pool(ep.E.astype(np.float32), "mean"),
                         pool(ep.pi / (ep.pi.max() + 1e-12), "max"),
                         pool(reg.astype(np.float32), "max") if reg is not None else np.zeros((n // POOL, n // POOL)),
                         pool(ep.prior_ok.astype(np.float32), "mean"), pool(win, "mean")]).astype(np.float32)
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        scal = np.array([len(ep.path) / K_MAX, ep.path[-1][1], ep.best_p(),
                         ep.evidence(reg) if reg is not None else 0.0,
                         float(ep.frontier(reg, MARGIN).any()) if reg is not None else 0.0,
                         float(reg is None), np.linalg.norm(c - ep.scene["claimed"]) / R_MAX, ep.C.max()],
                        np.float32)
        return maps, scal

    def decide_found(self):
        """Box of the object region (v2) and its reward."""
        reg = self._region()
        box = T.region_box(reg) if reg is not None else None
        if self.scene["box"] is None:
            return reg, box, REWARD["false_alarm"]
        return reg, box, T.iou(box, self.scene["box"]) if box else REWARD["miss"]

    def step(self, a):
        """Returns reward, done."""
        ep = self.ep
        if a == 17:                                            # stop: found
            self.done, self.decision = True, "found"
            return self.decide_found()[2], True
        if a == 18:                                            # stop: not there
            self.done, self.decision = True, "not_found"
            return (1.0 if self.scene["box"] is None else REWARD["miss"]), True
        ix, iy = ep.pos
        if a < 16:
            dx, dy = DIRS[a % 8]
            k = 1 if a < 8 else 2
            ix, iy = int(np.clip(ix + k * dx, 0, NG - 1)), int(np.clip(iy + k * dy, 0, NG - 1))
            centre = (GRID[ix], GRID[iy])
        else:                                                  # jump
            t = ep.jump_target()
            centre = t if t is not None else (GRID[ix], GRID[iy])
        ep.look(centre)
        r = -STEP_COST
        if len(ep.path) >= K_MAX:                              # budget used up: rule decision
            self.done = True
            reg = self._region()
            if reg is not None and ep.evidence(reg) >= THETA_HI:
                self.decision = "found"
                r += self.decide_found()[2] + TIMEOUT
            else:
                self.decision = "uncertain"
                r += (1.0 if self.scene["box"] is None else REWARD["miss"]) + TIMEOUT
        return r, self.done


# ----------------------------------------------------------------------------- policy
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(6, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(32 * 5 * 5 + N_SCALARS, 128), nn.ReLU())
        self.pi = nn.Linear(128, N_ACT)
        self.v = nn.Linear(128, 1)

    def forward(self, maps, scal):
        h = self.fc(torch.cat([self.conv(maps), scal], 1))
        return self.pi(h), self.v(h)[:, 0]


def random_scene(train, rng):
    """A training scene with a fresh claimed point."""
    s = train[rng.integers(len(train))]
    if s["box"] is not None:
        claimed = np.clip(np.array(s["centre"]) + rng.normal(0, SIGMA_ERR, 2), 0, CANVAS - 1)
    else:
        claimed = rng.uniform(200, CANVAS - 200, 2)
    return {**s, "claimed": claimed}


def train_ppo(train, caches, updates, n_env=16, horizon=64, seed=0, log=print):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Policy()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    envs = []
    for _ in range(n_env):
        s = random_scene(train, rng)
        envs.append(Env(s, caches[s["id"]]))
    returns, ep_ret = [], np.zeros(n_env)
    for u in range(updates):
        buf = {k: [] for k in ("maps", "scal", "a", "logp", "v", "r", "done")}
        for _ in range(horizon):
            obs = [e.obs() for e in envs]
            maps = torch.from_numpy(np.stack([o[0] for o in obs]))
            scal = torch.from_numpy(np.stack([o[1] for o in obs]))
            with torch.no_grad():
                logits, v = net(maps, scal)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            rs, ds = [], []
            for i, e in enumerate(envs):
                r, d = e.step(int(a[i]))
                ep_ret[i] += r
                rs.append(r)
                ds.append(d)
                if d:
                    returns.append(ep_ret[i])
                    ep_ret[i] = 0
                    s = random_scene(train, rng)
                    envs[i] = Env(s, caches[s["id"]])
            for k, x in (("maps", maps), ("scal", scal), ("a", a), ("logp", dist.log_prob(a)), ("v", v),
                         ("r", torch.tensor(rs, dtype=torch.float32)), ("done", torch.tensor(ds, dtype=torch.float32))):
                buf[k].append(x)
        with torch.no_grad():                                   # bootstrap value of the last state
            obs = [e.obs() for e in envs]
            _, v_last = net(torch.from_numpy(np.stack([o[0] for o in obs])),
                            torch.from_numpy(np.stack([o[1] for o in obs])))
        r, d, v = torch.stack(buf["r"]), torch.stack(buf["done"]), torch.stack(buf["v"])
        adv = torch.zeros_like(r)
        last = torch.zeros(n_env)
        for t in reversed(range(horizon)):                      # GAE (gamma 0.99, lambda 0.95)
            nv = v_last if t == horizon - 1 else v[t + 1]
            delta = r[t] + 0.99 * nv * (1 - d[t]) - v[t]
            last = delta + 0.99 * 0.95 * (1 - d[t]) * last
            adv[t] = last
        ret = (adv + v).flatten()
        adv = adv.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        maps, scal = torch.cat(buf["maps"]), torch.cat(buf["scal"])
        acts, old = torch.cat(buf["a"]), torch.cat(buf["logp"])
        n = len(acts)
        for _ in range(4):
            for idx in torch.randperm(n).split(256):
                logits, vv = net(maps[idx], scal[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(acts[idx]) - old[idx]).exp()
                pl = -torch.min(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                loss = pl + 0.5 * (vv - ret[idx]).pow(2).mean() - 0.01 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if (u + 1) % 20 == 0:
            log(f"update {u + 1}/{updates}: mean episode return (last 500) = {np.mean(returns[-500:]):.3f}")
    return net


# ----------------------------------------------------------------------------- RL agent at test time
def rl_agent(net, scene, cache, seg=None):
    env = Env(scene, cache)
    while not env.done:
        maps, scal = env.obs()
        with torch.no_grad():
            logits, _ = net(torch.from_numpy(maps[None]), torch.from_numpy(scal[None]))
        env.step(int(logits.argmax()))
    ep = env.ep
    if env.decision == "found":
        reg = env._region()
        if reg is not None:
            return T.finish(ep, reg, seg)
        return T.result(ep, "not_found")
    return T.result(ep, env.decision)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pets", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("out_rl"))
    ap.add_argument("--n-test-pos", type=int, default=40)
    ap.add_argument("--n-test-neg", type=int, default=10)
    ap.add_argument("--n-train-pos", type=int, default=160)
    ap.add_argument("--n-train-neg", type=int, default=40)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--miss", type=float, default=-0.5, help="reward for saying 'not there' when the object exists")
    ap.add_argument("--false-alarm", type=float, default=-0.5, help="reward for saying 'found' when nothing is there")
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--cache-dir", type=Path, help="where cache_test.npz / cache_train.npz are (default: --out)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = default)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    REWARD.update(miss=args.miss, false_alarm=args.false_alarm)
    if args.threads:
        torch.set_num_threads(args.threads)
    cache_dir = args.cache_dir or args.out
    log_f = open(args.out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    objects = T.load_pets(args.pets, args.n_test_pos + args.n_train_pos)
    test_objs, train_objs = objects[:args.n_test_pos], objects[args.n_test_pos:]
    log(f"objects: {len(test_objs)} test, {len(train_objs)} train")
    scorer = T.Scorer()

    # test scenes: identical to run_toy_search.py (same seed and objects)
    t = time.time()
    test = T.make_scenes(test_objs, args.n_test_neg, seed=0)
    test_cache_f = cache_dir / "cache_test.npz"
    if test_cache_f.exists():
        z = np.load(test_cache_f)
        zp, zc = z["p"], z["cs"]                                # read each array once
        test_caches = {s["id"]: {"p": zp[s["id"]], "cs": zc[s["id"]]} for s in test}
    else:
        test_caches = {s["id"]: build_cache(s, scorer) for s in test}
        np.savez(test_cache_f, p=np.stack([test_caches[s["id"]]["p"] for s in test]),
                 cs=np.stack([test_caches[s["id"]]["cs"] for s in test]))
    log(f"test cache: {len(test)} scenes, {time.time() - t:.0f} s")

    # training scenes: other animals; built in chunks, images dropped after caching
    t = time.time()
    train_cache_f = cache_dir / "cache_train.npz"
    if train_cache_f.exists():
        z = np.load(train_cache_f, allow_pickle=True)
        train, zp, zc = list(z["meta"]), z["p"], z["cs"]        # read each array once
        caches = {s["id"]: {"p": zp[i], "cs": zc[i]} for i, s in enumerate(train)}
    else:
        train, caches = [], {}
        n_neg_chunk = max(1, -(-args.n_train_neg * 10 // max(1, len(train_objs))))
        for c, i in enumerate(range(0, len(train_objs), 10)):
            for s in T.make_scenes(train_objs[i:i + 10], n_neg_chunk, seed=100 + c):
                sid = len(train)
                caches[sid] = build_cache(s, scorer)
                train.append({"id": sid, "box": s["box"], "centre": s["centre"], "label": s["label"]})
            log(f"  train cache {len(train)} scenes ({time.time() - t:.0f} s)")
        np.savez(train_cache_f, p=np.stack([caches[s["id"]]["p"] for s in train]),
                 cs=np.stack([caches[s["id"]]["cs"] for s in train]), meta=np.array(train, dtype=object))
    log(f"train cache: {len(train)} scenes ({sum(s['box'] is None for s in train)} empty), {time.time() - t:.0f} s")

    # train
    t = time.time()
    log(f"rewards: {REWARD}, step cost {STEP_COST}, seed {args.seed}")
    net = train_ppo(train, caches, args.updates, seed=args.seed, log=log)
    torch.save(net.state_dict(), args.out / "policy.pt")
    log(f"training: {time.time() - t:.0f} s")

    # evaluate all methods on the test scenes, same grid and cache
    seg = None if args.no_sam else T.Segmenter()
    methods = {
        "no_search": lambda s, c: T.no_search(s, c),
        "agent_v1": lambda s, c: T.agent_v1(s, c),
        "agent_v2": lambda s, c: T.agent_v2(s, c),
        "rl": lambda s, c: rl_agent(net, s, c),
        "exhaustive": lambda s, c: T.exhaustive(s, c),
    }
    if seg is not None:
        methods["agent_v2_sam"] = lambda s, c: T.agent_v2(s, c, seg)
        methods["rl_sam"] = lambda s, c: rl_agent(net, s, c, seg)
    size = [(s["box"][2] - s["box"][0]) * (s["box"][3] - s["box"][1]) if s["box"] else 0 for s in test]
    picks = [int(i) for i in np.argsort(size)[::-1][:2]] + [len(test_objs)]
    summary = {}
    for name, fn in methods.items():
        t = time.time()
        res = [fn(s, test_caches[s["id"]]) for s in test]
        ev = T.evaluate(test, res)
        summary[name] = {**T.summarize(ev), "seconds": round(time.time() - t, 1)}
        ev.to_csv(args.out / f"{name}_per_scene.csv", index=False)
        if name.startswith("rl") or name.startswith("agent_v2"):
            for sid in picks:
                T.draw(test[sid], res[sid], args.out / f"{name}_scene{sid}.png")
        log(f"{name} {json.dumps(summary[name])}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
