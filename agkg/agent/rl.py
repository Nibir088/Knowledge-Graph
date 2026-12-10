"""RL fine-tuning of the imitation policy with PPO in the simulator.

Dense reward per step: change in log p(true label) - lambda * cost(k); STOP ends the episode with 0. The sum
equals log p_T(y) - log p_0(y) - lambda * sum cost, i.e. the sparse objective up to a constant per episode.
"""
from __future__ import annotations

import copy

import torch

from ..config import SEED
from .env import Episodes


def ppo(policy, env: Episodes, budget=6, iters=40, batch=4096, epochs=4, clip=0.2, lr=3e-4, gamma=1.0,
        lam_gae=0.95, ent=0.01, seed=SEED, log=print):
    torch.manual_seed(seed)
    pol = copy.deepcopy(policy)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    for it in range(iters):
        idx = torch.randint(0, env.N, (min(batch, env.N),))
        n = len(idx)
        mask = torch.zeros(n, env.K)
        alive = torch.ones(n, dtype=torch.bool)
        traj = []  # per step: (alive idx, action, logp, value, reward, stopped)
        with torch.no_grad():
            lp_prev = env.logp_true(mask, idx)
            for t in range(budget + 1):
                a_idx = torch.nonzero(alive).squeeze(1)
                if len(a_idx) == 0:
                    break
                lg, v = pol(env, mask[a_idx], idx[a_idx], budget)
                dist = torch.distributions.Categorical(logits=lg)
                act = dist.sample()
                stop = act == env.K
                r = torch.zeros(len(a_idx))
                go = ~stop
                if go.any():
                    m2 = mask[a_idx[go]].clone()
                    m2[torch.arange(int(go.sum())), act[go]] = 1
                    lp_new = env.logp_true(m2, idx[a_idx[go]])
                    r[go] = lp_new - lp_prev[a_idx[go]] - env.lam * env.cost[act[go]]
                    lp_prev[a_idx[go]] = lp_new
                    mask[a_idx[go]] = m2
                traj.append((a_idx, act, dist.log_prob(act), v, r, stop))
                alive[a_idx[stop]] = False
        # rebuild states for the update (masks before each action)
        masks_t, states = torch.zeros(n, env.K), []
        for a_idx, act, logp, v, r, stop in traj:
            states.append(masks_t[a_idx].clone())
            go = ~stop
            masks_t[a_idx[go], act[go]] = 1
        # GAE over each episode's steps (episodes end at STOP or budget)
        T = len(traj)
        adv_steps, ret_steps = [None] * T, [None] * T
        next_v = torch.zeros(n)
        next_adv = torch.zeros(n)
        for t in reversed(range(T)):
            a_idx, act, logp, v, r, stop = traj[t]
            nv = torch.where(stop, torch.zeros_like(v), next_v[a_idx])
            na = torch.where(stop, torch.zeros_like(v), next_adv[a_idx])
            delta = r + gamma * nv - v
            adv = delta + gamma * lam_gae * na
            adv_steps[t], ret_steps[t] = adv, adv + v
            next_v[a_idx], next_adv[a_idx] = v, adv
        S = torch.cat(states)
        I = torch.cat([idx[t[0]] for t in traj])
        Act = torch.cat([t[1] for t in traj])
        LP = torch.cat([t[2] for t in traj])
        ADV = torch.cat(adv_steps)
        RET = torch.cat(ret_steps)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(epochs):
            lg, v = pol(env, S, I, budget)
            dist = torch.distributions.Categorical(logits=lg)
            ratio = (dist.log_prob(Act) - LP).exp()
            l_pi = -torch.min(ratio * ADV, ratio.clamp(1 - clip, 1 + clip) * ADV).mean()
            l_v = ((v - RET) ** 2).mean()
            loss = l_pi + 0.5 * l_v - ent * dist.entropy().mean()
            opt.zero_grad(), loss.backward(), opt.step()
        if (it + 1) % 10 == 0:
            with torch.no_grad():
                ep_ret = sum(t[4].sum() for t in traj).item() / n
            log(f"  PPO iter {it + 1}: mean episode reward {ep_ret:.4f}")
    return pol
