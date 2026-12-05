"""
PyTorch Self-Play PPO (`PPO_SP`) and Human-Aware PPO (`PPO_BC`) for Overcooked-AI.

Implements Carroll et al. (NeurIPS 2019) cooperative PPO with:
  - Self-Play (`partner=None`: shared policy controls both chefs)
  - Human-Aware BC-Partner Training (`partner=bc_train_agent`: RL policy randomly
    assigned to seat 0 or seat 1 each episode alongside `PyTorchBCAgent`)
  - Linear reward-shaping annealing (`rew_shaping_horizon`)
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState
from overcooked_ai_py.planning.planners import (
    NO_COUNTERS_PARAMS,
    MediumLevelActionManager,
)


def _ortho_linear(in_dim: int, out_dim: int, gain: float = np.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=float(gain))
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        num_actions: int = Action.NUM_ACTIONS,
        hidden_sizes: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        actor_layers: List[nn.Module] = []
        critic_layers: List[nn.Module] = []
        in_a = obs_dim
        in_c = obs_dim
        for h in hidden_sizes:
            actor_layers.extend([_ortho_linear(in_a, int(h)), nn.Tanh()])
            critic_layers.extend([_ortho_linear(in_c, int(h)), nn.Tanh()])
            in_a = int(h)
            in_c = int(h)
        actor_layers.append(_ortho_linear(in_a, num_actions, gain=0.01))
        critic_layers.append(_ortho_linear(in_c, 1, gain=1.0))
        self.actor = nn.Sequential(*actor_layers)
        self.critic = nn.Sequential(*critic_layers)

    def get_action_and_value(
        self, x: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x).squeeze(-1)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)


class PyTorchPPOAgent(Agent):
    def __init__(
        self,
        model: ActorCritic,
        mlam: Optional[MediumLevelActionManager] = None,
        stochastic: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self._mlam = mlam
        self.stochastic = stochastic

    def set_mdp(self, mdp: OvercookedGridworld) -> None:
        super().set_mdp(mdp)
        if self._mlam is None or self._mlam.mdp != mdp:
            self._mlam = MediumLevelActionManager.from_pickle_or_compute(
                mdp, NO_COUNTERS_PARAMS, force_compute=False
            )

    def action(self, state: OvercookedState) -> Tuple[Any, Dict[str, Any]]:
        assert self.mdp is not None and self._mlam is not None
        obs = np.asarray(
            self.mdp.featurize_state(state, self._mlam)[self.agent_index],
            dtype=np.float32,
        )
        with torch.no_grad():
            logits = self.model.actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        if self.stochastic:
            idx = int(np.random.choice(Action.NUM_ACTIONS, p=probs))
        else:
            idx = int(np.argmax(probs))
        return Action.INDEX_TO_ACTION[idx], {"action_probs": probs}


def train_ppo_overcooked(
    layout_name: str,
    old_dynamics: bool = True,
    horizon: int = 400,
    partner: Optional[Agent] = None,
    total_timesteps: int = 32000,
    rollout_steps: int = 1600,
    ppo_epochs: int = 4,
    minibatch_size: int = 256,
    lr: float = 1e-3,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.05,
    vf_coef: float = 0.5,
    rew_shaping_horizon: int = 25000,
    hidden_sizes: Sequence[int] = (128, 128),
    seed: int = 0,
    device: str = "cpu",
) -> Tuple[ActorCritic, Dict[str, Any]]:
    """
    Trains `ActorCritic` via PPO in `OvercookedEnv` either in Self-Play (`partner=None`)
    or Human-Aware mode (`partner=PyTorchBCAgent(...)`).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    mdp = OvercookedGridworld.from_layout_name(layout_name, old_dynamics=old_dynamics)
    mlam = MediumLevelActionManager.from_pickle_or_compute(
        mdp, NO_COUNTERS_PARAMS, force_compute=False
    )
    env = OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0)

    dummy_obs = mdp.featurize_state(mdp.get_standard_start_state(), mlam)[0]
    obs_dim = int(len(dummy_obs))

    dev = torch.device(device)
    model = ActorCritic(obs_dim=obs_dim, hidden_sizes=hidden_sizes).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    num_updates = max(1, total_timesteps // rollout_steps)
    ep_sparse_returns: List[float] = []
    global_step = 0

    for _ in range(num_updates):
        obs_buf: List[np.ndarray] = []
        act_buf: List[int] = []
        logp_buf: List[float] = []
        rew_buf: List[float] = []
        done_buf: List[float] = []
        val_buf: List[float] = []

        steps_collected = 0
        while steps_collected < rollout_steps:
            env.reset()
            state = env.state
            rl_seat = int(np.random.randint(0, 2))
            if partner is not None:
                partner.reset()
                partner.set_agent_index(1 - rl_seat)
                partner.set_mdp(mdp)

            ep_sparse = 0.0
            while steps_collected < rollout_steps:
                f0, f1 = mdp.featurize_state(state, mlam)
                shaping_factor = (
                    max(0.0, 1.0 - global_step / float(rew_shaping_horizon))
                    if rew_shaping_horizon > 0
                    else 0.0
                )

                if partner is None:
                    x_both = torch.from_numpy(
                        np.stack([f0, f1], axis=0).astype(np.float32)
                    ).to(dev)
                    with torch.no_grad():
                        acts, logps, _, vals = model.get_action_and_value(x_both)
                    a0_idx, a1_idx = int(acts[0].item()), int(acts[1].item())
                    joint_act = (
                        Action.INDEX_TO_ACTION[a0_idx],
                        Action.INDEX_TO_ACTION[a1_idx],
                    )
                    next_state, sparse_r, done, env_info = env.step(joint_act)
                    shaped_r = sum(env_info.get("shaped_r_by_agent", [0.0, 0.0]))
                    total_r = float(sparse_r) + shaping_factor * float(shaped_r)

                    for p_i, a_i, lp_i, v_i, feat_i in [
                        (0, a0_idx, float(logps[0].item()), float(vals[0].item()), f0),
                        (1, a1_idx, float(logps[1].item()), float(vals[1].item()), f1),
                    ]:
                        obs_buf.append(np.asarray(feat_i, dtype=np.float32))
                        act_buf.append(a_i)
                        logp_buf.append(lp_i)
                        rew_buf.append(total_r)
                        done_buf.append(1.0 if done else 0.0)
                        val_buf.append(v_i)
                    steps_collected += 2
                    global_step += 1
                else:
                    rl_feat = np.asarray(f0 if rl_seat == 0 else f1, dtype=np.float32)
                    with torch.no_grad():
                        act_t, logp_t, _, val_t = model.get_action_and_value(
                            torch.from_numpy(rl_feat).unsqueeze(0).to(dev)
                        )
                    rl_idx = int(act_t.item())
                    rl_act = Action.INDEX_TO_ACTION[rl_idx]
                    p_act, _ = partner.action(state)
                    joint_act = (rl_act, p_act) if rl_seat == 0 else (p_act, rl_act)

                    next_state, sparse_r, done, env_info = env.step(joint_act)
                    shaped_r = sum(env_info.get("shaped_r_by_agent", [0.0, 0.0]))
                    total_r = float(sparse_r) + shaping_factor * float(shaped_r)

                    obs_buf.append(rl_feat)
                    act_buf.append(rl_idx)
                    logp_buf.append(float(logp_t.item()))
                    rew_buf.append(total_r)
                    done_buf.append(1.0 if done else 0.0)
                    val_buf.append(float(val_t.item()))
                    steps_collected += 1
                    global_step += 1

                ep_sparse += float(sparse_r)
                state = next_state
                if done:
                    ep_sparse_returns.append(ep_sparse)
                    break

        # Compute GAE advantages (for self-play interleaved pairs, step stride is 2; for BC-partner, stride is 1)
        stride = 2 if partner is None else 1
        n_steps = len(rew_buf)
        advantages = np.zeros(n_steps, dtype=np.float32)
        returns = np.zeros(n_steps, dtype=np.float32)

        for offset in range(stride):
            last_gae = 0.0
            idxs = list(range(offset, n_steps, stride))
            for pos in range(len(idxs) - 1, -1, -1):
                t = idxs[pos]
                nonterminal = 1.0 - done_buf[t]
                next_val = val_buf[idxs[pos + 1]] if pos + 1 < len(idxs) else 0.0
                delta = rew_buf[t] + gamma * next_val * nonterminal - val_buf[t]
                last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
                advantages[t] = last_gae
                returns[t] = advantages[t] + val_buf[t]

        b_obs = torch.from_numpy(np.stack(obs_buf, axis=0)).to(dev)
        b_acts = torch.tensor(act_buf, dtype=torch.long, device=dev)
        b_logp = torch.tensor(logp_buf, dtype=torch.float32, device=dev)
        b_adv = torch.from_numpy(advantages).to(dev)
        b_ret = torch.from_numpy(returns).to(dev)

        for _ in range(ppo_epochs):
            perm = np.random.permutation(n_steps)
            for start in range(0, n_steps, minibatch_size):
                mb = perm[start : start + minibatch_size]
                _, new_logp, entropy, new_val = model.get_action_and_value(
                    b_obs[mb], b_acts[mb]
                )
                ratio = (new_logp - b_logp[mb]).exp()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                ).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

    summary = {
        "layout_name": layout_name,
        "old_dynamics": old_dynamics,
        "obs_dim": obs_dim,
        "hidden_sizes": list(hidden_sizes),
        "mode": "ppo_sp" if partner is None else "ppo_bc",
        "episodes": len(ep_sparse_returns),
        "mean_last_5_sparse": round(
            float(np.mean(ep_sparse_returns[-5:])) if ep_sparse_returns else 0.0, 2
        ),
    }
    return model.cpu(), summary


def save_ppo_model(path: str, model: ActorCritic, metadata: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_ppo_model(
    path: str, device: str = "cpu"
) -> Tuple[ActorCritic, Dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload["metadata"]
    model = ActorCritic(
        obs_dim=int(meta["obs_dim"]), hidden_sizes=meta["hidden_sizes"]
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, meta
