"""Small CPU PPO experiment on the native two-player Overcooked environment."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from overcooked_ai_py.agents.agent import GreedyHumanModel
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


class Kitchen:
    def __init__(self, layout, horizon):
        mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=True)
        self.env = OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0)
        self.bots = [GreedyHumanModel(self.env.mlam) for _ in range(2)]
        self.reset()

    def reset(self):
        self.env.reset(regen_mdp=False)
        for i, bot in enumerate(self.bots):
            bot.reset()
            bot.set_mdp(self.env.mdp)
            bot.set_agent_index(i)

    def obs(self):
        maps = self.env.lossless_state_encoding_mdp(self.env.state)
        return torch.from_numpy(np.asarray(maps, dtype=np.float32).reshape(2, -1))

    def scripted(self, i, mode, rng):
        if mode == "random":
            return int(rng.integers(Action.NUM_ACTIONS))
        if mode == "imperfect" and rng.random() < 0.2:
            return Action.ACTION_TO_INDEX[Action.STAY]
        action, _ = self.bots[i].action(self.env.state)
        return Action.ACTION_TO_INDEX[action]

    def step(self, actions):
        _, sparse, done, info = self.env.step(tuple(Action.ALL_ACTIONS[i] for i in actions))
        return sparse, sum(info["shaped_r_by_agent"]), done

    def orders(self):
        return sum(map(len, self.env.game_stats["soup_delivery"]))


class ActorCritic(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(size, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, Action.NUM_ACTIONS)
        self.critic = nn.Linear(64, 1)

    def forward(self, obs):
        features = self.body(obs)
        return Categorical(logits=self.actor(features)), self.critic(features).squeeze(-1)


def advantages(rewards, values, gamma=0.99, lam=0.95):
    """One complete finite-horizon episode; columns are independent player trajectories."""
    out = torch.zeros_like(values)
    next_value = carry = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        carry = delta + gamma * lam * carry
        out[t] = carry
        next_value = values[t]
    return out, out + values


def policy_loss(ratio, adv):
    return -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()


def collect(kitchen, model, partner, seat, rng, start_state=None, pot_penalty=0.0):
    kitchen.reset()
    if start_state is not None:
        kitchen.env.state = start_state.deepcopy()
        kitchen.env.state.timestep = 0
    states, actions, old_logs, values, rewards = [], [], [], [], []
    seats = [0, 1] if partner == "self" else [seat]
    sparse_total = shaped_total = 0
    obstructed_steps = futile_interacts = 0
    with torch.no_grad():
        while True:
            obs = kitchen.obs()[seats]
            dist, value = model(obs)
            action = dist.sample()
            joint = [0, 0]
            for i, a in zip(seats, action.tolist()):
                joint[i] = a
            if partner != "self":
                joint[1-seat] = kitchen.scripted(1-seat, partner, rng)
            blocked = blocks_full_pot(kitchen.env.state, kitchen.env.mdp, seat)
            futile = (blocked and joint[seat] == Action.ACTION_TO_INDEX[Action.INTERACT]
                      and facing_full_pot(kitchen.env.state, kitchen.env.mdp, seat))
            sparse, shaped, done = kitchen.step(joint)
            obstructed_steps += int(blocked)
            futile_interacts += int(futile)
            sparse_total += sparse
            shaped_total += shaped
            states.append(obs)
            actions.append(action)
            old_logs.append(dist.log_prob(action))
            values.append(value)
            rewards.append((sparse + shaped - pot_penalty * (int(blocked) + int(futile))) / 10)
            if done:
                break
    adv, returns = advantages(rewards, torch.stack(values))
    batch = (torch.cat(states), torch.cat(actions), torch.cat(old_logs), adv.flatten(), returns.flatten())
    metrics = dict(reward=sparse_total, orders=kitchen.orders(), steps=len(rewards),
                   training_return=sum(rewards), shaping=shaped_total,
                   blocked_steps=obstructed_steps, futile_interacts=futile_interacts)
    return batch, metrics


def blocks_full_pot(state, mdp, seat):
    player = state.players[seat]
    if not player.has_object() or player.get_object().name != "onion":
        return False
    x, y = player.position
    return any(abs(x-px) + abs(y-py) == 1 and state.has_object((px, py))
               and state.get_object((px, py)).is_full for px, py in mdp.get_pot_locations())


def facing_full_pot(state, mdp, seat):
    player = state.players[seat]
    target = Action.move_in_direction(player.position, player.orientation)
    return target in mdp.get_pot_locations() and state.has_object(target) and state.get_object(target).is_full


def update(model, opt, episodes):
    obs, act, old, adv, returns = [torch.cat(parts) for parts in zip(*episodes)]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for _ in range(4):
        for idx in torch.randperm(len(obs)).split(128):
            dist, value = model(obs[idx])
            ratio = (dist.log_prob(act[idx]) - old[idx]).exp()
            loss = (policy_loss(ratio, adv[idx]) + 0.5 * (returns[idx] - value).square().mean()
                    - 0.01 * dist.entropy().mean())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()


def save_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def train(args, kitchen, model):
    opt = torch.optim.Adam(model.parameters(), lr=0.0003)
    rng = np.random.default_rng(args.seed)
    rows, batches = [], []
    start = time.monotonic()
    for ep in range(args.episodes):
        batch, metrics = collect(kitchen, model, args.partner, ep % 2, rng)
        rows.append(dict(episode=ep + 1, **metrics))
        batches.append(batch)
        if len(batches) == 4 or ep + 1 == args.episodes:
            update(model, opt, batches)
            batches.clear()
    config = dict(layout=args.layout, horizon=args.horizon, episodes=args.episodes, seed=args.seed,
                  partner=args.partner, seconds=time.monotonic()-start, checkpoint=str(args.checkpoint))
    torch.save(dict(config=config, weights=model.state_dict()), args.checkpoint)
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    save_rows(args.out / "training.csv", rows)


@torch.no_grad()
def evaluate(args, kitchen, model):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["config"]["layout"] != args.layout:
        raise ValueError("Use the checkpoint training layout")
    model.load_state_dict(checkpoint["weights"])
    rows = []
    for ep in range(args.episodes):
        seat = ep % 2
        for policy in ("ppo", "random", "greedy"):
            seed = args.seed + ep
            seed_all(seed)
            partner_rng, focal_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
            kitchen.reset()
            total = 0
            while True:
                joint = [0, 0]
                dist, _ = model(kitchen.obs())
                # Sample the trained stochastic policy; all runs use recorded seeds.
                joint[seat] = (int(dist.sample()[seat]) if policy == "ppo"
                               else kitchen.scripted(seat, policy, focal_rng))
                joint[1-seat] = (int(dist.sample()[1-seat]) if args.partner == "self"
                                 else kitchen.scripted(1-seat, args.partner, partner_rng))
                sparse, _, done = kitchen.step(joint)
                total += sparse
                if done:
                    break
            deliveries = kitchen.env.game_stats["soup_delivery"]
            rows.append(dict(policy=policy, partner=args.partner, layout=args.layout, seat=seat,
                             seed=seed, reward=total, orders=kitchen.orders(),
                             focal_deliveries=len(deliveries[seat]), partner_deliveries=len(deliveries[1-seat]),
                             steps=kitchen.env.state.timestep))
    save_rows(args.out / "evaluation.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "evaluate"])
    p.add_argument("--layout", default="cramped_room")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--partner", choices=["self", "imperfect", "greedy", "random"])
    args = p.parse_args()
    if min(args.horizon, args.episodes) < 1:
        p.error("episodes and horizon must be positive")
    args.partner = args.partner or ("self" if args.mode == "train" else "imperfect")
    args.out.mkdir(exist_ok=True, parents=True)
    args.checkpoint = args.checkpoint or args.out / "policy.pt"
    seed_all(args.seed)
    kitchen = Kitchen(args.layout, args.horizon)
    model = ActorCritic(kitchen.obs().shape[1])
    (train if args.mode == "train" else evaluate)(args, kitchen, model)


if __name__ == "__main__":
    main()
