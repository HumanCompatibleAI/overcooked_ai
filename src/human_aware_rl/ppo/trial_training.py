"""Fine-tune the class PPO from human trial failure states and compare paired rollouts."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from human_aware_rl.ppo.class_project import (
    ActorCritic, Kitchen, blocks_full_pot, collect, facing_full_pot, save_rows, seed_all, update,
)
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState


class TrialReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Expected a plain demo trajectory")


def analyze(path, kitchen):
    with path.open("rb") as f:
        rows = TrialReader(f).load()["trajectory"]
    blocked = futile = streak = longest = 0
    starts = []
    for i, row in enumerate(rows):
        if row["layout_name"] != "cramped_room" or row["player_1_is_human"] or not row["player_0_is_human"]:
            raise ValueError(f"Unexpected trial conditions in {path}")
        state = OvercookedState.from_dict(json.loads(row["state"]))
        obstructs = blocks_full_pot(state, kitchen.env.mdp, 1)
        blocked += int(obstructs)
        futile += int(obstructs and facing_full_pot(state, kitchen.env.mdp, 1)
                      and json.loads(row["joint_action"])[1] == "interact")
        streak = streak + 1 if obstructs else 0
        longest = max(longest, streak)
        if streak == 4:
            # One start per incident, shortly before the chef occupied the access tile.
            starts.append(OvercookedState.from_dict(json.loads(rows[max(0, i-6)]["state"])))
    return dict(round=path.parent.name, steps=len(rows), seconds=rows[-1]["time_elapsed"],
                orders=sum(r["reward"] > 0 for r in rows), blocked_steps=blocked,
                futile_interacts=futile, longest_block=longest, incidents=len(starts)), starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=480)
    parser.add_argument("--eval-pairs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--rounds", type=Path, nargs="+", required=True,
                        help="Original human result.pkl files; newest two reserved for evaluation")
    args = parser.parse_args()
    if len(set(args.rounds)) < 3 or len(set(args.rounds)) != len(args.rounds) or min(args.episodes, args.eval_pairs) < 1:
        parser.error("Supply at least three distinct rounds and positive episode counts")
    args.out.mkdir(parents=True, exist_ok=False)
    seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    kitchen = Kitchen("cramped_room", 200)
    baseline = torch.load("results/ppo/main/policy.pt", weights_only=True, map_location="cpu")
    model = ActorCritic(kitchen.obs().shape[1])
    model.load_state_dict(baseline["weights"])
    opt = torch.optim.Adam(model.parameters(), lr=0.00015)
    practice, holdout, stats = [], [], []
    for i, path in enumerate(sorted(args.rounds)):
        row, incidents = analyze(path, kitchen)
        train = i < len(args.rounds)-2
        (practice if train else holdout).extend(incidents)
        stats.append(dict(split="practice" if train else "holdout", **row))
    save_rows(args.out / "human_trials.csv", stats)
    if not practice or not holdout:
        raise ValueError("Both splits need at least one observed blockage")
    batches, logs = [], []
    for i in range(args.episodes):
        target = i % 4 in (0, 2)
        start = practice[rng.integers(len(practice))] if target else None
        partner = "self" if i % 4 == 3 else "imperfect"
        batch, metrics = collect(kitchen, model, partner, 1, rng, start, pot_penalty=1.)
        logs.append(dict(episode=i+1, practice_start=target, partner=partner, **metrics))
        batches.append(batch)
        if len(batches) == 4 or i+1 == args.episodes:
            update(model, opt, batches)
            batches.clear()
    save_rows(args.out / "training.csv", logs)
    config = dict(layout="cramped_room", horizon=200, parent="results/ppo/main/policy.pt",
                  episodes=args.episodes, seed=args.seed, penalty=1., lr=0.00015)
    torch.save(dict(weights=model.state_dict(), config=config), args.out / "policy.pt")
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    original = ActorCritic(kitchen.obs().shape[1])
    original.load_state_dict(baseline["weights"])
    rows = []
    for condition in ("normal", "heldout"):
        for i in range(args.eval_pairs):
            start = holdout[i % len(holdout)] if condition == "heldout" else None
            for label, policy in (("original", original), ("candidate", model)):
                seed = 30000 + i
                seed_all(seed)
                _, metrics = collect(kitchen, policy, "imperfect", 1, np.random.default_rng(seed), start)
                rows.append(dict(condition=condition, policy=label, seed=seed, **metrics))
    save_rows(args.out / "comparison.csv", rows)
    for condition in ("normal", "heldout"):
        for label in ("original", "candidate"):
            selected = [r for r in rows if r["condition"] == condition and r["policy"] == label]
            print(condition, label, {k: np.mean([r[k] for r in selected]).item()
                                     for k in ("orders", "blocked_steps", "futile_interacts")})


if __name__ == "__main__":
    main()
