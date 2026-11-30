# Fine-tuning from human play

In the five new 30-second games the original green chef and the human delivered 11 orders (2.2 per round). The AI made 137 interact attempts while holding an onion and facing a full pot. Across 905 game steps it occupied the pot access tile with an onion for 190 steps. Cramped Room has only one walkable tile next to its pot.

We reserved the final two entire human games for evaluation. From the earlier five games (including the first short game and the 100-second game), we found 18 incidents lasting at least four steps. Each contributed one kitchen snapshot shortly before or at onset. The last two games contributed five separate test incidents. See `results/ppo/human-v2/human_trials.csv` for per-game counts and split membership.

Starting from the original weights, we trained for 480 episodes of 200 steps. Half began at sampled practice snapshots with a fresh episode clock and an imperfect greedy partner, one quarter used ordinary starts with that partner, and one quarter used ordinary self-play. PPO sampled fresh actions at every step. In addition to the existing training rewards, blocking pot access with an onion costs one shaping point per step, plus one for trying to add it to the full pot. The penalty applies to the green seat. Evaluation measures actual deliveries and raw blockage counts.

| Start condition | Original → v2 mean orders | Original → v2 mean blocked steps | Original → v2 mean futile interactions |
|---|---:|---:|---:|
| Fresh kitchen | 3.475 → 3.975 | 28.075 → 4.100 | 11.575 → 0.500 |
| Snapshot from a held-out game | 4.125 → 4.675 | 34.750 → 6.475 | 16.525 → 1.725 |

Each row uses 40 paired 200-step simulations per checkpoint with matched seeds and an imperfect scripted teammate. Snapshot runs restart the clock and cycle through five incidents, so these are repeated simulated continuations from two games.

## Follow-up with the human player

The same player completed seven new 30-second rounds with the frozen v2 checkpoint on Cramped Room. All seven recordings reached the timer limit. In chronological order the team delivered **2, 2, 2, 2, 3, 3, and 2 orders**. The comparison uses the five designated 30-second baseline rounds with the original chef. The initial practice game and the 100-second diagnostic game are excluded from this table.

| Human-play measure | Original (5 rounds) | v2 (7 rounds) |
|---|---:|---:|
| Mean orders per 30-second round | 2.20 | 2.29 |
| Steps blocking the full pot while holding an onion | 190 / 905 (21.0%) | 1 / 1,267 (0.08%) |
| Attempts to add an onion to a full pot | 137 | 0 |

Full-pot blocking nearly disappeared in these trials. Delivery rates were similar. One player tested the checkpoints in sequence, so the small difference in orders cannot establish a general improvement in throughput.

The player also observed the AI continuing to hold a plate while the human was already waiting with one. Both chefs held plates simultaneously in three of seven v2 games (36 steps total). Whether setting down the second plate and fetching an onion would improve the next delivery remains a question for a future experiment.

To reproduce in the original experiment's Python environment from Git Bash, pass the same seven original rounds, ordered by timestamp. The output directory must be new:

```bash
python -m human_aware_rl.ppo.trial_training --out results/ppo/reproduce-human-v2 --rounds results/human-play/cramped_room/Old/HA/2026-11-29_20-{40-52,42-10,50-39,51-14,51-47,52-20,52-52}/result.pkl
```
