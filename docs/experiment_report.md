# Does a self-play PPO chef help an imperfect teammate?

On **Cramped Room**, a PPO chef paired with an imperfect scripted partner averaged **3.375 orders in 200 steps**, compared with **2.20** when a uniformly random chef took the same seat. A hand-coded greedy chef performed best at **4.45 orders**. PPO improved throughput over random by **1.175 orders per episode (53%)**. Both pairings served at least one order in 37 of 40 episodes.

| Focal chef | Mean team orders ± SD | Mean team reward ± SD | Episodes with a delivery | Deliveries made by focal chef |
|---|---:|---:|---:|---:|
| Random | 2.20 ± 1.07 | 44.0 ± 21.34 | 37/40 | 1 of 88 |
| PPO | 3.375 ± 1.21 | 67.5 ± 24.26 | 37/40 | 56 of 135 |
| Greedy | 4.45 ± 0.50 | 89.0 ± 10.08 | 40/40 | 71 of 178 |

Each row uses seeds 10000–10039, with 20 episodes per seat. The other chef follows the same greedy planner with a 20% chance of waiting. Delivery credit identifies who performed the final serving action. Either chef can contribute ingredients or move a dish. The team measures capture those contributions. In this layout an order earns 20 points, so reward and order count measure the same outcome on different scales.

![Training curves and held-out evaluation](../results/ppo/main/performance.png)

## Training and independent checks

One shared stochastic actor-critic learned from scratch in self-play, using per-chef spatial observations, six primitive actions, PPO clipping, GAE, and training reward shaping. The final checkpoint was used directly. Training seed 7 ran for 800 episodes of 200 steps (160,000 environment steps, 320,000 player decisions) in 134 seconds on CPU. Mean self-play deliveries rose from 0 in the first 20 training episodes to 2.8 in the last 20. In a separate evaluation with two frozen copies of PPO, the team averaged **3.0 orders**, scoring in **18/20** episodes (seeds 11000–11019).

This experiment measures coordination with a simulated partner on one kitchen. A later [human-play comparison](human_trials.md#follow-up-with-the-human-player) evaluated the original and fine-tuned chefs with the same human teammate. Transfer to other players and layouts remains open. A single training seed cannot establish how often retraining achieves this performance. Standard deviations above describe episode variability for this checkpoint.

## Reproduce in Windows Git Bash

Run from the root of the project on the `ppo_implementation` branch. The experiment ran from source using Python 3.11.9, CPU PyTorch 2.14.0, NumPy 1.26.4, SciPy 1.17.1, Gymnasium 1.3.0, pygame-ce 2.5.8, and OpenCV 4.10.0. These instructions cover this experiment. The upstream package installation specifies Python 3.10 and a different Torch minimum.

To use the course environment and project-local dependencies already on this machine:

```bash
export PATH="$(cd '../../repo/csce642-deepRL/.venv/Scripts' && pwd):$PATH"
export PYTHONPATH='src;.ppo-deps'
export PYTHONUTF8=1
```

Alternatively, create a clean Python 3.11 environment for this experiment:

```bash
python -m venv .venv
export PATH="$(pwd)/.venv/Scripts:$PATH"
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 scipy==1.17.1 gymnasium==1.3.0 pygame-ce==2.5.8 opencv-python-headless==4.10.0.84 ipywidgets==8.1.9 dill==0.4.1 tqdm==4.70.1 matplotlib==3.11.2
export PYTHONPATH=src PYTHONUTF8=1
```

The following commands write new results to a separate directory. For a quick class demonstration, skip training and pass `--checkpoint results/ppo/main/policy.pt` to the evaluation command.

```bash
PPO=human_aware_rl.ppo.class_project
OUT=results/ppo/reproduction
python testing/overcooked_test.py
python -m unittest discover -s testing -p 'class_ppo_test.py'
python -m "$PPO" train --out results/ppo/smoke-repro --episodes 2 --horizon 24
python -m "$PPO" evaluate --out results/ppo/smoke-repro --episodes 2 --horizon 24
python -m "$PPO" train --out "$OUT" --layout cramped_room --partner self --seed 7 --episodes 800 --horizon 200
python -m "$PPO" evaluate --out "$OUT" --partner imperfect --seed 10000 --episodes 40
python -m human_aware_rl.ppo.class_summary "$OUT"
python -m "$PPO" evaluate --out "$OUT/self_play" --checkpoint "$OUT/policy.pt" --partner self --episodes 20 --seed 11000
```

Evaluation runs all three focal policies with the same settings. The main experiment directory contains the checkpoint, its configuration and elapsed time, per-episode training and evaluation CSVs, the summary table, and the figure. The self-play CSV labels the focal policy in each row. Filter to `policy=ppo` for the two-PPO result. See [the design notes](ppo_design.md) for hyperparameters, game rules and the partner definition.

## Verification

The original core environment suite passed all 53 tests. Three additional PPO tests verified environment reset and rollout shapes, recorded action probabilities, GAE against hand calculations, clipping for both advantage signs, a real parameter update, checkpoint reload, and repeatable seeded evaluation. A separate smoke command exercised the CLI end to end before the main run.

The first full-suite run had one failure in the stochastic layout-schedule test. After the new PPO tests were changed to restore the caller's random state and Torch thread count, the final full suite passed **97/97** in 107 seconds. Reproduce it with `SDL_VIDEODRIVER=dummy python -m unittest discover -s testing -p '*_test.py'`. A first run may take several extra minutes to construct layout-planner caches.
