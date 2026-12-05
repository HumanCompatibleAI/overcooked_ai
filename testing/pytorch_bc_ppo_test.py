import os
import tempfile
import unittest

import numpy as np

from overcooked_ai_py.agents.agent import AgentPair, GreedyHumanModel
from overcooked_ai_py.agents.benchmarking import AgentEvaluator
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, SoupState
from overcooked_ai_py.planning.planners import (
    NO_COUNTERS_PARAMS,
    MediumLevelActionManager,
)

try:
    import torch  # noqa: F401
    from human_aware_rl.pytorch import (
        OFFICIAL_LAYOUT_DIRS,
        PyTorchBCAgent,
        PyTorchPPOAgent,
        load_bc_model,
        load_official_bc_agent,
        load_official_rllib_agent,
        load_ppo_model,
        save_bc_model,
        save_ppo_model,
        train_bc_model,
        train_ppo_overcooked,
    )

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TestCoreMdpAndPlannerFixes(unittest.TestCase):
    """
    Runs unconditionally in base CI (`uv pip install -e .`, without optional `[pytorch]`):
      1. Verifies `featurize_state` binds `idx` per player when holding soup (closes Issue #165).
      2. Verifies `GreedyHumanModel` runs without `AssertionError` on multi-recipe v2 layouts.
    """

    def test_featurize_state_held_soup_player_indexing_165(self):
        mdp = OvercookedGridworld.from_layout_name("cramped_room", old_dynamics=True)
        mlam = MediumLevelActionManager.from_pickle_or_compute(
            mdp, NO_COUNTERS_PARAMS, force_compute=False
        )
        state = mdp.get_standard_start_state()
        state.players[0].set_object(
            SoupState.get_soup(
                state.players[0].position,
                num_onions=3,
                num_tomatoes=0,
                finished=True,
            )
        )
        f0, f1 = mdp.featurize_state(state, mlam)
        self.assertEqual(len(f0), len(f1))
        # Player 0 holds a 3-onion soup (ego closest-soup dx,dy = (0,0) at indices 14:16, n_onions=3 at index 16)
        self.assertEqual(tuple(f0[14:16]), (0.0, 0.0))
        self.assertEqual(float(f0[16]), 3.0)

    def test_greedy_human_model_multi_recipe_v2_layouts(self):
        for layout in ("counter_circuit", "asymmetric_advantages_tomato"):
            mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=False)
            mlam = MediumLevelActionManager.from_pickle_or_compute(
                mdp, NO_COUNTERS_PARAMS, force_compute=False
            )
            ae = AgentEvaluator.from_layout_name(
                mdp_params={"layout_name": layout, "old_dynamics": False},
                env_params={"horizon": 60},
            )
            pair = AgentPair(GreedyHumanModel(mlam), GreedyHumanModel(mlam))
            trajs = ae.evaluate_agent_pair(pair, num_games=1, info=False)
            AgentEvaluator.check_trajectories(trajs, verbose=False)


@unittest.skipUnless(
    _HAS_TORCH,
    "Optional [pytorch] extra not installed; install with `pip install -e '.[pytorch]'`",
)
class TestPyTorchBCAndPPO(unittest.TestCase):
    """
    End-to-end verification of `human_aware_rl.pytorch` (closes Issue #162):
      1. Loads all 15 official pre-trained BAIR checkpoints (`Rllib*SP`, `Rllib*BC`,
         and TF2 `bc_params`) directly into PyTorch without TensorFlow or Ray RLlib.
      2. Trains `BC_train` and `BC_test` models on real 2019 human demonstrations.
      3. Trains `PPO_SP` and Human-Aware `PPO_BC` and verifies trajectories.
    """

    def test_official_bair_rllib_and_bc_checkpoints_in_pytorch(self):
        for layout in OFFICIAL_LAYOUT_DIRS:
            sp_agent = load_official_rllib_agent(layout, mode="sp")
            bc_ppo_agent = load_official_rllib_agent(layout, mode="bc")
            bc_agent = load_official_bc_agent(layout)
            self.assertGreater(sp_agent.global_timestep, 1_000_000)
            self.assertGreater(bc_ppo_agent.global_timestep, 1_000_000)
            self.assertEqual(bc_agent.metadata["obs_dim"], 96)

        ae = AgentEvaluator.from_layout_name(
            mdp_params={"layout_name": "cramped_room", "old_dynamics": True},
            env_params={"horizon": 400},
        )
        np.random.seed(42)
        sp_pair = AgentPair(
            load_official_rllib_agent("cramped_room", mode="sp"),
            load_official_rllib_agent("cramped_room", mode="sp"),
        )
        res = ae.evaluate_agent_pair(sp_pair, num_games=1, info=False)
        AgentEvaluator.check_trajectories(res, verbose=False)
        self.assertGreaterEqual(float(res["ep_returns"][0]), 180.0)

        np.random.seed(42)
        bc_pair = AgentPair(
            load_official_rllib_agent("cramped_room", mode="bc"),
            load_official_bc_agent("cramped_room"),
        )
        res_bc = ae.evaluate_agent_pair(bc_pair, num_games=1, info=False)
        AgentEvaluator.check_trajectories(res_bc, verbose=False)
        self.assertGreaterEqual(float(res_bc["ep_returns"][0]), 120.0)

    def test_bc_train_and_eval_on_real_human_data(self):
        model, meta = train_bc_model(
            layout_name="cramped_room",
            dataset_type="train",
            epochs=15,
            max_samples=4000,
            seed=0,
        )
        self.assertGreater(meta["val_accuracy"], 0.45)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "bc_cramped.pt")
            save_bc_model(ckpt, model, meta)
            loaded_model, loaded_meta = load_bc_model(ckpt)

        ae = AgentEvaluator.from_layout_name(
            mdp_params={"layout_name": "cramped_room", "old_dynamics": True},
            env_params={"horizon": 100},
        )
        np.random.seed(0)
        pair = AgentPair(
            PyTorchBCAgent(loaded_model, loaded_meta),
            PyTorchBCAgent(loaded_model, loaded_meta),
        )
        trajs = ae.evaluate_agent_pair(pair, num_games=1, info=False)
        AgentEvaluator.check_trajectories(trajs, verbose=False)

    def test_ppo_sp_and_ppo_bc_training_and_zsc_eval(self):
        bc_train_m, bc_train_meta = train_bc_model(
            layout_name="cramped_room",
            dataset_type="train",
            epochs=10,
            max_samples=2000,
            seed=1,
        )
        bc_test_m, bc_test_meta = train_bc_model(
            layout_name="cramped_room",
            dataset_type="test",
            epochs=10,
            max_samples=2000,
            seed=2,
        )
        bc_partner = PyTorchBCAgent(bc_train_m, bc_train_meta)

        ppo_sp_m, sp_meta = train_ppo_overcooked(
            layout_name="cramped_room",
            partner=None,
            horizon=100,
            total_timesteps=800,
            rollout_steps=400,
            seed=0,
        )
        ppo_bc_m, bc_ppo_meta = train_ppo_overcooked(
            layout_name="cramped_room",
            partner=bc_partner,
            horizon=100,
            total_timesteps=800,
            rollout_steps=400,
            seed=0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            p_ckpt = os.path.join(tmpdir, "ppo_bc.pt")
            save_ppo_model(p_ckpt, ppo_bc_m, bc_ppo_meta)
            loaded_ppo, _ = load_ppo_model(p_ckpt)

        ae = AgentEvaluator.from_layout_name(
            mdp_params={"layout_name": "cramped_room", "old_dynamics": True},
            env_params={"horizon": 100},
        )
        zsc_pair = AgentPair(
            PyTorchPPOAgent(loaded_ppo),
            PyTorchBCAgent(bc_test_m, bc_test_meta),
        )
        trajs = ae.evaluate_agent_pair(zsc_pair, num_games=1, info=False)
        AgentEvaluator.check_trajectories(trajs, verbose=False)
        self.assertEqual(sp_meta["mode"], "ppo_sp")
        self.assertEqual(bc_ppo_meta["mode"], "ppo_bc")


if __name__ == "__main__":
    unittest.main()
