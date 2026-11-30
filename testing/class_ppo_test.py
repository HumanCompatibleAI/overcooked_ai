import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from human_aware_rl.ppo.class_project import (
    ActorCritic, Kitchen, advantages, blocks_full_pot, collect, evaluate, facing_full_pot,
    policy_loss, seed_all, train,
)
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState
import numpy as np


class PPOTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        seed_all(7)
        self.kitchen = Kitchen("cramped_room", 8)
        self.model = ActorCritic(self.kitchen.obs().shape[1])

    def test_rollout(self):
        obs = self.kitchen.obs()
        dist, value = self.model(obs)
        self.assertEqual(dist.probs.shape, (2, 6))
        self.assertEqual(value.shape, (2,))
        batch, metrics = collect(self.kitchen, self.model, "self", 0, np.random.default_rng(7))
        self.assertEqual(batch[0].shape, (16, obs.shape[1]))
        self.assertEqual(metrics["steps"], 8)
        self.assertTrue(((batch[1] >= 0) & (batch[1] < 6)).all())
        torch.testing.assert_close(self.model(batch[0])[0].log_prob(batch[1]), batch[2])
        self.kitchen.reset()
        torch.testing.assert_close(self.kitchen.obs(), obs)

    def test_gae_and_clip(self):
        adv, returns = advantages([1., 2.], torch.tensor([[1.], [0.5]]), gamma=0.5, lam=1.)
        torch.testing.assert_close(returns.flatten(), torch.tensor([2., 2.]))
        torch.testing.assert_close(adv.flatten(), torch.tensor([1., 1.5]))
        loss = policy_loss(torch.tensor([1.5, 0.5]), torch.tensor([1., -1.]))
        self.assertAlmostEqual(loss.item(), -0.2, places=6)

    def test_full_pot_access(self):
        state, mdp = self.kitchen.env.state, self.kitchen.env.mdp
        pot, access = (2, 0), (2, 1)
        chef = state.players[1]
        chef.update_pos_and_or(access, (0, -1))
        chef.set_object(ObjectState("onion", access))
        self.assertFalse(blocks_full_pot(state, mdp, 1))
        state.add_object(SoupState.get_soup(pot, num_onions=3, finished=True))
        self.assertTrue(blocks_full_pot(state, mdp, 1))
        self.assertTrue(facing_full_pot(state, mdp, 1))
        chef.update_pos_and_or(access, (1, 0))
        self.assertTrue(blocks_full_pot(state, mdp, 1))
        self.assertFalse(facing_full_pot(state, mdp, 1))
        chef.remove_object()
        chef.set_object(ObjectState("dish", access))
        self.assertFalse(blocks_full_pot(state, mdp, 1))

    def test_train_reload_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = Namespace(out=out, episodes=2, horizon=8, seed=7, layout="cramped_room",
                             checkpoint=out / "policy.pt", partner="self")
            before = self.model.actor.weight.detach().clone()
            train(args, self.kitchen, self.model)
            self.assertFalse(torch.equal(before, self.model.actor.weight))
            args.partner = "imperfect"
            fresh = ActorCritic(self.kitchen.obs().shape[1])
            evaluate(args, self.kitchen, fresh)
            torch.testing.assert_close(self.model.actor.weight, fresh.actor.weight)
            first = (out / "evaluation.csv").read_bytes()
            evaluate(args, self.kitchen, fresh)
            self.assertEqual(first, (out / "evaluation.csv").read_bytes())
