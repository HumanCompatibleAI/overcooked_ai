import torch

from human_aware_rl.ppo.class_project import ActorCritic
from overcooked_ai_py.mdp.actions import Action


class DemoChef:
    def __init__(self, checkpoint, seat):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = saved["config"]
        self.seat = seat
        self.model = ActorCritic(saved["weights"]["body.0.weight"].shape[1])
        self.model.load_state_dict(saved["weights"])
        self.model.eval()

    def bind_kitchen(self, mdp):
        self.mdp = mdp

    def reset(self):
        pass  # The trained feed-forward policy has no episode state.

    @torch.inference_mode()
    def action(self, state):
        obs = self.mdp.lossless_state_encoding(state, self.config["horizon"])[self.seat]
        policy, _ = self.model(torch.as_tensor(obs, dtype=torch.float32).flatten())
        return Action.ALL_ACTIONS[policy.sample().item()], {}
