
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
import config


class OvercookedInterface:
    """
    Interface between the RL agents and the Overcooked-AI environment.

    Agents interact with this class instead of directly interacting with
    OvercookedEnv. This keeps the learning algorithm independent from the
    underlying game implementation.
    """

    def __init__(
        self,
        layout_name=config.LAYOUT_NAME,
        horizon=config.HORIZON,
    ):
        self.layout_name = layout_name
        self.horizon = horizon

        self.mdp = OvercookedGridworld.from_layout_name(
            layout_name,
        )

        self.env = OvercookedEnv.from_mdp(
            self.mdp,
            horizon=horizon,
        )

        self.state = None

    def reset(self):
        """
        Reset the environment and return the initial observations.

        Returns:
            observations: Tuple containing the observations of both players.
        """
        # OvercookedEnv.reset() returns None; it stores the start state on env.state
        self.env.reset()
        self.state = self.env.state

        return self.get_observations()

    def get_observations(self):
        """
        Return the observations for both players.

        Returns:
            (obs_player_0, obs_player_1)
        """
        return self.mdp.featurize_state(self.state, self.env.mlam)

    def step(self, joint_action):
        """
        Execute one joint action.

        Args:
            joint_action: Tuple of discrete action indices
                          (action_player_0, action_player_1)

        Returns:
            next_observations: Observations for both players
            reward: Shared team reward
            done: Whether the episode has ended
            info: Additional environment information
        """
        actions = tuple(
            Action.INDEX_TO_ACTION[index]
            for index in joint_action
        )

        self.state, reward, done, info = self.env.step(actions)

        next_observations = self.get_observations()

        return next_observations, reward, done, info

    def get_state(self):
        """
        Return the current underlying Overcooked state.

        Useful for visualization, debugging, and inspecting trajectories.
        """
        return self.state
