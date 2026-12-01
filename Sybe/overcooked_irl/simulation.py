"""Running games and packaging the results. No rendering or UI in here."""
from dataclasses import dataclass

from overcooked_ai_py.agents.agent import AgentPair, RandomAgent
from overcooked_ai_py.agents.benchmarking import AgentEvaluator

def make_evaluator(layout_name, horizon):
    return AgentEvaluator.from_layout_name(
        mdp_params={"layout_name": layout_name},
        env_params={"horizon": horizon},
    )

def run_games(agent_pair, layout_name, horizon, num_games=1):
    """Play games with any AgentPair and return the library's trajectories dict."""
    print(f"Simulating {num_games} game(s) on '{layout_name}' for {horizon} steps...")
    evaluator = make_evaluator(layout_name, horizon)
    return evaluator.evaluate_agent_pair(agent_pair, num_games=num_games)