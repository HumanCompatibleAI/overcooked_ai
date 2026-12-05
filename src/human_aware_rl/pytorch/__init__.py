"""
Modern PyTorch Behavioral Cloning (BC), Human-Aware PPO, and zero-TF/zero-Ray
official BAIR checkpoint loaders for Overcooked-AI (closes Issue #162).
"""

from human_aware_rl.pytorch.bc import (
    BCNetwork,
    PyTorchBCAgent,
    load_bc_model,
    load_human_bc_dataset,
    save_bc_model,
    train_bc_model,
)
from human_aware_rl.pytorch.ppo import (
    ActorCritic,
    PyTorchPPOAgent,
    load_ppo_model,
    save_ppo_model,
    train_ppo_overcooked,
)
from human_aware_rl.pytorch.rllib_compat import (
    OFFICIAL_LAYOUT_DIRS,
    OfficialRllibPPOAgent,
    RllibConvPPONetwork,
    load_official_bc_agent,
    load_official_rllib_agent,
    parse_tf2_checkpoint_bundle,
)

__all__ = [
    "BCNetwork",
    "PyTorchBCAgent",
    "load_human_bc_dataset",
    "train_bc_model",
    "save_bc_model",
    "load_bc_model",
    "ActorCritic",
    "PyTorchPPOAgent",
    "train_ppo_overcooked",
    "save_ppo_model",
    "load_ppo_model",
    "OFFICIAL_LAYOUT_DIRS",
    "RllibConvPPONetwork",
    "OfficialRllibPPOAgent",
    "load_official_rllib_agent",
    "load_official_bc_agent",
    "parse_tf2_checkpoint_bundle",
]
