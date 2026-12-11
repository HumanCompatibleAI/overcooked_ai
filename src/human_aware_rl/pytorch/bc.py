"""
PyTorch Behavioral Cloning (BC) on Overcooked-AI human gameplay datasets
(`2019_hh_trials_{train,test}.pickle` and `2020_hh_trials_{train,test}.pickle`).

Implements the Carroll et al. (NeurIPS 2019) human-proxy training & stuck-state
unblocking protocol without TensorFlow or Ray RLlib dependencies.
"""

from __future__ import annotations

import json
import os
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from human_aware_rl.static import (
    CLEAN_2019_HUMAN_DATA_ALL,
    CLEAN_2019_HUMAN_DATA_TEST,
    CLEAN_2019_HUMAN_DATA_TRAIN,
    CLEAN_2020_HUMAN_DATA_ALL,
    CLEAN_2020_HUMAN_DATA_TEST,
    CLEAN_2020_HUMAN_DATA_TRAIN,
    LAYOUTS_WITH_DATA_2019,
    LAYOUTS_WITH_DATA_2020,
)
from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState
from overcooked_ai_py.planning.planners import (
    NO_COUNTERS_PARAMS,
    MediumLevelActionManager,
)

# In the 2019 human trial dataframe, `forced_coordination` is stored under `random0`
# and `counter_circuit_o_1order` is stored under `random3`.
CANONICAL_TO_DF_LAYOUT = {
    "forced_coordination": "random0",
    "counter_circuit_o_1order": "random3",
}


def _resolve_df_and_path(
    layout_name: str, dataset_type: str = "train", data_path: Optional[str] = None
) -> Tuple[str, str, bool]:
    df_layout = CANONICAL_TO_DF_LAYOUT.get(layout_name, layout_name)
    if data_path is not None:
        is_2019 = df_layout in LAYOUTS_WITH_DATA_2019
        return df_layout, data_path, is_2019

    if df_layout in LAYOUTS_WITH_DATA_2019:
        mapping = {
            "train": CLEAN_2019_HUMAN_DATA_TRAIN,
            "test": CLEAN_2019_HUMAN_DATA_TEST,
            "all": CLEAN_2019_HUMAN_DATA_ALL,
        }
        return df_layout, mapping[dataset_type], True
    if df_layout in LAYOUTS_WITH_DATA_2020:
        mapping = {
            "train": CLEAN_2020_HUMAN_DATA_TRAIN,
            "test": CLEAN_2020_HUMAN_DATA_TEST,
            "all": CLEAN_2020_HUMAN_DATA_ALL,
        }
        return df_layout, mapping[dataset_type], False

    raise ValueError(
        f"No recorded human dataset for layout {layout_name!r} (mapped: {df_layout!r})."
    )


def _parse_json_or_literal(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        import ast

        return ast.literal_eval(raw)


def _parse_action(raw_act: Any) -> Any:
    if isinstance(raw_act, str):
        if raw_act.lower() == "interact":
            return Action.INTERACT
        raw_act = _parse_json_or_literal(raw_act)
    if isinstance(raw_act, list):
        return tuple(raw_act)
    return raw_act


def load_human_bc_dataset(
    layout_name: str,
    dataset_type: str = "train",
    data_path: Optional[str] = None,
    old_dynamics: Optional[bool] = None,
    drop_noop: bool = False,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, OvercookedGridworld, MediumLevelActionManager]:
    """
    Loads human `(featurized_state, action_index)` pairs from the cleaned 2019/2020
    human-human gameplay pickles for `layout_name`.
    """
    df_layout, resolved_path, is_2019 = _resolve_df_and_path(
        layout_name, dataset_type=dataset_type, data_path=data_path
    )
    if old_dynamics is None:
        old_dynamics = is_2019

    mdp = OvercookedGridworld.from_layout_name(layout_name, old_dynamics=old_dynamics)
    mlam = MediumLevelActionManager.from_pickle_or_compute(
        mdp, NO_COUNTERS_PARAMS, force_compute=False
    )

    df = pd.read_pickle(resolved_path)
    sub = df[df["layout_name"] == df_layout]
    if len(sub) == 0:
        raise ValueError(f"Zero rows found for {df_layout!r} in {resolved_path}")

    obs_list: List[np.ndarray] = []
    act_list: List[int] = []

    for _, row in sub.iterrows():
        state_dict = _parse_json_or_literal(row["state"])
        state = OvercookedState.from_dict(state_dict)
        ja_raw = _parse_json_or_literal(row["joint_action"])
        feats = mdp.featurize_state(state, mlam)
        for p_idx in range(2):
            act = _parse_action(ja_raw[p_idx])
            if drop_noop and act == Action.STAY:
                continue
            act_idx = Action.ACTION_TO_INDEX[act]
            obs_list.append(np.asarray(feats[p_idx], dtype=np.float32))
            act_list.append(int(act_idx))
            if max_samples is not None and len(obs_list) >= max_samples:
                break
        if max_samples is not None and len(obs_list) >= max_samples:
            break

    X = np.stack(obs_list, axis=0)
    y = np.asarray(act_list, dtype=np.int64)
    return X, y, mdp, mlam


class BCNetwork(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        num_actions: int = Action.NUM_ACTIONS,
        hidden_sizes: Sequence[int] = (64, 64),
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, int(h)))
            layers.append(nn.ReLU())
            in_dim = int(h)
        layers.append(nn.Linear(in_dim, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_bc_model(
    layout_name: str,
    dataset_type: str = "train",
    data_path: Optional[str] = None,
    old_dynamics: Optional[bool] = None,
    hidden_sizes: Sequence[int] = (64, 64),
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_split: float = 0.15,
    normalize_obs: bool = False,
    patience: int = 20,
    seed: int = 0,
    max_samples: Optional[int] = None,
    device: str = "cpu",
) -> Tuple[BCNetwork, Dict[str, Any]]:
    """
    Trains a PyTorch Behavioral Cloning policy on real human demonstrations,
    matching the CHAI `behavior_cloning_tf2.py` protocol (`[64, 64]` ReLU on raw
    `featurize_state` vectors, contiguous trajectory validation split, `ReduceLROnPlateau`,
    and early stopping). Returns `(model, metrics_dict)`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    X, y, mdp, _ = load_human_bc_dataset(
        layout_name=layout_name,
        dataset_type=dataset_type,
        data_path=data_path,
        old_dynamics=old_dynamics,
        max_samples=max_samples,
    )

    n = len(X)
    val_n = max(1, int(n * val_split))
    # Contiguous trajectory-preserving validation split (last `val_split` slice of trials)
    train_idx = np.arange(0, n - val_n)
    val_idx = np.arange(n - val_n, n)

    if normalize_obs:
        obs_mean = X[train_idx].mean(axis=0).astype(np.float32)
        raw_std = X[train_idx].std(axis=0).astype(np.float32)
        obs_std = np.where(raw_std < 1e-2, 1.0, raw_std).astype(np.float32)
    else:
        obs_mean = np.zeros(X.shape[1], dtype=np.float32)
        obs_std = np.ones(X.shape[1], dtype=np.float32)
    X_norm = (X - obs_mean) / obs_std

    train_ds = TensorDataset(
        torch.from_numpy(X_norm[train_idx]), torch.from_numpy(y[train_idx])
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    dev = torch.device(device)
    model = BCNetwork(
        obs_dim=X.shape[1], num_actions=Action.NUM_ACTIONS, hidden_sizes=hidden_sizes
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.1, patience=3
    )
    loss_fn = nn.CrossEntropyLoss()

    X_val_t = torch.from_numpy(X_norm[val_idx]).to(dev)
    y_val_t = torch.from_numpy(y[val_idx]).to(dev)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    for _ in range(epochs):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_loss_sum += float(loss.item()) * len(xb)

        scheduler.step(train_loss_sum / max(1, len(train_idx)))

        model.eval()
        with torch.no_grad():
            v_logits = model(X_val_t)
            v_loss = float(loss_fn(v_logits, y_val_t).item())
            if v_loss < best_val_loss - 1e-4:
                best_val_loss = v_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_preds = model(X_val_t).argmax(dim=-1)
        val_acc = float((val_preds == y_val_t).float().mean().item())

    info = {
        "layout_name": layout_name,
        "dataset_type": dataset_type,
        "old_dynamics": bool(mdp.old_dynamics),
        "obs_dim": int(X.shape[1]),
        "hidden_sizes": list(hidden_sizes),
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "num_samples": int(n),
        "val_loss": round(best_val_loss, 4),
        "val_accuracy": round(val_acc, 4),
    }
    return model.cpu(), info


def save_bc_model(path: str, model: BCNetwork, metadata: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "metadata": {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in metadata.items()
        },
    }
    torch.save(payload, path)


def load_bc_model(path: str, device: str = "cpu") -> Tuple[BCNetwork, Dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload["metadata"]
    meta["obs_mean"] = np.asarray(meta["obs_mean"], dtype=np.float32)
    meta["obs_std"] = np.asarray(meta["obs_std"], dtype=np.float32)
    model = BCNetwork(
        obs_dim=int(meta["obs_dim"]),
        num_actions=Action.NUM_ACTIONS,
        hidden_sizes=meta["hidden_sizes"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, meta


class PyTorchBCAgent(Agent):
    """
    `overcooked_ai_py.agents.agent.Agent` wrapper around a trained PyTorch `BCNetwork`,
    matching `BehaviorCloningPolicy` in `behavior_cloning_tf2.py` with optional `stuck_time`
    low-level unblocking.
    """

    def __init__(
        self,
        model: BCNetwork,
        metadata: Dict[str, Any],
        mlam: Optional[MediumLevelActionManager] = None,
        stochastic: bool = True,
        auto_unstuck: bool = False,
        stuck_time: int = 3,
    ) -> None:
        self.model = model
        self.metadata = metadata
        self.obs_mean = np.asarray(metadata["obs_mean"], dtype=np.float32)
        self.obs_std = np.asarray(metadata["obs_std"], dtype=np.float32)
        self._mlam = mlam
        self.stochastic = stochastic
        self.auto_unstuck = auto_unstuck
        self.stuck_time = stuck_time
        self.history: deque = deque(maxlen=stuck_time + 1)
        super().__init__()

    def set_mdp(self, mdp: OvercookedGridworld) -> None:
        super().set_mdp(mdp)
        if self._mlam is None or self._mlam.mdp != mdp:
            self._mlam = MediumLevelActionManager.from_pickle_or_compute(
                mdp, NO_COUNTERS_PARAMS, force_compute=False
            )

    def reset(self) -> None:
        super().reset()
        self.history.clear()

    def action_probabilities(self, state: OvercookedState) -> np.ndarray:
        assert self.mdp is not None and self._mlam is not None
        raw_obs = np.asarray(
            self.mdp.featurize_state(state, self._mlam)[self.agent_index],
            dtype=np.float32,
        )
        norm_obs = (raw_obs - self.obs_mean) / self.obs_std
        with torch.no_grad():
            logits = self.model(torch.from_numpy(norm_obs).unsqueeze(0)).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        pos_or = state.players[self.agent_index].pos_and_or
        self.history.append(pos_or)
        if (
            self.auto_unstuck
            and len(self.history) == self.stuck_time + 1
            and len(set(self.history)) == 1
        ):
            # Mask STAY and INTERACT if agent has been frozen in identical pos_and_or for stuck_time ticks
            unstuck = probs.copy()
            unstuck[Action.ACTION_TO_INDEX[Action.STAY]] = 0.0
            unstuck[Action.ACTION_TO_INDEX[Action.INTERACT]] = 0.0
            s = float(unstuck.sum())
            if s > 1e-8:
                probs = unstuck / s
            else:
                probs = np.array([0.25, 0.25, 0.25, 0.25, 0.0, 0.0], dtype=np.float32)

        return probs

    def action(self, state: OvercookedState) -> Tuple[Any, Dict[str, Any]]:
        probs = self.action_probabilities(state)
        if self.stochastic:
            idx = int(np.random.choice(Action.NUM_ACTIONS, p=probs))
        else:
            idx = int(np.argmax(probs))
        return Action.INDEX_TO_ACTION[idx], {"action_probs": probs}
