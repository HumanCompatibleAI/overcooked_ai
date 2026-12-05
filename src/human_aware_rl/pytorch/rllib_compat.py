"""
Zero-TensorFlow, zero-Ray PyTorch loaders for the official pre-trained Overcooked-AI
checkpoints in `overcooked_demo/server/static/assets/agents/` (`Rllib*SP`, `Rllib*BC`,
and TF2 `bc_params` SavedModel variable bundles).

Reproduces the exact `RllibPPOModel` (`5x5` `'same'` LeakyReLU(0.2) -> `3x3` `'same'`
LeakyReLU(0.2) -> `3x3` `'valid'` LeakyReLU(0.2) -> NHWC flatten -> 3x Dense(64,
LeakyReLU(0.3)) -> Dense(6) logits) and `BehaviorCloningPolicy` (2x Dense(64, ReLU)
-> Dense(6) logits) architectures natively in PyTorch.
"""

from __future__ import annotations

import io
import os
import pickle
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from human_aware_rl.pytorch.bc import BCNetwork, PyTorchBCAgent
from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState

OFFICIAL_AGENTS_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "overcooked_demo",
        "server",
        "static",
        "assets",
        "agents",
    )
)

OFFICIAL_LAYOUT_DIRS: Dict[str, Tuple[str, str, str]] = {
    "cramped_room": ("RllibCrampedRoomSP", "RllibCrampedRoomBC", "cramped_room"),
    "asymmetric_advantages": (
        "RllibAsymmetricAdvantagesSP",
        "RllibAsymmetricAdvantagesBC",
        "asymmetric_advantages",
    ),
    "coordination_ring": (
        "RllibCoordinationRingSP",
        "RllibCoordinationRingBC",
        "coordination_ring",
    ),
    "forced_coordination": (
        "RllibForcedCoordinationSP",
        "RllibForcedCoordinationBC",
        "random0",
    ),
    "counter_circuit_o_1order": (
        "RllibCounterCircuit1OrderSP",
        "RllibCounterCircuit1OrderBC",
        "random3",
    ),
}


class _LegacyStub(dict):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()

    def __call__(self, *args: Any, **kwargs: Any) -> "_LegacyStub":
        return self

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.update(state)
        else:
            self["_state"] = state


class _SafeCheckpointUnpickler(pickle.Unpickler):
    """Unpickles legacy Ray 0.8 / TF1 RLlib checkpoint files without importing Ray or TF."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "dill._dill" and name == "_create_function":
            return lambda *args, **kwargs: _LegacyStub()
        if module.startswith(("numpy", "collections", "builtins", "copyreg", "_codecs")):
            return super().find_class(module, name)
        try:
            return super().find_class(module, name)
        except Exception:
            return _LegacyStub


def parse_tf2_checkpoint_bundle(index_path: str, data_path: str) -> Dict[str, np.ndarray]:
    """
    Parses a TensorFlow V2 Checkpoint Bundle (`variables.index` LevelDB SSTable +
    `variables.data-00000-of-00001` raw float32 shard) in pure Python without TensorFlow.
    """
    with open(index_path, "rb") as f_idx:
        idx_buf = f_idx.read()
    with open(data_path, "rb") as f_dat:
        dat_buf = f_dat.read()

    def read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
        val = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, pos
            shift += 7

    pos = 0
    prev_key = b""
    tensors: Dict[str, np.ndarray] = {}
    limit = len(idx_buf) - 48
    while pos < limit - 16:
        try:
            shared, p1 = read_varint(idx_buf, pos)
            non_shared, p2 = read_varint(idx_buf, p1)
            val_len, p3 = read_varint(idx_buf, p2)
            if shared > len(prev_key) or p3 + non_shared + val_len > limit:
                break
            key = prev_key[:shared] + idx_buf[p3 : p3 + non_shared]
            val = idx_buf[p3 + non_shared : p3 + non_shared + val_len]
            pos = p3 + non_shared + val_len
            prev_key = key

            key_str = key.decode("utf-8", errors="strict")
            if (
                ".ATTRIBUTES/VARIABLE_VALUE" not in key_str
                or "OPTIMIZER" in key_str
                or "optimizer/" in key_str
                or "metrics/" in key_str
            ):
                continue

            vp = 0
            dtype = 0
            offset = 0
            size = 0
            dims = []
            while vp < len(val):
                tag, vp = read_varint(val, vp)
                field_num, wire_type = tag >> 3, tag & 7
                if wire_type == 0:
                    v, vp = read_varint(val, vp)
                    if field_num == 1:
                        dtype = v
                    elif field_num == 4:
                        offset = v
                    elif field_num == 5:
                        size = v
                elif wire_type == 2:
                    ln, vp = read_varint(val, vp)
                    sub = val[vp : vp + ln]
                    vp += ln
                    if field_num == 2:
                        sp = 0
                        while sp < len(sub):
                            stag, sp = read_varint(sub, sp)
                            if (stag >> 3) == 2 and (stag & 7) == 2:
                                dln, sp = read_varint(sub, sp)
                                dsub = sub[sp : sp + dln]
                                sp += dln
                                dp = 0
                                while dp < len(dsub):
                                    dtag, dp = read_varint(dsub, dp)
                                    if (dtag >> 3) == 1 and (dtag & 7) == 0:
                                        dv, dp = read_varint(dsub, dp)
                                        dims.append(dv)
                                    else:
                                        break
                elif wire_type == 5:
                    vp += 4
                elif wire_type == 1:
                    vp += 8
                else:
                    break

            if dtype == 1 and size > 0:
                arr = (
                    np.frombuffer(
                        dat_buf, dtype=np.float32, count=size // 4, offset=offset
                    )
                    .reshape(dims)
                    .copy()
                )
                tensors[key_str.split("/.ATTRIBUTES")[0]] = arr
        except Exception:
            break
    return tensors


def _tf_conv2d_nhwc(
    x_nhwc: torch.Tensor,
    kernel_hwio: torch.Tensor,
    bias: torch.Tensor,
    padding: str = "same",
) -> torch.Tensor:
    x_nchw = x_nhwc.permute(0, 3, 1, 2)
    weight = kernel_hwio.permute(3, 2, 0, 1)
    if padding == "same":
        kh, kw = kernel_hwio.shape[0], kernel_hwio.shape[1]
        ph_total, pw_total = kh - 1, kw - 1
        x_nchw = F.pad(
            x_nchw,
            (
                pw_total // 2,
                pw_total - pw_total // 2,
                ph_total // 2,
                ph_total - ph_total // 2,
            ),
        )
    y_nchw = F.conv2d(x_nchw, weight, bias)
    return y_nchw.permute(0, 2, 3, 1)


class RllibConvPPONetwork(nn.Module):
    """Exact PyTorch equivalent of `human_aware_rl.ppo.ppo_rllib.RllibPPOModel`."""

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        super().__init__()
        self.conv_init_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/conv_initial/kernel"], dtype=np.float32))
        )
        self.conv_init_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/conv_initial/bias"], dtype=np.float32))
        )
        self.conv_0_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/conv_0/kernel"], dtype=np.float32))
        )
        self.conv_0_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/conv_0/bias"], dtype=np.float32))
        )
        self.conv_1_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/conv_1/kernel"], dtype=np.float32))
        )
        self.conv_1_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/conv_1/bias"], dtype=np.float32))
        )

        self.dense_0_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense/kernel"], dtype=np.float32))
        )
        self.dense_0_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense/bias"], dtype=np.float32))
        )
        self.dense_1_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_1/kernel"], dtype=np.float32))
        )
        self.dense_1_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_1/bias"], dtype=np.float32))
        )
        self.dense_2_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_2/kernel"], dtype=np.float32))
        )
        self.dense_2_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_2/bias"], dtype=np.float32))
        )
        self.logits_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_3/kernel"], dtype=np.float32))
        )
        self.logits_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_3/bias"], dtype=np.float32))
        )
        self.value_k = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_4/kernel"], dtype=np.float32))
        )
        self.value_b = nn.Parameter(
            torch.from_numpy(np.asarray(weights["ppo/dense_4/bias"], dtype=np.float32))
        )

    def forward(self, obs_nhwc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Conv layers use tf.nn.leaky_relu (alpha=0.2); dense layers use keras.layers.LeakyReLU() (alpha=0.3)
        x = F.leaky_relu(
            _tf_conv2d_nhwc(obs_nhwc, self.conv_init_k, self.conv_init_b, "same"), 0.2
        )
        x = F.leaky_relu(
            _tf_conv2d_nhwc(x, self.conv_0_k, self.conv_0_b, "same"), 0.2
        )
        x = F.leaky_relu(
            _tf_conv2d_nhwc(x, self.conv_1_k, self.conv_1_b, "valid"), 0.2
        )
        x = x.reshape(x.shape[0], -1)
        x = F.leaky_relu(x @ self.dense_0_k + self.dense_0_b, 0.3)
        x = F.leaky_relu(x @ self.dense_1_k + self.dense_1_b, 0.3)
        x = F.leaky_relu(x @ self.dense_2_k + self.dense_2_b, 0.3)
        logits = x @ self.logits_k + self.logits_b
        value = (x @ self.value_k + self.value_b).squeeze(-1)
        return logits, value


class OfficialRllibPPOAgent(Agent):
    """Overcooked `Agent` wrapping an official CHAI `Rllib*SP` or `Rllib*BC` checkpoint in PyTorch."""

    def __init__(
        self,
        model: RllibConvPPONetwork,
        global_timestep: int = 0,
        stochastic: bool = True,
    ) -> None:
        self.model = model
        self.global_timestep = int(global_timestep)
        self.stochastic = stochastic
        super().__init__()

    def action_probabilities(self, state: OvercookedState) -> np.ndarray:
        assert self.mdp is not None
        obs = self.mdp.lossless_state_encoding(state)[self.agent_index]
        x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.model(x)
            return torch.softmax(logits.squeeze(0), dim=-1).cpu().numpy()

    def action(self, state: OvercookedState) -> Tuple[Any, Dict[str, Any]]:
        probs = self.action_probabilities(state)
        if self.stochastic:
            idx = int(np.random.choice(Action.NUM_ACTIONS, p=probs))
        else:
            idx = int(np.argmax(probs))
        return Action.INDEX_TO_ACTION[idx], {"action_probs": probs}


def _resolve_rllib_checkpoint(
    layout_or_path: str, mode: str = "sp", agents_dir: Optional[str] = None
) -> str:
    if os.path.isfile(layout_or_path):
        return layout_or_path
    if os.path.isdir(layout_or_path):
        cand_dir = (
            os.path.join(layout_or_path, "agent")
            if os.path.isdir(os.path.join(layout_or_path, "agent"))
            else layout_or_path
        )
        ckpts = sorted(
            fn for fn in os.listdir(cand_dir) if fn.startswith("checkpoint-") and "." not in fn
        )
        if ckpts:
            return os.path.join(cand_dir, ckpts[-1])
    base = agents_dir or OFFICIAL_AGENTS_DIR
    if layout_or_path in OFFICIAL_LAYOUT_DIRS:
        sp_dir, bc_dir, _ = OFFICIAL_LAYOUT_DIRS[layout_or_path]
        chosen = sp_dir if mode.lower() in ("sp", "ppo_sp", "self_play") else bc_dir
        agent_dir = os.path.join(base, chosen, "agent")
        ckpts = sorted(
            fn for fn in os.listdir(agent_dir) if fn.startswith("checkpoint-") and "." not in fn
        )
        if ckpts:
            return os.path.join(agent_dir, ckpts[-1])
    raise FileNotFoundError(
        f"Could not resolve official RLlib checkpoint for {layout_or_path!r} (mode={mode!r})."
    )


def load_official_rllib_agent(
    layout_or_path: str,
    mode: str = "sp",
    stochastic: bool = True,
    agents_dir: Optional[str] = None,
) -> OfficialRllibPPOAgent:
    """
    Loads an official CHAI `Rllib*SP` (`mode="sp"`) or `Rllib*BC` (`mode="bc"`) agent
    into PyTorch without TensorFlow or Ray RLlib.
    """
    ckpt_path = _resolve_rllib_checkpoint(layout_or_path, mode=mode, agents_dir=agents_dir)
    with open(ckpt_path, "rb") as f:
        ckpt = _SafeCheckpointUnpickler(f).load()
    worker = _SafeCheckpointUnpickler(io.BytesIO(ckpt["worker"])).load()
    ppo_state = worker["state"]["ppo"]
    net = RllibConvPPONetwork(ppo_state["weights"])
    net.eval()
    return OfficialRllibPPOAgent(
        model=net,
        global_timestep=int(ppo_state.get("global_timestep", 0)),
        stochastic=stochastic,
    )


def load_official_bc_agent(
    layout_or_dir: str,
    stochastic: bool = True,
    auto_unstuck: bool = False,
    stuck_time: int = 3,
    agents_dir: Optional[str] = None,
) -> PyTorchBCAgent:
    """
    Loads an official CHAI TF2 `bc_params` Behavioral Cloning model directly into
    `PyTorchBCAgent` without TensorFlow.
    """
    base = agents_dir or OFFICIAL_AGENTS_DIR
    if os.path.isdir(layout_or_dir):
        vdir = (
            os.path.join(layout_or_dir, "variables")
            if os.path.isdir(os.path.join(layout_or_dir, "variables"))
            else layout_or_dir
        )
        layout_name = os.path.basename(os.path.normpath(layout_or_dir))
    elif layout_or_dir in OFFICIAL_LAYOUT_DIRS:
        _, bc_dir, sub = OFFICIAL_LAYOUT_DIRS[layout_or_dir]
        vdir = os.path.join(base, bc_dir, "bc_params", sub, "variables")
        layout_name = layout_or_dir
    else:
        raise FileNotFoundError(f"Could not resolve official BC model for {layout_or_dir!r}.")

    tensors = parse_tf2_checkpoint_bundle(
        os.path.join(vdir, "variables.index"),
        os.path.join(vdir, "variables.data-00000-of-00001"),
    )
    w0 = tensors["layer_with_weights-0/kernel"]
    b0 = tensors["layer_with_weights-0/bias"]
    w1 = tensors["layer_with_weights-1/kernel"]
    b1 = tensors["layer_with_weights-1/bias"]
    w2 = tensors["layer_with_weights-2/kernel"]
    b2 = tensors["layer_with_weights-2/bias"]

    obs_dim = int(w0.shape[0])
    h0, h1 = int(w0.shape[1]), int(w1.shape[1])
    num_actions = int(w2.shape[1])
    model = BCNetwork(obs_dim=obs_dim, num_actions=num_actions, hidden_sizes=(h0, h1))
    with torch.no_grad():
        model.net[0].weight.copy_(torch.from_numpy(w0.T))
        model.net[0].bias.copy_(torch.from_numpy(b0))
        model.net[2].weight.copy_(torch.from_numpy(w1.T))
        model.net[2].bias.copy_(torch.from_numpy(b1))
        model.net[4].weight.copy_(torch.from_numpy(w2.T))
        model.net[4].bias.copy_(torch.from_numpy(b2))
    model.eval()

    metadata = {
        "layout_name": layout_name,
        "dataset_type": "official_bair_train",
        "old_dynamics": True,
        "obs_dim": obs_dim,
        "hidden_sizes": [h0, h1],
        "obs_mean": np.zeros(obs_dim, dtype=np.float32),
        "obs_std": np.ones(obs_dim, dtype=np.float32),
    }
    return PyTorchBCAgent(
        model=model,
        metadata=metadata,
        stochastic=stochastic,
        auto_unstuck=auto_unstuck,
        stuck_time=stuck_time,
    )
