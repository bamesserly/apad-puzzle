"""Dual-head policy/value network for self-play MCTS -- see selfplay_mcts_plan.md.

Promoted from notebooks/selfplay/network.ipynb once the architecture and
training mechanics were validated there.
"""

import numpy as np
import torch
import torch.nn as nn

from apad_puzzle.envs.apad_env import APADEnv


def encode_obs(env: APADEnv) -> tuple[np.ndarray, np.ndarray]:
    """grid -> one-hot (10,7,7); remaining_pieces -> (8,) float."""
    grid_onehot = np.eye(10, dtype=np.float32)[env.grid + 1]  # (7,7,10)
    grid_onehot = grid_onehot.transpose(2, 0, 1)  # (10,7,7)
    remaining = env.remaining_pieces.astype(np.float32)  # (8,)
    return grid_onehot, remaining


def masked_policy(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Softmax over legal actions only; illegal actions get exactly 0 probability."""
    masked_logits = logits.masked_fill(~legal_mask, float("-inf"))
    return torch.softmax(masked_logits, dim=-1)


class PolicyValueNet(nn.Module):
    def __init__(
        self, n_actions: int, grid_channels: int = 10, n_remaining: int = 8, trunk_channels: int = 64
    ):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(grid_channels, trunk_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(trunk_channels, trunk_channels, 3, padding=1),
            nn.ReLU(),
        )
        trunk_out = trunk_channels * 7 * 7

        # Policy head: biases MCTS and is trained toward MCTS's visit-count distribution.
        self.policy_head = nn.Sequential(
            nn.Linear(trunk_out + n_remaining, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )
        # Value head: single number in [0,1], "how winnable is this position."
        self.value_head = nn.Sequential(
            nn.Linear(trunk_out + n_remaining, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(
        self, grid: torch.Tensor, remaining: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(grid).flatten(1)  # (batch, trunk_out)
        features = torch.cat([features, remaining], dim=1)
        policy_logits = self.policy_head(features)  # (batch, n_actions)
        value = torch.sigmoid(self.value_head(features)).squeeze(-1)  # (batch,) in [0,1]
        return policy_logits, value
