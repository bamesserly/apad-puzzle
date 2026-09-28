"""Training step: supervised regression against self-play's (state, pi, z)
tuples -- see selfplay_mcts_plan.md step 4. Same loss mechanics validated
one-example-at-a-time in notebooks/selfplay/network.ipynb's toy training
check, generalized to real batches.

pi is already 0 on every illegal action (only legal moves get a child node
in MCTS), so an unmasked cross-entropy against it needs no separate legal
mask -- same as the original AlphaZero loss.
"""

import numpy as np
import torch
import torch.nn.functional as F

from apad_puzzle.selfplay.network import PolicyValueNet


def train_step(
    network: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    grid_batch: np.ndarray,  # (batch, 10, 7, 7)
    remaining_batch: np.ndarray,  # (batch, 8)
    pi_batch: np.ndarray,  # (batch, N_ACTIONS)
    z_batch: np.ndarray,  # (batch,)
) -> tuple[float, float, float]:
    """One gradient step over a batch; returns (loss, policy_loss, value_loss).

    Kept separate because they're differently scaled: policy_loss is
    cross-entropy in nats (floor depends on how spread-out pi is), value_loss
    is MSE bounded in [0, 1] (0.25 = a coin-flip guess) -- summed into one
    "loss" for the optimizer, but that combined number isn't itself
    interpretable, so callers should track the two separately too.
    """
    grid_t = torch.from_numpy(grid_batch)
    remaining_t = torch.from_numpy(remaining_batch)
    pi_t = torch.from_numpy(pi_batch)
    z_t = torch.from_numpy(z_batch).float()

    policy_logits, value = network(grid_t, remaining_t)

    policy_loss = -(pi_t * torch.log_softmax(policy_logits, dim=-1)).sum(dim=-1).mean()
    value_loss = F.mse_loss(value, z_t)
    loss = policy_loss + value_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item(), policy_loss.item(), value_loss.item()
