"""Smoke-scale self-play/train iteration loop, one easy date -- see
selfplay_mcts_plan.md step 5. First real test of whether the self-play +
train loop bootstraps at all, not just whether the code runs.
"""

import numpy as np
import torch

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import N_ACTIONS
from apad_puzzle.selfplay.network import PolicyValueNet
from apad_puzzle.selfplay.selfplay import self_play_game
from apad_puzzle.selfplay.train import train_step


def evaluate(env: APADEnv, network: PolicyValueNet, n_simulations: int, c_puct: float) -> bool:
    """Greedy (temperature=0), noise-free game -- the network's honest search. True if it wins."""
    trajectory = self_play_game(
        env, network, n_simulations, c_puct=c_puct, temperature=0.0, add_root_noise=False
    )
    return trajectory[-1][3] == 1.0


def run_smoke_loop(
    mon: int = 4,
    day: int = 14,
    n_iterations: int = 50,
    games_per_iter: int = 6,
    n_simulations: int = 80,
    train_steps_per_iter: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    c_puct: float = 3.0,
) -> PolicyValueNet:
    env = APADEnv(mon, day)
    network = PolicyValueNet(N_ACTIONS)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    buffer = []

    for iteration in range(n_iterations):
        for _ in range(games_per_iter):
            buffer.extend(self_play_game(env, network, n_simulations, c_puct=c_puct))

        losses = []
        for _ in range(train_steps_per_iter):
            idx = np.random.choice(len(buffer), size=min(batch_size, len(buffer)), replace=False)
            grid_batch = np.stack([buffer[i][0] for i in idx])
            remaining_batch = np.stack([buffer[i][1] for i in idx])
            pi_batch = np.stack([buffer[i][2] for i in idx])
            z_batch = np.array([buffer[i][3] for i in idx], dtype=np.float32)
            losses.append(train_step(network, optimizer, grid_batch, remaining_batch, pi_batch, z_batch))

        won = evaluate(env, network, n_simulations, c_puct)
        print(
            f"iter {iteration:2d}  buffer={len(buffer):4d}  "
            f"loss={np.mean(losses):.4f}  eval_win={won}"
        )

    return network


if __name__ == "__main__":
    run_smoke_loop()
