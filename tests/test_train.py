import numpy as np
import torch

from apad_puzzle.selfplay.action_space import N_ACTIONS
from apad_puzzle.selfplay.network import PolicyValueNet
from apad_puzzle.selfplay.train import train_step


def test_train_step_reduces_loss_on_one_example():
    net = PolicyValueNet(N_ACTIONS)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)

    grid_batch = np.zeros((1, 10, 7, 7), dtype=np.float32)
    remaining_batch = np.ones((1, 8), dtype=np.float32)
    pi_batch = np.zeros((1, N_ACTIONS), dtype=np.float32)
    pi_batch[0, 0] = 1.0
    z_batch = np.array([1.0], dtype=np.float32)

    losses = [
        train_step(net, optimizer, grid_batch, remaining_batch, pi_batch, z_batch)[0]
        for _ in range(50)
    ]

    assert losses[-1] < losses[0]
    assert losses[-1] < 0.1
