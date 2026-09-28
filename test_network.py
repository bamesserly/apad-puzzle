import torch

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import N_ACTIONS, RAW_ACTION
from apad_puzzle.selfplay.network import PolicyValueNet, encode_obs, masked_policy


def test_forward_pass_shapes():
    env = APADEnv(4, 14)
    env.reset()
    grid_onehot, remaining = encode_obs(env)

    net = PolicyValueNet(N_ACTIONS)
    grid_t = torch.from_numpy(grid_onehot).unsqueeze(0)
    remaining_t = torch.from_numpy(remaining).unsqueeze(0)
    policy_logits, value = net(grid_t, remaining_t)

    assert policy_logits.shape == (1, N_ACTIONS)
    assert value.shape == (1,)
    assert 0.0 <= value.item() <= 1.0


def test_masked_policy_ignores_illegal_actions():
    env = APADEnv(4, 14)
    env.reset()
    legal_mask = torch.from_numpy(env.action_masks()[RAW_ACTION])
    logits = torch.randn(N_ACTIONS)

    policy = masked_policy(logits, legal_mask)

    assert torch.isclose(policy.sum(), torch.tensor(1.0))
    assert policy[~legal_mask].sum().item() == 0.0
