from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import N_ACTIONS
from apad_puzzle.selfplay.network import PolicyValueNet
from apad_puzzle.selfplay.selfplay import self_play_game


def test_self_play_game_shapes_and_outcome():
    env = APADEnv(4, 14)
    net = PolicyValueNet(N_ACTIONS)

    trajectory = self_play_game(env, net, n_simulations=15)

    assert 1 <= len(trajectory) <= 8
    for grid_onehot, remaining, pi, z in trajectory:
        assert grid_onehot.shape == (10, 7, 7)
        assert remaining.shape == (8,)
        assert pi.shape == (N_ACTIONS,)
        assert abs(pi.sum() - 1.0) < 1e-4
        assert z in (0.0, 1.0)

    # every recorded example in one game shares that game's single outcome.
    assert len({z for *_, z in trajectory}) == 1
