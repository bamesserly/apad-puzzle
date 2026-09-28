"""Self-play: full games driven by MCTS-refined move choices, recording
(state, pi, z) training examples -- see selfplay_mcts_plan.md step 3.
"""

import numpy as np

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import N_ACTIONS, RAW_ACTION
from apad_puzzle.selfplay.mcts import run_mcts
from apad_puzzle.selfplay.network import PolicyValueNet, encode_obs


def visit_pi(root, temperature: float) -> np.ndarray:
    """Root's children visit counts -> a move-probability distribution.

    temperature=0 is greedy (all mass on the most-visited move); temperature=1
    is proportional to raw visit counts; higher spreads it out further.
    """
    counts = np.zeros(N_ACTIONS, dtype=np.float32)
    for action, child in root.children.items():
        counts[action] = child.visit_count

    if temperature == 0:
        pi = np.zeros_like(counts)
        pi[np.argmax(counts)] = 1.0
        return pi

    weighted = counts ** (1.0 / temperature)
    return weighted / weighted.sum()


def self_play_game(
    env: APADEnv,
    network: PolicyValueNet,
    n_simulations: int,
    c_puct: float = 3.0,
    temperature: float = 1.0,
    add_root_noise: bool = True,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Play one game to the end; return (grid_onehot, remaining, pi, z) per move.

    add_root_noise=False for evaluation (honest search); True (default) for
    generating self-play training data.
    """
    env.reset()
    trajectory = []  # (grid_onehot, remaining, pi) per move; z backfilled below

    terminated = truncated = False
    while not (terminated or truncated):
        root, _ = run_mcts(env, network, n_simulations, c_puct, add_noise=add_root_noise)
        pi = visit_pi(root, temperature)

        grid_onehot, remaining = encode_obs(env)
        trajectory.append((grid_onehot, remaining, pi))

        action = np.random.choice(N_ACTIONS, p=pi)
        _, _, terminated, truncated, _ = env.step(int(RAW_ACTION[action]))

    z = 1.0 if terminated else 0.0
    return [(grid_onehot, remaining, pi, z) for grid_onehot, remaining, pi in trajectory]
