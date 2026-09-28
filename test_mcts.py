from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import N_ACTIONS, RAW_ACTION
from apad_puzzle.selfplay.mcts import run_mcts
from apad_puzzle.selfplay.network import PolicyValueNet


def test_run_mcts_preserves_env_state():
    env = APADEnv(4, 14)
    env.reset()
    grid_before = env.grid.copy()
    remaining_before = env.remaining_pieces.copy()

    run_mcts(env, PolicyValueNet(N_ACTIONS), n_simulations=30)

    assert (env.grid == grid_before).all()
    assert (env.remaining_pieces == remaining_before).all()


def test_root_children_are_legal_and_visited_consistently():
    env = APADEnv(4, 14)
    env.reset()
    legal_mask = env.action_masks()[RAW_ACTION]

    root, _ = run_mcts(env, PolicyValueNet(N_ACTIONS), n_simulations=30)

    assert len(root.children) == legal_mask.sum()
    for action in root.children:
        assert legal_mask[action]

    # root is expanded before the simulation loop, so every simulation
    # selects exactly one immediate child of the root.
    total_child_visits = sum(child.visit_count for child in root.children.values())
    assert total_child_visits == 30


def test_child_values_stay_in_unit_range():
    env = APADEnv(4, 14)
    env.reset()

    root, _ = run_mcts(env, PolicyValueNet(N_ACTIONS), n_simulations=30)

    for child in root.children.values():
        assert 0.0 <= child.value <= 1.0
