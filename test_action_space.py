import numpy as np

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import N_ACTIONS, RAW_ACTION


def test_size_matches_manual_count():
    # 4 pieces x 8 orientations + R(2) + Z(4) + C(4) + L(4), x 43 positions.
    assert N_ACTIONS == (4 * 8 + 2 + 4 + 4 + 4) * 43


def test_raw_actions_unique():
    assert len(set(RAW_ACTION)) == N_ACTIONS


def test_covers_every_reachable_raw_action():
    """Every raw action APADEnv can ever mark valid must survive compaction."""
    env = APADEnv(4, 14)
    env.reset()
    reachable = set()
    for piece_id in range(8):
        reachable.update(env.get_valid_actions_for_piece(piece_id))
    assert reachable <= set(RAW_ACTION.tolist())


def test_compact_mask_matches_raw_mask():
    env = APADEnv(4, 14)
    env.reset()
    raw_mask = env.action_masks()
    compact_mask = raw_mask[RAW_ACTION]
    assert compact_mask.sum() == raw_mask.sum()
    assert np.array_equal(np.where(raw_mask)[0], np.sort(RAW_ACTION[compact_mask]))
