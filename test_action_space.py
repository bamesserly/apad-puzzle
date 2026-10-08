import numpy as np
import pytest

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.resources.solutions_4_14 import SOLUTIONS
from apad_puzzle.selfplay.action_space import (
    ACTION_CELLS,
    ACTION_PIECE,
    N_ACTIONS,
    RAW_ACTION,
    _cells,
    mrv_mask,
)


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


def test_mrv_mask_is_nonempty_legal_subset():
    env = APADEnv(4, 14)
    env.reset()
    mrv = mrv_mask(env)
    assert mrv.any()
    assert not (mrv & ~env.action_masks()[RAW_ACTION]).any()


@pytest.mark.parametrize("solution", SOLUTIONS[:10])
def test_mrv_keeps_exactly_one_solution_move_every_step(solution):
    """Exact cover: the MRV constraint is met by exactly one remaining solution
    placement, so MRV never prunes a solution. Matched by footprint, since
    stored solutions may use orientation encodings the compact space dropped.
    """
    by_footprint = {(ACTION_PIECE[i], ACTION_CELLS[i].tobytes()): i for i in range(N_ACTIONS)}
    remaining = {by_footprint[(a // (2 * 4 * 43), _cells(a).tobytes())] for a in solution}
    env = APADEnv(4, 14)
    env.reset()
    while remaining:
        hits = remaining & set(np.flatnonzero(mrv_mask(env)))
        assert len(hits) == 1
        remaining -= hits
        env.step(int(RAW_ACTION[hits.pop()]))
    assert not env.remaining_pieces.any()
