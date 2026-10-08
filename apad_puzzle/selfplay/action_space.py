"""
For self-play, we need the de-deduped/symmetric pieces dropped from the action
space itself. Previously we implemented those as a mask for PPO.

See APADEnv._iter_valid_placements.

Usage: compact_mask = env.action_masks()[RAW_ACTION]
       env.step(RAW_ACTION[compact_action])
"""

import numpy as np

from apad_puzzle.envs.apad_env import APADEnv, orientations_for_piece

_env = APADEnv()

RAW_ACTION = np.array(
    [
        _env.encode_action(piece_id, chirality, rotation, position)
        for piece_id, name in enumerate(_env.piece_names)  # each piece
        for chirality, rotation in orientations_for_piece(name)  # each distinct orientation
        for position in range(_env.valid_spaces)  # each anchor cell
    ]
)
N_ACTIONS = len(RAW_ACTION)
ACTION_PIECE = RAW_ACTION // (2 * 4 * _env.valid_spaces)


def _cells(raw_action: int) -> np.ndarray:
    """Flat 7x7 bool of the cells a raw action covers (off-board cells dropped)."""
    m = _env.decode_action(raw_action)
    row, col = divmod(m["position"], _env.grid_size)
    cells = np.zeros((_env.grid_size, _env.grid_size), dtype=bool)
    for dr, dc in _env._get_piece_coords(m["piece_id"], m["chirality"], m["rotation"]):
        if row + dr < _env.grid_size and col + dc < _env.grid_size:
            cells[row + dr, col + dc] = True
    return cells.ravel()


ACTION_CELLS = np.array([_cells(a) for a in RAW_ACTION])  # (N_ACTIONS, 49)


def mrv_mask(env: APADEnv) -> np.ndarray:
    """Legal compact moves, restricted to the most-constrained exact-cover
    constraint: an empty cell to cover, or a remaining piece to place.
    Complete -- every solution passes through one of these moves. All False
    means some cell or piece has no legal move: a dead end.
    """
    legal = env.action_masks()[RAW_ACTION]
    cells = np.flatnonzero(env.grid.ravel() == 0)
    pieces = np.flatnonzero(env.remaining_pieces)
    cell_counts = legal.astype(np.int32) @ ACTION_CELLS[:, cells]
    piece_counts = np.bincount(ACTION_PIECE[legal], minlength=len(env.remaining_pieces))[pieces]
    i = np.argmin(np.concatenate([cell_counts, piece_counts]))
    if i < len(cells):
        return legal & ACTION_CELLS[:, cells[i]]
    return legal & (ACTION_PIECE == pieces[i - len(cells)])
