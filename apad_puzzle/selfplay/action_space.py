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
