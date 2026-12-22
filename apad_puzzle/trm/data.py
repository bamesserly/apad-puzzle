"""Supervised (partial board -> completed board) data generation for TRM.

A completed board's pieces can be un-placed in any order without
producing an invalid board, so we don't need the solver's placement
order at all: solve once, then mask a random subset of the 8 placed
pieces back to empty to get a valid partial-board input.
"""

import numpy as np

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.solver.core import solve_with_stats

VOCAB_SIZE = 10  # invalid(0), empty(1), piece_id 1-8 (2-9)


def encode_grid(grid: np.ndarray) -> np.ndarray:
    """Shift APADEnv's {-1, 0, 1..8} grid to non-negative token ids {0..9}."""
    return (grid + 1).astype(np.int64)


def solved_grid(month: int, day: int) -> np.ndarray:
    """Full 7x7 grid for one date, piece ids 1-8 in every non-date cell."""
    result = solve_with_stats(month, day)
    if not result["solved"]:
        raise ValueError(f"no solution found for {month}/{day}")

    env = APADEnv(month, day)
    env.reset()
    for action in result["actions"]:
        env.step(action)
    return env.grid.copy()


def mask_pieces(grid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Un-place a random subset (0-8) of the grid's placed pieces."""
    masked = grid.copy()
    n_remove = rng.integers(0, 9)
    pieces_to_remove = rng.choice(np.arange(1, 9), size=n_remove, replace=False)
    for piece_id in pieces_to_remove:
        masked[masked == piece_id] = 0
    return masked


def generate_example(
    rng: np.random.Generator, month: int | None = None, day: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One (partial_board, full_board) pair, both encoded to token ids."""
    month = month if month is not None else rng.integers(1, 13)
    day = day if day is not None else rng.integers(1, 32)

    target = solved_grid(month, day)
    partial = mask_pieces(target, rng)
    return encode_grid(partial), encode_grid(target)


def generate_dataset(
    n_examples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Stack n_examples pairs into (N, 7, 7) input/target arrays."""
    inputs = np.empty((n_examples, 7, 7), dtype=np.int64)
    targets = np.empty((n_examples, 7, 7), dtype=np.int64)
    for i in range(n_examples):
        inputs[i], targets[i] = generate_example(rng)
    return inputs, targets
