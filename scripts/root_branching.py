"""Root branching under piece- and cell-MRV, across random dates.

Per date (empty board): piece counts = legal moves per remaining piece;
cell counts = legal moves covering each empty cell. Histograms the min
(the MRV branching factor) and max of each across dates.

Run from repo root: python scripts/root_branching.py
"""

import random

import matplotlib.pyplot as plt
import numpy as np

from apad_puzzle.envs.apad_env import APADEnv


def root_counts(env: APADEnv) -> tuple[np.ndarray, np.ndarray]:
    """(moves per piece, moves covering each empty cell) at the current state."""
    piece_counts = np.zeros(len(env.remaining_pieces), dtype=int)
    cell_counts = np.zeros(env.grid.shape, dtype=int)
    for a in np.flatnonzero(env.action_masks()):
        piece_counts[env.decode_action(a)["piece_id"]] += 1
        before = env.save_state()
        env._place_piece(a)
        cell_counts += env.grid != before[0]
        env.load_state(before)
    return piece_counts[env.remaining_pieces.astype(bool)], cell_counts[env.grid == 0]


def main(n_dates: int = 150, seed: int = 0) -> None:
    random.seed(seed)
    dates = random.sample([(m, d) for m in range(1, 13) for d in range(1, 32)], n_dates)
    stats = {k: [] for k in ("piece min", "piece max", "cell min", "cell max")}
    for m, d in dates:
        pieces, cells = root_counts(APADEnv(m, d))
        for kind, c in (("piece", pieces), ("cell", cells)):
            stats[f"{kind} min"].append(c.min())
            stats[f"{kind} max"].append(c.max())

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (name, vals) in zip(axes.flat, stats.items()):
        ax.hist(vals, bins=15, color="#4a7bd0", edgecolor="white")
        mean = np.mean(vals)
        ax.axvline(mean, color="#222", ls="--", lw=1.5)
        ax.annotate(f"mean {mean:.1f}", (mean, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                    textcoords="offset points", fontsize=9)
        ax.set(title=name, xlabel="legal moves at root", ylabel="dates")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Root branching across {n_dates} random dates (no island masking)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
