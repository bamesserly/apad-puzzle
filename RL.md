# Reinforcement Learning Approach

RL was the first approach tried on this puzzle. The DQN / plain
Masked PPO / solver-assisted / curriculum-learning approaches below
are historical and abandoned -- see `research_notes.md` (2026-01-13
entry) for the post-mortem, and the rest of that file for the
detailed, chronological account of what was tried.

That post-mortem was specifically about those approaches (external
solved-board data, or the solver used as a reward oracle) plateauing.
Pure self-play + a learned value/policy net guiding search (AlphaZero
/ DeepCube-style, no external solutions involved) is a separate,
active track -- see `selfplay_mcts_plan.md`. Also active: TRM, a
supervised approach -- see `trm_plan.md`.

This doc keeps the RL-specific strategy notes and setup instructions
out of the main README.

## Strategy (historical: DQN / Masked PPO / curriculum)

Place random moves, mask invalid moves from the action space, and
train with Masked PPO.

Training is done in [apad_MPPO_train.ipynb](notebooks/rl/apad_MPPO_train.ipynb).

```python
model = MaskablePPO(
    "MlpPolicy",
    env,
)
```

Rewards: experimenting with rewards. Currently using pseudo-sparse.
+1 win, -.1 for losing early, +0.01 for valid piece placement.

## Notebooks

`notebooks/rl/` holds everything RL-specific:

- `apad_DQN_train.ipynb`, `DQN_model_validate.ipynb` -- earliest attempts, DQN
- `apad_MPPO_train.ipynb`, `MPPO_model_validate.ipynb`, `model_test.ipynb` -- Masked PPO
- `hybrid_MPPO_train.ipynb` -- agent places N pieces, solver checks solvability of the rest
- `train_curriculum.ipynb`, `train_curriculum_2.ipynb`, `model_comparison.ipynb` -- curriculum learning on known solution paths (the most successful RL approach, ~80% solve rate on a single date)

Some of these predate the `apad_puzzle` package restructure and still
import `from apad_env import ...` instead of
`from apad_puzzle.envs.apad_env import ...` -- not fixed, since this
code is no longer under active development.

## Development history

Highlights:
- Earliest attempts did not specify a date constraint---any two open cells were considered a win. Didn't spend too long in this mode, but were consistently getting 7/8 or maybe 8/8. I think model would stumble on a solution, get massively rewarded for it, and not learn anything new. Rather than fix this, just moved on to the real environment, where a date is specificied.
    - Back in the no-date-constraint days, a bug in PPO for envs with large action spaces leads to policy probility sum not being normalized, called a Simplex constraint violation. Turning off all validations leads to solving the env in ~15k steps. Fixing just the bug in torch leads to solving the env in 20k steps about 50% of the time, and getting stuck at 7/8 pieces placed the other 50% of the time.
- Quickly moved away from DQN to PPO. Was having no luck.
- Exiting early when the game is bricked (`has_islands()`) was huge. It's the only human "exploit" I know of.
- Moving from PPO to Masked PPO was another big step. Was spending a lot of time on invalid moves and meant I had to worry about the reward structure for invalid moves.
- Env now accepts a month and or day or neither to constrain solutions.
- Hybrid solver-assisted rewards and curriculum learning on partial boards eventually got a single date (4/14) to ~80% solve rate, but RL was abandoned before beating it reliably. See `research_notes.md`.
