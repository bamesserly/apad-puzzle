# Solving A-Puzzle-A-Day by DragonFjord

## Intro

[Here's the puzzle](https://www.dragonfjord.com/product/a-puzzle-a-day/).

<img src="imgs/puzzle.jpg" alt="My puzzle, ready for an April 14th solution" width="400"/>

The idea is to arrange the irregular group of pentominos on the grid to reveal only the current month and date.

This is an [exact cover](https://en.wikipedia.org/wiki/Exact_cover) problem, closely related to its [pentominos instance](https://en.wikipedia.org/wiki/Exact_cover#Pentomino_tiling).

[Here's a reddit post](https://www.reddit.com/r/puzzles/comments/t9uejy/analysis_of_a_puzzle_a_day/) about using [Knuth's Algorithm X](https://en.wikipedia.org/wiki/Knuth%27s_Algorithm_X) to brute force it.

## Approaches

- **Backtracking solver** (`apad_puzzle/solver/`) -- MRV-heuristic exact search. Solves or enumerates solutions for any date. Used as ground truth and to generate training data for the below.
- **Reinforcement learning** -- tried first, eventually abandoned: a poor match for a deterministic, exactly-solvable combinatorial puzzle. See [RL.md](RL.md).
- **TRM (Tiny Recursive Model)** -- current work. See [trm_plan.md](trm_plan.md).

Full chronological development log: [research_notes.md](research_notes.md).

## Environment

Environment is defined here: [apad_puzzle/envs/apad_env.py](apad_puzzle/envs/apad_env.py).

[apad_env_validation.ipynb](notebooks/apad_env_validation.ipynb) contains sanity checks (e.g. same board cell is not allowed to be occupied by two pieces).

Sample board state

<img src="imgs/board_state.png" alt="" width="400"/>

Each piece has a bool chirality state and 4 rotation states

<img src="imgs/single_piece.png" alt="" width="200"/>

## Setup

### Environment

Create the conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate rl
```

Or manually:

```bash
conda create --name rl python=3.10
conda activate rl
conda install pytorch torchvision torchaudio -c pytorch
conda install swig
pip install stable-baselines3 sb3-contrib gymnasium[all] tensorboard jupyter matplotlib scipy numpy pandas
```

### Install Package

Install the project in editable mode for clean imports:

```bash
pip install -e .
```

### Pre-commit Hooks

Set up pre-commit hooks for automatic code quality checks:

```bash
pre-commit install
```

This will run on every commit:
- **ruff** - Fast linting and formatting (Python files)
- **nbqa + ruff** - Linting for notebooks
- **pytest** - Run test suite (excluding slow tests)

To run manually on all files:
```bash
pre-commit run --all-files
```

To skip hooks for a specific commit:
```bash
git commit --no-verify
```

## Testing

Run the test suite:

```bash
pytest                    # Run all tests
pytest -v                 # Verbose output
pytest -m "not slow"      # Skip slow tests
pytest test_apad_env.py::TestBasicEnvironment  # Run specific test class
```

The test suite (`test_apad_env.py`) validates:
- Environment initialization and grid structure
- Piece placement, rotation, and chirality
- Overlap detection and reset functionality
- Date constraint handling
- Island detection for unwinnable states
- Action masking correctness
- Full gameplay mechanics
