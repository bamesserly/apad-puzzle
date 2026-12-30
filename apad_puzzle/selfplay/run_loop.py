"""Self-play/train iteration loop -- see selfplay_mcts_plan.md steps 5-6.

Parallelizes self-play across worker processes (games are independent);
trains on random batches from a bounded replay buffer; checkpoints the
network+optimizer periodically (overwriting one file -- the buffer itself
isn't persisted, so a resumed run rebuilds it fresh via self-play); logs
per-iteration metrics to a CSV and TensorBoard for later review/plotting.

Everything a run writes goes in its own runs/<name>/ folder: config.json
(git commit + run_loop args), latest.pt, best.pt, log.csv, TensorBoard events.

Dates are sampled ourselves (random month/day passed to APADEnv) rather than
via APADEnv()'s own internal randomization, so we can log which date was
actually played -- APADEnv() picks a random date internally but never
exposes which one it picked. Fully random each game, no curriculum, per the
plan's open decision.
"""

import csv
import json
import multiprocessing as mp
import os
import random
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import N_ACTIONS
from apad_puzzle.selfplay.network import PolicyValueNet
from apad_puzzle.selfplay.selfplay import self_play_game
from apad_puzzle.selfplay.train import train_step

RUNS_DIR = Path("runs")


def _worker_init() -> None:
    torch.set_num_threads(1)  # avoid thread oversubscription across worker processes


def _play_one_game(state_dict: dict, n_simulations: int, c_puct: float) -> list:
    network = PolicyValueNet(N_ACTIONS)
    network.load_state_dict(state_dict)
    network.eval()
    return self_play_game(APADEnv(), network, n_simulations, c_puct=c_puct, add_root_noise=True)


def random_date() -> tuple[int, int]:
    return random.randint(1, 12), random.randint(1, 31)


def new_run_dir(args: dict) -> Path:
    """Create runs/run00N_<timestamp>/ and record what produced it."""
    n = len(list(RUNS_DIR.glob("run*"))) + 1
    run_dir = RUNS_DIR / f"run{n:03d}_{time.strftime('%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True)
    git_describe = ["git", "describe", "--always", "--dirty", "--exclude=*"]
    commit = subprocess.check_output(git_describe, text=True).strip()
    (run_dir / "config.json").write_text(json.dumps({"commit": commit, "args": args}, indent=2))
    return run_dir


def save_checkpoint(
    network: PolicyValueNet, optimizer: torch.optim.Optimizer, iteration: int, path: Path
) -> None:
    """Write to a temp file then rename over the target -- atomic on POSIX, so a
    kill mid-save can't leave a corrupted checkpoint behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    torch.save(
        {"model": network.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration},
        tmp_path,
    )
    os.replace(tmp_path, path)


def load_checkpoint(path: str, network: PolicyValueNet, optimizer: torch.optim.Optimizer) -> int:
    checkpoint = torch.load(path, map_location="cpu")
    network.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]


def run_loop(
    n_iterations: int = 100_000,
    games_per_iter: int = 16,
    n_simulations: int = 100,
    train_steps_per_iter: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    c_puct: float = 3.0,
    buffer_size: int = 20_000,
    n_workers: int = 8,
    checkpoint_every: int = 20,
    eval_window: int = 20,
    resume_from: str | None = None,
) -> PolicyValueNet:
    run_dir = Path(resume_from).parent if resume_from else new_run_dir(dict(locals()))
    print(f"run folder: {run_dir}")
    network = PolicyValueNet(N_ACTIONS)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    start_iteration = 0
    if resume_from:
        start_iteration = load_checkpoint(resume_from, network, optimizer) + 1
        print(f"resumed from {resume_from} at iteration {start_iteration}")

    buffer: list = []
    recent_wins: deque = deque(maxlen=eval_window)
    best_win_rate = -1.0

    log_file = open(run_dir / "log.csv", "a", newline="")
    log_writer = csv.writer(log_file)
    if not resume_from:
        log_writer.writerow(
            [
                "iteration", "buffer_size", "loss", "policy_loss", "value_loss",
                "train_avg_pieces", "eval_win", "eval_pieces", "eval_month", "eval_day",
                "win_rate", "iter_s", "elapsed_s",
            ]
        )
    tb_writer = SummaryWriter(log_dir=str(run_dir))

    start_time = time.time()
    with mp.Pool(n_workers, initializer=_worker_init) as pool:
        for iteration in range(start_iteration, n_iterations):
            iter_start = time.time()

            state_dict = network.state_dict()
            games = pool.starmap(_play_one_game, [(state_dict, n_simulations, c_puct)] * games_per_iter)
            for game in games:
                buffer.extend(game)
            if len(buffer) > buffer_size:
                buffer = buffer[-buffer_size:]
            train_avg_pieces = np.mean([len(game) for game in games])

            losses = []
            for _ in range(train_steps_per_iter):
                idx = np.random.choice(len(buffer), size=min(batch_size, len(buffer)), replace=False)
                batch = [buffer[i] for i in idx]
                grid_batch = np.stack([b[0] for b in batch])
                remaining_batch = np.stack([b[1] for b in batch])
                pi_batch = np.stack([b[2] for b in batch])
                z_batch = np.array([b[3] for b in batch], dtype=np.float32)
                losses.append(
                    train_step(network, optimizer, grid_batch, remaining_batch, pi_batch, z_batch)
                )
            loss, policy_loss, value_loss = (float(np.mean(x)) for x in zip(*losses))

            eval_month, eval_day = random_date()
            trajectory = self_play_game(
                APADEnv(eval_month, eval_day), network, n_simulations,
                c_puct=c_puct, temperature=0.0, add_root_noise=False,
            )
            eval_pieces = len(trajectory)
            won = trajectory[-1][3] == 1.0
            recent_wins.append(won)
            win_rate = sum(recent_wins) / len(recent_wins)

            iter_s = time.time() - iter_start
            elapsed = time.time() - start_time
            print(
                f"iter {iteration:4d}  buffer={len(buffer):5d}  loss={loss:.3f} "
                f"(policy={policy_loss:.3f} value={value_loss:.3f})  "
                f"pieces: train={train_avg_pieces:.1f} eval={eval_pieces}  "
                f"eval_win={won} ({eval_month}/{eval_day})  win_rate(last {len(recent_wins)})={win_rate:.2f}  "
                f"iter={iter_s:.1f}s  elapsed={elapsed:.0f}s"
            )
            log_writer.writerow(
                [
                    iteration, len(buffer), f"{loss:.4f}", f"{policy_loss:.4f}", f"{value_loss:.4f}",
                    f"{train_avg_pieces:.2f}", won, eval_pieces, eval_month, eval_day,
                    f"{win_rate:.3f}", f"{iter_s:.1f}", f"{elapsed:.1f}",
                ]
            )
            log_file.flush()
            tb_writer.add_scalar("loss/total", loss, iteration)
            tb_writer.add_scalar("loss/policy", policy_loss, iteration)
            tb_writer.add_scalar("loss/value", value_loss, iteration)
            tb_writer.add_scalar("pieces/train_avg", train_avg_pieces, iteration)
            tb_writer.add_scalar("pieces/eval", eval_pieces, iteration)
            tb_writer.add_scalar("eval_win", float(won), iteration)
            tb_writer.add_scalar("win_rate", win_rate, iteration)
            tb_writer.add_scalar("buffer_size", len(buffer), iteration)
            tb_writer.add_scalar("iter_seconds", iter_s, iteration)

            if (iteration + 1) % checkpoint_every == 0:
                save_checkpoint(network, optimizer, iteration, run_dir / "latest.pt")
                if win_rate > best_win_rate:
                    best_win_rate = win_rate
                    save_checkpoint(network, optimizer, iteration, run_dir / "best.pt")

    log_file.close()
    tb_writer.close()
    return network


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume_from", help="checkpoint path, e.g. runs/<name>/latest.pt")
    resume_from = parser.parse_args().resume_from
    config = {}
    if resume_from:  # keep the original run's settings
        config = json.loads(Path(resume_from).with_name("config.json").read_text())["args"]
    run_loop(**config | {"resume_from": resume_from})
