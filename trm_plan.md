# TRM Plan

## Why

RL turned out to be a poor fit for this puzzle (see research_notes.md,
2026-01-13): no randomness, exactly solvable by search, not the kind of
problem RL is good at. Pivoting to TRM (Tiny Recursive Model) instead:
a tiny network trained with supervised deep recursion, benchmarked on
puzzles of exactly this shape (Sudoku-Extreme, Maze-Hard, ARC-AGI). We
now have a backtracking solver, so labeled data is not a blocker.

Reimplementing rather than adapting the reference repo: TRM's actual
model + training loop is small, and the reference repo's infra
(ARC-specific augmentation, multi-GPU/Hydra config, puzzle embeddings)
is bloat for one small custom puzzle. Exception: read the reference
implementation closely for the deep-supervision / truncated-backprop
trick and the ACT halting criterion -- easy to get subtly wrong from
the paper alone.

## Plan

1. **Data generation.** Don't just map the ~366 possible dates to
   solutions -- too little, too repetitive. Instead: take a solved
   grid from the solver, mask out a random subset of its placed
   pieces (same trick the curriculum-learning phase used), and train
   on (partial board -> completed board). Unlimited, varied examples
   instead of 366 fixed ones.

2. **Encoding.** Reuse apad_env.py's grid representation. Flatten the
   7x7 grid to 49 cell-tokens, vocab ~10 (invalid cell, empty,
   piece-id 1-8). Same shape for input and target -- per-cell
   classification.

3. **Model.** One tiny network (small transformer or MLP-mixer over
   the 49 tokens), reused recursively: repeatedly refines a latent
   reasoning state `z` and a current-answer guess `y`, conditioned on
   fixed input `x`, over a fixed number of steps. No parameter growth
   with more reasoning steps.

4. **Training loop.** Deep supervision: run several outer segments,
   each unrolling the recursion some number of inner steps, loss
   against the target after each segment, detach `y`/`z` before the
   next segment. Many effective reasoning steps without backprop
   blowing up memory. Trickiest part to get right -- check against the
   reference implementation here.

5. **Loss / eval.** Per-cell cross-entropy against target, masked on
   invalid cells. For eval, don't check exact match against one
   canonical solution -- reuse the solver to check legality of
   whatever grid the model outputs, since a partial board can have
   multiple valid completions.

6. **Compute path.** Get the pipeline correct on the M1 first, small
   model/small data slice, fast free iteration. Move real training
   runs to a rented GPU (RunPod/Lambda/vast.ai, ~$1-2/hr, single
   L40S/4090-class card).

## Open decisions

- ACT halting head (learned early stopping) in v1, or fixed recursion
  step count first and add halting once the basic loop works. Default:
  fixed count first.

## Deferred / not now

- ARC-style data augmentation beyond piece-masking.
- Multi-GPU / distributed training.
- Puzzle-specific embeddings (not needed -- single puzzle family).
