# Self-Play + MCTS Plan (tabula rasa RL)

## Why

Committed to pushing pure self-play RL (no external solved-board data,
no solver-as-oracle) as an active track, in parallel with TRM and
curriculum learning. Plain masked PPO plateaued regardless of
n_timesteps (research_notes.md) -- that's evidence against "more of
the same, longer," not against RL in general. This plan is a
qualitatively different mechanism: search-amplified self-play,
AlphaZero-style, closer in spirit to DeepCube / Autodidactic Iteration
(McAleer et al., solving Rubik's Cube with zero human solution data)
than to Go/chess -- single-player, deterministic, sparse terminal
reward, same shape of problem as ours, and it worked on a state space
vastly larger than this puzzle's.

Core idea: replace the solver's hand-designed MRV heuristic with a
*learned* heuristic (a network's policy/value estimate), discovered
by having the network's own search play against itself and learn from
the outcomes. No external labels enter the loop.

Also newly relevant: solver benchmarking this session found wall time
per date ranging 0.1s to 517s across just 10 random samples (mean
~188s) -- confirms this puzzle is not trivially fast to solve exactly,
so a fast learned policy has real practical value here, not just
academic interest.

## Plan

1. **Network.** Dual-head (policy + value), shared trunk. Input:
   apad_env's existing grid + remaining-pieces encoding (same
   representation TRM uses -- no new encoding work). Policy head:
   logits over the action space, masked by the existing
   `action_masks()`. Value head: scalar win-probability estimate.
   Small CNN or small transformer over the 7x7 grid, not
   recurrent/LSTM -- state is fully observable and Markovian (current
   grid + remaining pieces already contains everything; nothing needs
   to be "remembered" across moves), so a plain feedforward-ish net
   conditioned on current state handles early/late-game differences
   fine, same as a single MRV formula already does without memory.

2. **MCTS core.** Reuse `APADEnv.save_state()`/`load_state()` directly
   (already built for the solver's backtracking) for simulate-then-
   undo during search. PUCT selection (UCB with the network's policy
   as prior). At a leaf, evaluate with the network's value head
   directly instead of rolling out to a terminal state (the standard
   AlphaZero efficiency trick). Backup the value along the visited
   path.

3. **Self-play loop.** From the real current state, run N MCTS
   simulations to get an improved visit-count policy `pi` (better than
   the network's raw policy alone, because search refined it). Take
   the real move by `pi` (temperature > 0 early in self-play for
   exploration/data diversity, near-greedy later). Repeat to
   game end. Record every `(state, pi, eventual outcome z)` along the
   trajectory into a replay buffer.

4. **Training loop.** Sample batches from the buffer. Cross-entropy
   loss on policy head vs `pi`, MSE loss on value head vs `z`. Simpler
   than TRM's deep-supervision trick -- no truncated-backprop subtlety,
   just standard supervised losses on accumulating self-play data.

5. **Iteration loop.** Alternate self-play (generate more games with
   current weights) and training (update weights on the growing
   buffer). This is the actual bootstrapping mechanism -- better
   network -> sharper search -> better training targets -> better
   network. Periodically evaluate: solve rate over held-out random
   dates (not just recently-trained-on ones), tracked over iterations,
   as the real progress signal -- loss curves alone won't tell you if
   the loop is actually improving.

6. **Compute / engineering plan.** MCTS simulation is CPU-bound (many
   env copy/step calls per simulation); network eval wants batched GPU
   calls. Batch leaf evaluations across multiple parallel search trees
   rather than one board at a time, or the GPU sits idle waiting on
   single-board requests -- this is the standard AlphaZero engineering
   headache and doesn't show up at all in TRM's plain train-on-a-fixed-
   dataset pipeline. Start at smoke scale locally (few simulations,
   easier/smaller subset of dates) to validate correctness before
   committing real compute; move the real self-play/training runs to
   a rented box with real CPU parallelism for the self-play workers.

7. **Evaluation.** Primary metric: solve rate across held-out random
   dates. Secondary: episode-length / pieces-placed distribution
   (reuse the existing episode-length tracking from training_utils.py).
   Bar to clear to make this worth it in practice: beat the classical
   solver's reliability and speed on the puzzle's hard-tail dates
   (the 517s-and-up end of the distribution), not just match its
   average case.

## Open decisions

- Self-play date curriculum (e.g., weight easier dates more early on)
  vs. fully uniform random dates from the start. Still tabula rasa
  either way -- it's about which of the agent's *own* games get
  prioritized, not external solutions -- but worth deciding explicitly
  rather than defaulting silently.
- Network architecture specifics (CNN vs. small transformer) --
  decide empirically at smoke scale.
- Raw ~2752 action space vs. a reduced/deduplicated encoding (the env
  already notes actual unique actions are roughly half of 2752 after
  symmetries) -- reuse `_iter_valid_placements`/`get_valid_actions_for_piece`.
- Temperature schedule and MCTS simulation count per move -- standard
  AlphaZero hyperparameters, tune empirically rather than guess up
  front.

## Deferred / not now

- HER / intrinsic-motivation exploration bonuses -- legitimate
  alternative levers if plain self-play + MCTS stalls, but start with
  the best-precedented mechanism (DeepCube-style) first.
- Two-player/adversarial framing -- not applicable, single-player
  puzzle.
- Head-to-head comparison against a DLX-based classical solver as a
  speed/reliability baseline -- worth doing eventually, separate track
  from this plan.
