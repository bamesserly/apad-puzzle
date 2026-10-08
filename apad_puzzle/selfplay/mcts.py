"""PUCT MCTS guided by PolicyValueNet -- see selfplay_mcts_plan.md step 2.

Promoted from notebooks/selfplay/mcts.ipynb once validated there.
"""

import math

import numpy as np
import torch

from apad_puzzle.envs.apad_env import APADEnv
from apad_puzzle.selfplay.action_space import RAW_ACTION, mrv_mask
from apad_puzzle.selfplay.network import PolicyValueNet, encode_obs, masked_policy


class Node:
    def __init__(self, prior: float):
        self.prior = prior
        self.children: dict[int, "Node"] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.expanded = False

    @property
    def value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0


def puct_score(parent: Node, child: Node, c_puct: float) -> float:
    exploration = c_puct * child.prior * math.sqrt(parent.visit_count) / (1 + child.visit_count)
    return child.value + exploration


def select_child(node: Node, c_puct: float) -> tuple[int, Node]:
    return max(node.children.items(), key=lambda item: puct_score(node, item[1], c_puct))


def expand(node: Node, env: APADEnv, network: PolicyValueNet) -> float:
    """First visit to a node: get policy/value from the network, one child per MRV move."""
    grid_onehot, remaining = encode_obs(env)
    grid_t = torch.from_numpy(grid_onehot).unsqueeze(0)
    remaining_t = torch.from_numpy(remaining).unsqueeze(0)

    with torch.no_grad():
        policy_logits, value = network(grid_t, remaining_t)

    legal_mask = torch.from_numpy(mrv_mask(env))
    policy = masked_policy(policy_logits.squeeze(0), legal_mask)

    for action in torch.nonzero(legal_mask).flatten().tolist():
        node.children[action] = Node(prior=policy[action].item())
    node.expanded = True

    return value.item()


def mrv_step(env: APADEnv, action: int) -> tuple[bool, bool]:
    """env.step on a compact action -> (terminated, truncated), also truncating
    on an MRV dead end (a cell or piece with no legal move left).
    """
    _, _, terminated, truncated, _ = env.step(int(RAW_ACTION[action]))
    return terminated, truncated or (not terminated and not mrv_mask(env).any())


def run_simulation(env: APADEnv, root: Node, network: PolicyValueNet, c_puct: float) -> bool:
    """One simulation: descend via PUCT, evaluate the leaf, back the value up.

    Returns True if it ended at a real terminal state (not a network guess).
    No sign-flip on backup -- single-player, so "how winnable" means the same
    thing at every node along the path.
    """
    node = root
    path = [node]
    terminated = truncated = False

    while node.expanded:
        action, node = select_child(node, c_puct)
        path.append(node)
        terminated, truncated = mrv_step(env, action)
        if terminated or truncated:
            break

    if terminated:
        value, real_outcome = 1.0, True
    elif truncated:
        value, real_outcome = 0.0, True
    else:
        value, real_outcome = expand(node, env, network), False

    for visited in path:
        visited.visit_count += 1
        visited.value_sum += value

    return real_outcome


def add_dirichlet_noise(root: Node, eps: float = 0.25) -> None:
    """Mix Dirichlet noise into the root's priors (standard AlphaZero self-play
    trick): with ~800+ near-uniform legal moves, c_puct's exploration bonus
    alone is too diluted to keep search from collapsing onto whichever action
    got a lucky value first. alpha scales down as legal moves grow, per the
    usual "alpha ~ 10 / n_actions" heuristic.
    """
    actions = list(root.children.keys())
    alpha = 10.0 / len(actions)
    noise = np.random.dirichlet([alpha] * len(actions))
    for action, n in zip(actions, noise):
        child = root.children[action]
        child.prior = (1 - eps) * child.prior + eps * n


def run_mcts(
    env: APADEnv,
    network: PolicyValueNet,
    n_simulations: int,
    c_puct: float = 3.0,
    add_noise: bool = False,
) -> tuple[Node, int]:
    """Run n_simulations from the env's current (real) state; leaves env state unchanged.

    add_noise applies add_dirichlet_noise() to the root -- use for self-play
    data generation, not for evaluation (where we want the network's honest,
    undisturbed search).

    Returns (root, n_real_outcomes) -- root.children[*].visit_count is the
    search-refined policy.
    """
    root_state = env.save_state()
    root = Node(prior=1.0)
    expand(root, env, network)  # doesn't mutate env: no step() calls inside
    if add_noise and root.children:
        add_dirichlet_noise(root)

    n_real_outcomes = 0
    for _ in range(n_simulations):
        env.load_state(root_state)
        n_real_outcomes += run_simulation(env, root, network, c_puct)

    env.load_state(root_state)
    return root, n_real_outcomes
