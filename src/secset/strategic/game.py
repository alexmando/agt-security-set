"""Strategic security game: local payoffs, best responses and exact potential."""
from collections.abc import Iterable
import math
from typing import Any

import networkx as nx

from ..graphs import relabel_to_int, restore_labels


class SecuritySetGame:
    """State of the game in which each node joins S (1) or stays out (0).

    Joining costs c. Staying out costs beta for each incident uncovered edge.
    Players are the integers 0..n-1, in the iteration order of G, also when
    the labels of G are integers in another order. labels and index convert
    between the two, and selected() returns S with the original labels.

    s, k, size and uncovered are read-only for callers: change them with flip.
    """

    def __init__(self, G: nx.Graph, c: float = 1.0, beta: float = 2.0,
                 state: Iterable[int] | None = None):
        """state lists one 0/1 action per player. By default everyone is out."""
        if G.is_directed():
            raise ValueError("Expected an undirected graph")
        if not (0 < c < math.inf and 0 < beta < math.inf):
            raise ValueError("c and beta must be positive and finite")
        H, self.labels, self.index = relabel_to_int(G)
        self.c, self.beta, self.n = c, beta, len(H)
        self.neighbors = [[j for j in H[i] if j != i] for i in range(self.n)]

        actions = [0] * self.n if state is None else list(state)
        if len(actions) != self.n or any(a not in (0, 1) for a in actions):
            raise ValueError("state must contain one 0/1 action per node")
        # Start from "everyone out", where all edges are uncovered, then let
        # the selected nodes join. A self-loop stays in k[i] permanently: only
        # i can cover it, consistently with cover.is_minimal.
        self.s = [0] * self.n
        self.k = [len(H[i]) for i in range(self.n)]
        self.size = 0
        self.uncovered = sum(1 for i in H for j in H[i] if i <= j)
        for i, action in enumerate(actions):
            if action:
                self.flip(i)

    def payoff(self, i: int) -> float:
        """Current payoff u_i(s), from local information only."""
        return -self.c if self.s[i] else -self.beta * self.k[i]

    def gain(self, i: int) -> float:
        """Payoff change if i alone switches action. Equals the change in potential."""
        joining = self.beta * self.k[i] - self.c
        return -joining if self.s[i] else joining

    def best_response(self, i: int) -> int:
        """Action maximizing the payoff of i while the others stay fixed.

        With beta > c this means: join iff k[i] >= 1. The comparison below also
        covers beta <= c. An indifferent node (beta * k[i] == c, up to rounding)
        keeps its action, so every best-response move strictly improves.
        """
        penalty = self.beta * self.k[i]
        if math.isclose(penalty, self.c):
            return self.s[i]
        return int(penalty > self.c)

    def is_pne(self) -> bool:
        """Whether no node can gain by deviating alone. Takes O(n)."""
        return all(self.best_response(i) == self.s[i] for i in range(self.n))

    def potential(self) -> float:
        """Phi(s) = -c|S| - beta U(S), in O(1) from the maintained counts."""
        return -self.c * self.size - self.beta * self.uncovered

    def flip(self, i: int) -> None:
        """Switch the action of i and update all counters in O(deg(i))."""
        change = -1 if self.s[i] == 0 else 1  # change in outside neighbors
        self.s[i] = 1 - self.s[i]
        self.size -= change
        self.uncovered += change * self.k[i]
        for j in self.neighbors[i]:
            self.k[j] += change

    def selected(self) -> set[Any]:
        """Current S with the original node labels."""
        return restore_labels({i for i, a in enumerate(self.s) if a}, self.labels)
