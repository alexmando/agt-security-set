"""Regret Matching: nodes favor the action they regret not having played."""
from collections.abc import Iterable
import math
import time

import networkx as nx
import numpy as np

from ..types import Result
from .brd import run_brd
from .game import SecuritySetGame

MODES = ("sync", "async")


class _History:
    """What every node played, and how many neighbors were out meanwhile."""

    def __init__(self, game: SecuritySetGame):
        """The initial state counts as the first action of each node."""
        self.game = game
        # Both are indexed by action, then by node: turns[1][i] is how many
        # turns i spent in, exposure[1][i] the sum of k[i] over those turns.
        # exposure leaves out the current turn, whose k[i] can still change.
        self.turns = [[1 - a for a in game.s], list(game.s)]
        self.exposure = [[0] * game.n, [0] * game.n]

    def regrets(self, i: int) -> tuple[float, float]:
        """Total regret of i for not staying out and for not joining.

        Joining is regretted in the turns spent out: the penalties paid there,
        minus the cost of joining instead. Staying out is regretted in the
        turns spent in, the other way round.
        """
        seen = [self.exposure[0][i], self.exposure[1][i]]
        seen[self.game.s[i]] += self.game.k[i]
        return (_difference(self.game.c * self.turns[1][i], self.game.beta * seen[1]),
                _difference(self.game.beta * seen[0], self.game.c * self.turns[0][i]))

    def choose(self, i: int, rng: np.random.Generator) -> int:
        """Draw an action with probability proportional to its positive regret."""
        out, joining = (max(0.0, regret) for regret in self.regrets(i))
        total = out + joining
        return int(rng.random() < (joining / total if total > 0 else 0.5))

    def close_turn(self, i: int) -> None:
        """Record the outside neighbors of i in the turn that is ending."""
        self.exposure[self.game.s[i]][i] += self.game.k[i]

    def play(self, i: int, action: int) -> None:
        """Start a new turn of i with action."""
        if action != self.game.s[i]:
            self.game.flip(i)
        self.turns[action][i] += 1

    def rounded(self, threshold: float) -> list[int]:
        """Nodes that were in for at least a threshold share of their turns."""
        return [int(turns_in / (turns_out + turns_in) >= threshold)
                for turns_out, turns_in in zip(*self.turns)]

    def settled(self) -> bool:
        """Whether every node will repeat its current action forever.

        Each node regrets only the action it is playing, so it repeats it with
        probability 1. In an equilibrium the other regret can never grow.
        """
        if not self.game.is_pne():
            return False
        for i, action in enumerate(self.game.s):
            regrets = self.regrets(i)
            if regrets[action] <= 0 or regrets[1 - action] > 0:
                return False
        return True


def _difference(a: float, b: float) -> float:
    """a - b, or exactly 0 when they differ only by rounding."""
    return 0.0 if math.isclose(a, b) else a - b


def regret_matching(G: nx.Graph, mode: str = "async", max_iter: int = 1000,
                    threshold: float = 0.5, c: float = 1.0, beta: float = 2.0,
                    rng: np.random.Generator | None = None,
                    state: Iterable[int] | None = None) -> Result:
    """Run Regret Matching on G, round the frequencies, repair with BRD if needed.

    In one turn every node plays once, drawing its action with probability
    proportional to its positive regrets, or with a fair coin if it has none.
    With mode "sync" all nodes draw together, looking at the same past. With
    "async" they draw one after the other, in an order shuffled at every turn,
    and each already sees what the previous ones did in this turn. state lists
    one initial 0/1 action per node, in the iteration order of G. By default
    everyone starts out. rng is required, since the actions are random.

    At the end a node is selected if it was in for at least a threshold share
    of the turns, initial state included. If this profile is not a pure
    equilibrium, BRD repairs it. S is then always a pure equilibrium, so a
    minimal cover if beta > c.

    Play stops after max_iter turns, or as soon as the actions are certain to
    repeat forever and rounding gives those same actions. Playing on would
    leave S unchanged.

    iterations counts turns, without the initial state and the repair. The
    potential trace holds the initial value, one value per turn, one for the
    rounded profile and one per repair move. metadata reports
    pure_before_repair (about the rounded profile), repair_steps, and settled,
    which tells whether play stopped because the actions had become certain.
    elapsed_time includes the repair.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if max_iter < 0:
        raise ValueError("max_iter must be nonnegative")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1")
    if rng is None:
        raise ValueError("Regret Matching requires rng")

    start = time.perf_counter()
    game = SecuritySetGame(G, c, beta, state)
    history = _History(game)
    trace = [game.potential()]
    iterations = 0

    def finished() -> bool:
        return history.settled() and history.rounded(threshold) == game.s

    settled = finished()
    while not settled and iterations < max_iter:
        if mode == "sync":
            # Everyone draws before anyone plays.
            actions = [history.choose(i, rng) for i in range(game.n)]
            for i in range(game.n):
                history.close_turn(i)
            for i, action in enumerate(actions):
                history.play(i, action)
        else:
            for i in rng.permutation(game.n).tolist():
                action = history.choose(i, rng)
                history.close_turn(i)
                history.play(i, action)
        iterations += 1
        trace.append(game.potential())
        settled = finished()

    for i, action in enumerate(history.rounded(threshold)):
        if action != game.s[i]:
            game.flip(i)
    pure = game.is_pne()
    # run_brd makes no move when the profile is already an equilibrium. Its
    # trace starts with the potential of the rounded profile.
    repair = run_brd(game, "random", rng)
    trace += repair
    elapsed = time.perf_counter() - start
    return Result(S=game.selected(), iterations=iterations, elapsed_time=elapsed,
                  potential_trace=trace, is_pne=game.is_pne(),
                  metadata={"method": "regret_matching", "mode": mode,
                            "max_iter": max_iter, "threshold": threshold,
                            "c": c, "beta": beta, "settled": settled,
                            "pure_before_repair": pure,
                            "repair_steps": len(repair) - 1})
