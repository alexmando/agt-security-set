"""Best Response Dynamics: unhappy nodes move one at a time until none is left."""
from collections.abc import Iterable, Iterator
import heapq
import time
from typing import Any

import networkx as nx
import numpy as np

from ..types import Result
from .game import SecuritySetGame

ORDERS = ("random", "round_robin", "most_unhappy_first")


def _unhappy(game: SecuritySetGame, i: int) -> bool:
    return game.best_response(i) != game.s[i]


# Each policy yields the next unhappy node. The caller flips it before asking
# for another one, so the code after a yield already sees the updated game.

def _random(game: SecuritySetGame, rng: np.random.Generator) -> Iterator[int]:
    """Uniform draw among the unhappy nodes. A move costs O(deg)."""
    pool = [i for i in range(game.n) if _unhappy(game, i)]
    position = {i: p for p, i in enumerate(pool)}
    while pool:
        i = pool[rng.integers(len(pool))]
        yield i
        for j in (i, *game.neighbors[i]):
            if _unhappy(game, j):
                if j not in position:
                    position[j] = len(pool)
                    pool.append(j)
            elif j in position:
                # Fill the hole with the last element to delete in O(1).
                p, last = position.pop(j), pool.pop()
                if last != j:
                    pool[p] = last
                    position[last] = p


def _cyclic(game: SecuritySetGame, sequence: list[int]) -> Iterator[int]:
    """Scan the sequence repeatedly until one full pass has no move."""
    moved = True
    while moved:
        moved = False
        for i in sequence:
            if _unhappy(game, i):
                moved = True
                yield i


def _most_unhappy_first(game: SecuritySetGame) -> Iterator[int]:
    """Largest gain first, ties to the lowest index. A move costs O(deg log m)."""
    heap = [(-game.gain(i), i) for i in range(game.n) if _unhappy(game, i)]
    heapq.heapify(heap)
    while heap:
        negative_gain, i = heapq.heappop(heap)
        # Skip entries made obsolete by later moves of i or of its neighbors.
        if -negative_gain != game.gain(i) or not _unhappy(game, i):
            continue
        yield i
        for j in (i, *game.neighbors[i]):
            if _unhappy(game, j):
                heapq.heappush(heap, (-game.gain(j), j))


def run_brd(game: SecuritySetGame, order: str | Iterable[Any] = "random",
            rng: np.random.Generator | None = None) -> list[float]:
    """Move game in place to a pure equilibrium and return the potential trace.

    The trace holds the initial potential and one value per move. order is a
    name in ORDERS, or a permutation of the original node labels to scan
    cyclically (for example by degree). Only "random" needs rng.
    """
    if not isinstance(order, str):
        labels = list(order)
        if len(labels) != game.n or set(labels) != set(game.index):
            raise ValueError("order must contain each node exactly once")
        moves = _cyclic(game, [game.index[v] for v in labels])
    elif order == "random":
        if rng is None:
            raise ValueError("The random order requires rng")
        moves = _random(game, rng)
    elif order == "round_robin":
        moves = _cyclic(game, list(range(game.n)))
    elif order == "most_unhappy_first":
        moves = _most_unhappy_first(game)
    else:
        raise ValueError(f"Unknown order: {order}")

    trace = [game.potential()]
    for i in moves:
        game.flip(i)
        trace.append(game.potential())
    return trace


def best_response_dynamics(G: nx.Graph, c: float = 1.0, beta: float = 2.0,
                           order: str | Iterable[Any] = "random",
                           init_state: str | Iterable[int] = "zeros",
                           rng: np.random.Generator | None = None) -> Result:
    """Run asynchronous BRD on G. See run_brd for the accepted orders.

    init_state is "zeros" (everyone out), "ones" (everyone in), "random", or
    one 0/1 action per node in the iteration order of G. Pass rng whenever the
    order or the initial state is random.

    Every move strictly raises the potential, so the run always terminates. For
    beta > c > 0 it takes at most (c n + beta m) / min(c, beta - c) moves and S
    is a minimal cover. iterations counts moves, not visits to happy nodes.
    elapsed_time includes building the game but not the final equilibrium check.
    """
    start = time.perf_counter()
    if not isinstance(init_state, str):
        state, init_name = init_state, "custom"
    else:
        init_name = init_state
        if init_state == "zeros":
            state = [0] * len(G)
        elif init_state == "ones":
            state = [1] * len(G)
        elif init_state == "random":
            if rng is None:
                raise ValueError("The random initial state requires rng")
            state = rng.integers(0, 2, len(G)).tolist()
        else:
            raise ValueError(f"Unknown initial state: {init_state}")

    game = SecuritySetGame(G, c, beta, state)
    trace = run_brd(game, order, rng)
    elapsed = time.perf_counter() - start
    return Result(S=game.selected(), iterations=len(trace) - 1,
                  elapsed_time=elapsed, potential_trace=trace,
                  is_pne=game.is_pne(),
                  metadata={"method": "brd",
                            "order": order if isinstance(order, str) else "custom",
                            "init_state": init_name, "c": c, "beta": beta})
