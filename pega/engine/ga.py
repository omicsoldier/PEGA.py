"""
pega.engine.ga
==============
The generational loop for PEGA's genetic algorithm.

Everything it needs already existed — population generation, batch
scoring, five selection operators, four crossover operators, seven
mutation strategies, statistics and FASTA I/O. What was missing was the
loop that puts them together; this is it.

One generation
--------------
1. Score the population and set its fitness (:class:`Objective`).
2. Keep the top ``elitism`` individuals unchanged.
3. Select parents (:mod:`pega.operators.selection`).
4. Pair them, cross over (:mod:`pega.operators.crossover`), mutate
   (:mod:`pega.operators.mutation`), and fill the rest of the next
   generation with the offspring.
5. Repeat until ``generations`` is reached or ``patience`` generations
   pass without the best fitness improving.

Length
------
Offspring keep the parents' length under ``single_point``, ``two_point``
and ``uniform``. ``cut_and_splice`` can change it, which is why
``min_length``/``max_length`` exist: an unbounded cut-and-splice run
drifts towards whatever length the predictors happen to favour, including
2-mers.

References
----------
Goldberg, D.E. (1989). Genetic Algorithms in Search, Optimization and
  Machine Learning. Addison-Wesley.
Porto, W.F. et al. (2018). In silico optimization of a guava antimicrobial
  peptide enables combinatorial exploration for peptide design.
  Nat. Commun. 9, 1490. doi:10.1038/s41467-018-03746-3
"""

from __future__ import annotations

import contextlib
import random

import numpy as np
import pandas as pd

from pega.engine.base import (
    Objective,
    OptimizationResult,
    Stopwatch,
    iteration_row,
    resolve_rng,
)
from pega.operators.crossover import crossover
from pega.operators.mutation import delete_aa, insert_aa, mutate
from pega.operators.selection import selection


@contextlib.contextmanager
def _seeded_operators(seed: int | np.random.Generator | None):
    """Seed the global RNGs the operators draw from, then restore them.

    crossover and mutation call ``random`` and ``numpy.random`` directly,
    so a generator passed to :func:`run_ga` cannot reach them. Seeding the
    global state is the only way to make a GA run reproducible — and
    restoring it afterwards is what keeps that from changing every other
    draw in the caller's process.
    """
    if seed is None or isinstance(seed, np.random.Generator):
        yield
        return
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def run_ga(
    initial: list[str],
    objective: Objective,
    generations: int = 20,
    selection_method: str = "tournament",
    tournament_k: int = 3,
    crossover_method: str = "single_point",
    crossover_rate: float = 0.9,
    mutation_strategy: str = "blosum62_weighted",
    mutation_rate: float = 0.1,
    indel_rate: float = 0.0,
    elitism: int = 2,
    min_length: int = 5,
    max_length: int = 50,
    patience: int | None = None,
    seed: int | np.random.Generator | None = None,
    verbose: bool = True,
) -> OptimizationResult:
    """Evolve ``initial`` with a generational genetic algorithm.

    Parameters
    ----------
    initial : list[str]
        Starting population. Build one with
        :func:`pega.population.generate_random`,
        :func:`~pega.population.generate_from_seed` or
        :func:`~pega.population.generate_from_fasta`.
    objective : Objective
        The fitness to maximise, and the thing that scores batches.
    generations : int
        Generations to run. Each one costs a predictor pass over the
        peptides it has not seen before.
    selection_method : str
        ``"tournament"``, ``"proportional"``, ``"rank"``, ``"elitism"``
        or ``"sus"``.
    tournament_k : int
        Tournament size, used only by ``"tournament"``.
    crossover_method : str
        ``"single_point"``, ``"two_point"``, ``"uniform"`` or
        ``"cut_and_splice"``.
    crossover_rate : float
        Probability that a pair is crossed rather than copied.
    mutation_strategy : str
        A strategy from :mod:`pega.operators.mutation`. The default is
        ``blosum62_weighted`` rather than ``blosum62``: the greedy
        BLOSUM62 substitution is a fixed residue-to-residue map, and ten
        of the twenty residues sit in two-cycles under it (A↔S, D↔E, F↔Y,
        I↔V, K↔R), so it explores only *which* positions change, never
        what they become.
    mutation_rate : float
        Passed to :func:`~pega.operators.mutation.mutate`; it is a
        ceiling on the positions changed, not the count.
    indel_rate : float
        Probability that an offspring also gains or loses one residue.
        ``0.0`` keeps the population at one length.
    elitism : int
        Individuals carried to the next generation untouched.
    min_length, max_length : int
        Offspring outside this range are discarded and the parent is kept
        instead. Only reachable through ``cut_and_splice`` or
        ``indel_rate``.
    patience : int or None
        Stop early after this many generations with no improvement in the
        best fitness. ``None`` runs all ``generations``.
    seed : int or None
        Makes the run reproducible. An ``int`` also seeds the global
        ``random`` and ``numpy.random`` generators that the crossover and
        mutation operators draw from, restoring both afterwards so the
        caller's own stream is untouched. Passing a
        ``numpy.random.Generator`` seeds only this function's own choices,
        since a generator cannot be installed as the global state the
        operators read.
    verbose : bool
        Print one line per generation.

    Returns
    -------
    OptimizationResult
    """
    if not initial:
        raise ValueError("initial population is empty.")
    if elitism < 0 or elitism > len(initial):
        raise ValueError(
            f"elitism must be between 0 and the population size "
            f"({len(initial)}), got {elitism}."
        )

    with _seeded_operators(seed):
        return _evolve(
            initial=initial,
            objective=objective,
            generations=generations,
            selection_method=selection_method,
            tournament_k=tournament_k,
            crossover_method=crossover_method,
            crossover_rate=crossover_rate,
            mutation_strategy=mutation_strategy,
            mutation_rate=mutation_rate,
            indel_rate=indel_rate,
            elitism=elitism,
            min_length=min_length,
            max_length=max_length,
            patience=patience,
            verbose=verbose,
            rng=resolve_rng(seed),
        )


def _evolve(
    initial: list[str],
    objective: Objective,
    generations: int,
    selection_method: str,
    tournament_k: int,
    crossover_method: str,
    crossover_rate: float,
    mutation_strategy: str,
    mutation_rate: float,
    indel_rate: float,
    elitism: int,
    min_length: int,
    max_length: int,
    patience: int | None,
    verbose: bool,
    rng: np.random.Generator,
) -> OptimizationResult:
    """The generational loop itself; see :func:`run_ga` for the arguments."""
    watch = Stopwatch()
    size = len(initial)

    population = list(initial)
    history: list[dict] = []
    best_seq, best_fit = "", -np.inf
    stale = 0

    for gen in range(generations):
        fitness = objective(population, label=f"G_{gen}")

        order = np.argsort(fitness)[::-1]
        if fitness[order[0]] > best_fit:
            best_fit = float(fitness[order[0]])
            best_seq = population[order[0]]
            stale = 0
        else:
            stale += 1

        row = iteration_row(gen, fitness, population, watch.lap())
        history.append(row)
        if verbose:
            print(
                f"  G{gen:<3} best={row['best']:.4f} mean={row['mean']:.4f} "
                f"unique={row['unique']:>4}/{size}"
            )

        if patience is not None and stale >= patience:
            if verbose:
                print(f"  stopped: {stale} generations without improvement")
            break
        if gen == generations - 1:
            break

        # ── Next generation ────────────────────────────────────────────
        frame = pd.DataFrame({
            "seq_name": [f"G_{gen}_{i:05d}" for i in range(size)],
            "seq_aa": population,
            "mean_geometric": fitness,
        })

        survivors = [population[i] for i in order[:elitism]]
        n_parents = max(2, size - len(survivors))
        parents = list(selection(
            frame, n_parents, method=selection_method, k=tournament_k
        )["seq_aa"])
        if not parents:                       # every selector can return none
            parents = survivors or population

        children: list[str] = []
        while len(children) < size - len(survivors):
            a, b = (parents[int(rng.integers(len(parents)))] for _ in range(2))
            children.extend(
                _breed(a, b, rng, crossover_method, crossover_rate,
                       mutation_strategy, mutation_rate, indel_rate,
                       min_length, max_length)
            )
        population = survivors + children[: size - len(survivors)]

    final = _final_frame(objective, population, best_seq, best_fit)
    return OptimizationResult(
        algorithm="ga",
        best_sequence=best_seq,
        best_fitness=best_fit,
        population=final,
        history=pd.DataFrame(history),
        evaluations=objective.evaluations,
        cache_hits=objective.cache_hits,
        seconds=watch.total,
    )


def _breed(
    a: str,
    b: str,
    rng: np.random.Generator,
    crossover_method: str,
    crossover_rate: float,
    mutation_strategy: str,
    mutation_rate: float,
    indel_rate: float,
    min_length: int,
    max_length: int,
) -> list[str]:
    """Produce two offspring from two parents, or copies when a step fails."""
    if rng.random() < crossover_rate:
        try:
            kids = list(crossover(a, b, method=crossover_method))
        except ValueError:
            # Too short for this operator, or unequal lengths for one that
            # needs them equal. Carrying the parents through is better than
            # aborting a whole run over one unlucky pair.
            kids = [a, b]
    else:
        kids = [a, b]

    out = []
    for kid, parent in zip(kids, (a, b)):
        try:
            kid = mutate(kid, mutation_rate, mutation_strategy)
            if indel_rate and rng.random() < indel_rate:
                kid = _indel(kid, rng, min_length, max_length)
        except ValueError:
            kid = parent
        out.append(kid if min_length <= len(kid) <= max_length else parent)
    return out


def _indel(seq: str, rng: np.random.Generator, min_length: int, max_length: int) -> str:
    """Insert or delete one residue, whichever the length bounds allow."""
    can_grow = len(seq) < max_length
    can_shrink = len(seq) > max(2, min_length)
    if can_grow and can_shrink:
        return insert_aa(seq) if rng.random() < 0.5 else delete_aa(seq)
    if can_grow:
        return insert_aa(seq)
    if can_shrink:
        return delete_aa(seq)
    return seq


def _final_frame(
    objective: Objective,
    population: list[str],
    best_seq: str,
    best_fit: float,
) -> pd.DataFrame:
    """Return the final population as a scored frame.

    Prefers the full frame from the last predictor batch, which carries
    every predictor and ensemble column; falls back to sequence and
    fitness alone when the objective is a plain callable.
    """
    frame = objective.last_frame
    if frame is not None and set(population) <= set(frame["seq_aa"]):
        out = frame[frame["seq_aa"].isin(population)].copy()
        return out.sort_values("mean_geometric", ascending=False).reset_index(
            drop=True
        )

    fitness = [objective.cache.get(s, best_fit if s == best_seq else 0.0)
               for s in population]
    return pd.DataFrame({
        "seq_name": [f"final_{i:05d}" for i in range(len(population))],
        "seq_aa": population,
        "mean_geometric": fitness,
    }).sort_values("mean_geometric", ascending=False).reset_index(drop=True)
