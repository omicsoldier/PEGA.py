"""
pega.engine.de
==============
Differential evolution over peptide sequence space.

Like PSO, DE works on the ``L × 20`` relaxed matrix described in
:mod:`pega.engine.base`. For each target vector it builds a mutant from a
weighted difference of other population members, mixes mutant and target
by binomial crossover, and keeps whichever of the two scores better:

    mutant = base + F·(x_r1 − x_r2)
    trial  = mutant where rand < CR, else target        (plus one forced
                                                         position)
    target = trial if fit(trial) >= fit(target)

Strategies
----------
``rand/1/bin``
    ``base`` is a random member. The classic; explores most.
``best/1/bin``
    ``base`` is the current best. Converges faster, and sooner into a
    local optimum.
``current-to-best/1/bin``
    ``base`` is the target nudged towards the best. A middle course.

Why the self-scaling difference matters here
--------------------------------------------
``F·(x_r1 − x_r2)`` takes its step size from how spread out the population
currently is: wide early, narrow once members converge. Nothing tunes
that — it falls out of the population itself, which is DE's main
advantage over a GA whose mutation rate is whatever you set it to and
stays there all run.

Greedy replacement also means a DE population never gets worse, which a
generational GA without elitism can.

References
----------
Storn, R. & Price, K. (1997). Differential evolution — a simple and
  efficient heuristic for global optimization over continuous spaces.
  Journal of Global Optimization, 11, 341-359.
Das, S. & Suganthan, P.N. (2011). Differential evolution: a survey of the
  state-of-the-art. IEEE Trans. Evol. Comput., 15(1), 4-31.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pega.engine.base import (
    Objective,
    OptimizationResult,
    Stopwatch,
    decode,
    encode,
    iteration_row,
    resolve_rng,
)

STRATEGIES = ("rand/1/bin", "best/1/bin", "current-to-best/1/bin")


def run_de(
    initial: list[str],
    objective: Objective,
    iterations: int = 20,
    strategy: str = "rand/1/bin",
    F: float = 0.8,
    CR: float = 0.9,
    dither: tuple[float, float] | None = (0.5, 1.0),
    patience: int | None = None,
    seed: int | np.random.Generator | None = None,
    verbose: bool = True,
) -> OptimizationResult:
    """Optimise peptides with differential evolution.

    Parameters
    ----------
    initial : list[str]
        Starting population, **all of the same length**. DE needs at
        least four members for ``rand/1/bin`` (a target plus three
        distinct others); fewer raises.
    objective : Objective
        The fitness to maximise, and the thing that scores batches.
    iterations : int
        Generations to run. Each costs one predictor pass over the trial
        peptides not already seen.
    strategy : str
        One of :data:`STRATEGIES`.
    F : float
        Differential weight, scaling the difference vector. Ignored when
        ``dither`` is set.
    CR : float
        Crossover probability — the fraction of positions taken from the
        mutant. One position is always taken, so a trial is never a copy
        of its target.
    dither : tuple[float, float] or None
        Draw ``F`` uniformly from this range once per generation instead
        of holding it fixed. Dithering is the cheapest known improvement
        to DE's robustness (Das & Suganthan, 2011); ``None`` uses ``F``.
    patience : int or None
        Stop after this many generations with no improvement.
    seed : int, numpy.random.Generator or None
        Seeds all of DE's randomness.
    verbose : bool
        Print one line per generation.

    Returns
    -------
    OptimizationResult
    """
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Available: {list(STRATEGIES)}"
        )
    if not initial:
        raise ValueError("initial population is empty.")
    needed = 4 if strategy == "rand/1/bin" else 3
    if len(initial) < needed:
        raise ValueError(
            f"Strategy {strategy!r} needs at least {needed} members "
            f"(a target plus distinct others), got {len(initial)}."
        )
    if not 0 <= CR <= 1:
        raise ValueError(f"CR must be in [0, 1], got {CR}.")

    rng = resolve_rng(seed)
    watch = Stopwatch()

    population = encode(initial)
    n, length, n_aa = population.shape

    sequences = decode(population)
    fitness = objective(sequences, label="D_0")

    best = int(np.argmax(fitness))
    best_seq, best_fit = sequences[best], float(fitness[best])

    history = [iteration_row(0, fitness, sequences, watch.lap())]
    if verbose:
        _report(0, history[-1], n)

    stale = 0
    for step in range(1, iterations):
        f_now = (
            rng.uniform(*dither) if dither is not None else F
        )
        trials = _build_trials(
            population, fitness, strategy, f_now, CR, rng, n, length, n_aa
        )

        trial_seqs = decode(trials)
        trial_fit = objective(trial_seqs, label=f"D_{step}")

        # Greedy replacement: ">=" rather than ">" lets a trial of equal
        # fitness through, which keeps the population drifting across
        # plateaus instead of freezing on them.
        better = trial_fit >= fitness
        population[better] = trials[better]
        fitness[better] = trial_fit[better]
        sequences = [t if b else s
                     for s, t, b in zip(sequences, trial_seqs, better)]

        gen_best = int(np.argmax(fitness))
        if fitness[gen_best] > best_fit:
            best_fit = float(fitness[gen_best])
            best_seq = sequences[gen_best]
            stale = 0
        else:
            stale += 1

        row = iteration_row(step, fitness, sequences, watch.lap())
        history.append(row)
        if verbose:
            _report(step, row, n, f_now)

        if patience is not None and stale >= patience:
            if verbose:
                print(f"  stopped: {stale} generations without improvement")
            break

    population_frame = _final_frame(objective, sequences, fitness)
    return OptimizationResult(
        algorithm="de",
        best_sequence=best_seq,
        best_fitness=best_fit,
        population=population_frame,
        history=pd.DataFrame(history),
        evaluations=objective.evaluations,
        cache_hits=objective.cache_hits,
        seconds=watch.total,
    )


def _build_trials(
    population: np.ndarray,
    fitness: np.ndarray,
    strategy: str,
    F: float,
    CR: float,
    rng: np.random.Generator,
    n: int,
    length: int,
    n_aa: int,
) -> np.ndarray:
    """Return one trial vector per population member."""
    best_idx = int(np.argmax(fitness))
    trials = np.empty_like(population)

    for i in range(n):
        # Distinct from i and from each other, as DE requires: reusing an
        # index would zero the difference term for that pair.
        pool = [j for j in range(n) if j != i]
        picks = rng.choice(pool, size=min(3, len(pool)), replace=False)
        r1, r2 = picks[0], picks[1]
        r3 = picks[2] if len(picks) > 2 else picks[0]

        if strategy == "rand/1/bin":
            mutant = population[r3] + F * (population[r1] - population[r2])
        elif strategy == "best/1/bin":
            mutant = population[best_idx] + F * (population[r1] - population[r2])
        else:  # current-to-best/1/bin
            mutant = (
                population[i]
                + F * (population[best_idx] - population[i])
                + F * (population[r1] - population[r2])
            )

        np.clip(mutant, 0.0, 1.0, out=mutant)

        # Binomial crossover over positions, not over individual residue
        # weights: a position's 20 weights are one categorical choice, and
        # mixing them component-wise would blend two residues into a third
        # the parents never carried.
        take = rng.random(length) < CR
        take[rng.integers(length)] = True       # at least one from the mutant
        trial = np.where(take[:, None], mutant, population[i])
        trials[i] = trial

    return trials


def _report(step: int, row: dict, n: int, f_now: float | None = None) -> None:
    tail = f" F={f_now:.2f}" if f_now is not None else ""
    print(
        f"  gen{step:<3} best={row['best']:.4f} mean={row['mean']:.4f} "
        f"unique={row['unique']:>4}/{n}{tail}"
    )


def _final_frame(
    objective: Objective,
    sequences: list[str],
    fitness: np.ndarray,
) -> pd.DataFrame:
    """Return the final population as a scored frame."""
    frame = objective.last_frame
    if frame is not None and set(sequences) <= set(frame["seq_aa"]):
        out = frame[frame["seq_aa"].isin(sequences)].copy()
        return out.sort_values("mean_geometric", ascending=False).reset_index(
            drop=True
        )
    return pd.DataFrame({
        "seq_name": [f"de_{i:05d}" for i in range(len(sequences))],
        "seq_aa": sequences,
        "mean_geometric": fitness,
    }).sort_values("mean_geometric", ascending=False).reset_index(drop=True)
