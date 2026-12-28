"""
pega.engine.pso
===============
Particle swarm optimisation over peptide sequence space.

Each particle is an ``L × 20`` weight matrix (see :mod:`pega.engine.base`
for why a matrix and not a vector of residue indices). The swarm moves by
the standard rule, unchanged from Kennedy & Eberhart:

    v ← w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)
    x ← x + v

and a particle's peptide is read off by taking the highest-weighted
residue at each position. Fitness belongs to the *peptide*, not to the
matrix, so a particle that drifts without changing its argmax keeps its
score and costs nothing — the cache in :class:`~pega.engine.base.Objective`
is what makes that free.

Defaults
--------
``w = 0.7298``, ``c1 = c2 = 1.49618`` are Clerc & Kennedy's constriction
values, the usual starting point for a swarm that neither explodes nor
stalls. ``w_final`` linearly decays inertia across the run, which trades
exploration early for refinement late (Shi & Eberhart, 1998); set it
equal to ``w`` to switch that off.

What PSO brings that the GA does not
------------------------------------
Direction. A GA recombines and mutates without any memory of which way
fitness was rising; a particle carries a velocity, so a run of improving
steps keeps going. Against that, a swarm collapses towards ``gbest``
sooner than a population does, so ``reinit_fraction`` scatters the worst
particles when the swarm's peptides stop being distinct.

References
----------
Kennedy, J. & Eberhart, R. (1995). Particle swarm optimization.
  Proc. IEEE Int. Conf. Neural Networks, 4, 1942-1948.
Shi, Y. & Eberhart, R. (1998). A modified particle swarm optimizer.
  IEEE ICEC, 69-73.
Clerc, M. & Kennedy, J. (2002). The particle swarm — explosion, stability
  and convergence. IEEE Trans. Evol. Comput., 6(1), 58-73.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pega.engine.base import (
    N_AA,
    Objective,
    OptimizationResult,
    Stopwatch,
    decode,
    encode,
    iteration_row,
    resolve_rng,
)


def run_pso(
    initial: list[str],
    objective: Objective,
    iterations: int = 20,
    w: float = 0.7298,
    w_final: float | None = None,
    c1: float = 1.49618,
    c2: float = 1.49618,
    v_max: float = 0.5,
    reinit_fraction: float = 0.0,
    patience: int | None = None,
    seed: int | np.random.Generator | None = None,
    verbose: bool = True,
) -> OptimizationResult:
    """Optimise peptides with a particle swarm.

    Parameters
    ----------
    initial : list[str]
        Starting peptides, **all of the same length** — the swarm is a
        rectangular array. Build them with
        :func:`pega.population.generate_random` or
        :func:`~pega.population.generate_from_seed`.
    objective : Objective
        The fitness to maximise, and the thing that scores batches.
    iterations : int
        Swarm updates to perform.
    w : float
        Inertia weight: how much of the previous velocity carries over.
    w_final : float or None
        Inertia at the last iteration, interpolated linearly from ``w``.
        ``None`` holds ``w`` constant.
    c1, c2 : float
        Pull towards the particle's own best and towards the swarm's best.
    v_max : float
        Velocity clamp per component. Weights live in [0, 1], so a
        velocity near 1 lets one step overwrite a position outright;
        0.5 keeps steps meaningful without making the swarm jump.
    reinit_fraction : float
        Fraction of the worst particles to scatter to fresh random
        positions whenever the swarm decodes to fewer distinct peptides
        than half its size. ``0.0`` disables it.
    patience : int or None
        Stop after this many iterations with no improvement in the best
        fitness.
    seed : int, numpy.random.Generator or None
        Seeds the swarm's own randomness, which is all of it: PSO draws
        no operator from ``random``, so a seed here makes the run
        reproducible given a deterministic objective.
    verbose : bool
        Print one line per iteration.

    Returns
    -------
    OptimizationResult
    """
    if not initial:
        raise ValueError("initial swarm is empty.")
    if not 0 <= reinit_fraction <= 1:
        raise ValueError(f"reinit_fraction must be in [0, 1], got {reinit_fraction}.")

    rng = resolve_rng(seed)
    watch = Stopwatch()

    position = encode(initial)                       # (n, L, 20)
    n_particles, length, _ = position.shape
    velocity = rng.uniform(-v_max, v_max, size=position.shape)

    sequences = decode(position)
    fitness = objective(sequences, label="P_0")

    p_best = position.copy()
    p_best_fit = fitness.copy()
    p_best_seq = list(sequences)

    g = int(np.argmax(fitness))
    g_best = position[g].copy()
    g_best_fit = float(fitness[g])
    g_best_seq = sequences[g]

    history = [iteration_row(0, fitness, sequences, watch.lap())]
    if verbose:
        _report(0, history[-1], n_particles)

    stale = 0
    for step in range(1, iterations):
        inertia = w if w_final is None else (
            w + (w_final - w) * step / max(1, iterations - 1)
        )

        # Fresh draws per particle *and* per component, as in the
        # canonical formulation — one scalar per particle would make every
        # position of a peptide move in lockstep.
        r1 = rng.random(position.shape)
        r2 = rng.random(position.shape)
        velocity = (
            inertia * velocity
            + c1 * r1 * (p_best - position)
            + c2 * r2 * (g_best - position)
        )
        np.clip(velocity, -v_max, v_max, out=velocity)
        position = np.clip(position + velocity, 0.0, 1.0)

        sequences = decode(position)
        fitness = objective(sequences, label=f"P_{step}")

        improved = fitness > p_best_fit
        p_best[improved] = position[improved]
        p_best_fit[improved] = fitness[improved]
        for i in np.flatnonzero(improved):
            p_best_seq[i] = sequences[i]

        g = int(np.argmax(fitness))
        if fitness[g] > g_best_fit:
            g_best = position[g].copy()
            g_best_fit = float(fitness[g])
            g_best_seq = sequences[g]
            stale = 0
        else:
            stale += 1

        row = iteration_row(step, fitness, sequences, watch.lap())
        history.append(row)
        if verbose:
            _report(step, row, n_particles)

        if reinit_fraction and row["unique"] < n_particles / 2:
            position, velocity = _scatter(
                position, velocity, fitness, reinit_fraction, v_max,
                length, rng,
            )

        if patience is not None and stale >= patience:
            if verbose:
                print(f"  stopped: {stale} iterations without improvement")
            break

    population = _final_frame(objective, p_best_seq, p_best_fit)
    return OptimizationResult(
        algorithm="pso",
        best_sequence=g_best_seq,
        best_fitness=g_best_fit,
        population=population,
        history=pd.DataFrame(history),
        evaluations=objective.evaluations,
        cache_hits=objective.cache_hits,
        seconds=watch.total,
    )


def _report(step: int, row: dict, n: int) -> None:
    print(
        f"  it{step:<3} best={row['best']:.4f} mean={row['mean']:.4f} "
        f"unique={row['unique']:>4}/{n}"
    )


def _scatter(
    position: np.ndarray,
    velocity: np.ndarray,
    fitness: np.ndarray,
    fraction: float,
    v_max: float,
    length: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Move the worst particles to fresh random positions.

    A swarm whose particles all decode to the same few peptides has
    stopped searching, and no amount of further iteration recovers on its
    own — every term of the velocity update is then near zero.
    """
    n_reset = max(1, int(len(fitness) * fraction))
    worst = np.argsort(fitness)[:n_reset]
    position = position.copy()
    velocity = velocity.copy()
    position[worst] = rng.random((n_reset, length, N_AA))
    velocity[worst] = rng.uniform(-v_max, v_max, size=(n_reset, length, N_AA))
    return position, velocity


def _final_frame(
    objective: Objective,
    sequences: list[str],
    fitness: np.ndarray,
) -> pd.DataFrame:
    """Return each particle's personal best as a scored frame."""
    frame = objective.last_frame
    if frame is not None and set(sequences) <= set(frame["seq_aa"]):
        out = frame[frame["seq_aa"].isin(sequences)].copy()
        return out.sort_values("mean_geometric", ascending=False).reset_index(
            drop=True
        )
    return pd.DataFrame({
        "seq_name": [f"pbest_{i:05d}" for i in range(len(sequences))],
        "seq_aa": sequences,
        "mean_geometric": fitness,
    }).sort_values("mean_geometric", ascending=False).reset_index(drop=True)
