"""
pega.engine
===========
The optimisers that drive PEGA's peptide design, over one shared
representation and one shared evaluator.

Three algorithms
----------------
``run_ga``
    Generational genetic algorithm over sequence strings, using the
    existing selection, crossover and mutation operators. The only one
    that can change peptide length during a run.
``run_pso``
    Particle swarm. Carries a velocity, so improvement has direction.
``run_de``
    Differential evolution. Takes its step size from the spread of the
    population itself, so it needs no mutation-rate schedule.

All three take the same two arguments — a starting list of peptides and
an :class:`~pega.engine.base.Objective` — and return the same
:class:`~pega.engine.base.OptimizationResult`, so swapping one for
another is a one-word change.

    from pega.engine import Objective, run_de
    from pega.population import generate_random

    objective = Objective(fitness="ensemble_AMP_class_score")
    result = run_de(generate_random(32, length=20), objective, iterations=15)
    print(result.best_sequence, result.best_fitness)

What they share
---------------
:mod:`pega.engine.base` holds the parts that are not specific to any one
algorithm: the peptide ↔ weight-matrix mapping PSO and DE need, the
batching-and-caching objective all three call, the per-iteration history,
and the result object. Read its docstring before changing the
representation — the choice of an ``L × 20`` matrix over a vector of
residue indices is deliberate and load-bearing.
"""

from pega.engine.base import (
    ALPHABET,
    Objective,
    OptimizationResult,
    decode,
    encode,
)
from pega.engine.de import STRATEGIES as DE_STRATEGIES
from pega.engine.de import run_de
from pega.engine.ga import run_ga
from pega.engine.pso import run_pso

__all__ = [
    "ALPHABET",
    "DE_STRATEGIES",
    "Objective",
    "OptimizationResult",
    "decode",
    "encode",
    "run_de",
    "run_ga",
    "run_pso",
]
