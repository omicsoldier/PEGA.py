"""
pega.engine.base
================
The pieces every PEGA metaheuristic shares: how a peptide is represented
as numbers, how a batch of them is scored, and what a run returns.

Representation
--------------
The genetic algorithm works directly on strings, because its operators —
crossover, point substitution, indels — are defined on sequences. Particle
swarm optimisation and differential evolution are not: both are defined on
real vectors, and they move a candidate by *arithmetic* (a velocity, a
weighted difference of two others). So they need peptides as numbers, and
how that mapping is chosen decides whether the arithmetic means anything.

PEGA relaxes each peptide to an ``L × 20`` matrix of weights, one row per
position, one column per amino acid, and decodes a row by its argmax. The
obvious cheaper alternative — one integer per position, the residue's
index in the alphabet — is what :func:`decode_index` would do, and PEGA
does not use it: it makes the amino acids *ordinal*, so that moving a
position from index 8 to 14 walks K → L → M → N → P → Q → R, as though
those residues lay on a line. They do not. On the relaxed matrix each
residue is its own axis, which is what "categorical" means, and the
arithmetic stays meaningful: adding a velocity raises some residues'
weights at a position and lowers others'.

The cost is a fixed length. A relaxed population is a rectangular array,
so PSO and DE here explore sequence space at one length, while the GA can
change length through indels and ``cut_and_splice``. Run them at several
lengths to cover that axis.

Evaluation
----------
Scoring is the expensive step by orders of magnitude: a predictor pass
over a population costs seconds to minutes, every arithmetic step costs
microseconds. Two consequences shape :class:`Objective`:

* It scores a **whole population in one call**, never one peptide at a
  time, reusing :func:`pega.population.score_sequences`.
* It **caches by sequence**. Decoding by argmax is many-to-one, so a swarm
  drifting through a region keeps decoding to peptides it has already
  been scored on; without the cache those are paid for again. The cache
  is what makes the relaxed representation affordable.

References
----------
Kennedy, J. & Eberhart, R. (1995). Particle swarm optimization.
  Proc. IEEE Int. Conf. Neural Networks, 4, 1942-1948.
Storn, R. & Price, K. (1997). Differential evolution. Journal of Global
  Optimization, 11, 341-359.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from pega.operators.mutation import _CANONICAL

#: The 20 canonical amino acids, in the order the relaxed matrix's columns
#: follow. Taken from the mutation module so the two cannot drift apart.
ALPHABET: list[str] = list(_CANONICAL)
N_AA: int = len(ALPHABET)

_AA_INDEX: dict[str, int] = {aa: i for i, aa in enumerate(ALPHABET)}


# ---------------------------------------------------------------------------
# Representation
# ---------------------------------------------------------------------------


def encode(sequences: Sequence[str]) -> np.ndarray:
    """Relax peptides of equal length to an ``(n, L, 20)`` weight array.

    The residue actually present at a position gets weight 1.0 and every
    other residue 0.0, so ``decode(encode(seqs)) == list(seqs)``.

    Parameters
    ----------
    sequences : sequence of str
        Peptides, all of the same length, canonical residues only.

    Returns
    -------
    numpy.ndarray
        Float array of shape ``(len(sequences), L, 20)``.

    Raises
    ------
    ValueError
        If the peptides differ in length, the input is empty, or a
        residue is not canonical.
    """
    if not sequences:
        raise ValueError("No sequences to encode.")
    lengths = {len(s) for s in sequences}
    if len(lengths) != 1:
        raise ValueError(
            f"encode() needs peptides of one length, got {sorted(lengths)}. "
            "The relaxed representation is a rectangular array; run PSO or "
            "DE once per length, or use the GA, which handles indels."
        )

    length = lengths.pop()
    out = np.zeros((len(sequences), length, N_AA), dtype=float)
    for i, seq in enumerate(sequences):
        for j, aa in enumerate(seq):
            idx = _AA_INDEX.get(aa)
            if idx is None:
                raise ValueError(
                    f"Non-canonical residue {aa!r} in sequence {i} ({seq!r})."
                )
            out[i, j, idx] = 1.0
    return out


def decode(weights: np.ndarray) -> list[str]:
    """Read peptides back out of an ``(n, L, 20)`` weight array.

    Each position becomes the residue with the highest weight. Ties go to
    the lower-indexed residue, which is ``numpy.argmax``'s own rule; ties
    only arise from an all-equal row, which no live particle produces.

    Parameters
    ----------
    weights : numpy.ndarray
        Array of shape ``(n, L, 20)``.

    Returns
    -------
    list[str]
        One peptide per row.
    """
    if weights.ndim != 3 or weights.shape[2] != N_AA:
        raise ValueError(
            f"Expected an (n, L, {N_AA}) array, got shape {weights.shape}."
        )
    picks = weights.argmax(axis=2)
    return ["".join(ALPHABET[k] for k in row) for row in picks]


def decode_index(indices: np.ndarray) -> list[str]:
    """Read peptides out of an ``(n, L)`` array of alphabet indices.

    Provided for comparison and for callers who want the cheaper
    representation knowingly. PEGA's own optimisers do not use it — see
    the module docstring on why treating the alphabet as ordinal
    misrepresents the search space.
    """
    clipped = np.clip(np.rint(indices).astype(int), 0, N_AA - 1)
    return ["".join(ALPHABET[k] for k in row) for row in np.atleast_2d(clipped)]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class OptimizationResult:
    """What a metaheuristic run produces.

    Attributes
    ----------
    algorithm : str
        ``"ga"``, ``"pso"`` or ``"de"``.
    best_sequence : str
        Highest-scoring peptide seen at any point in the run, not merely
        the best of the final population.
    best_fitness : float
        Its fitness.
    population : pandas.DataFrame
        The final population, scored, as ``score_sequences`` returns it.
    history : pandas.DataFrame
        One row per iteration: ``iteration``, ``best``, ``mean``,
        ``worst``, ``std``, ``unique`` (distinct peptides in the
        population) and ``seconds``.
    evaluations : int
        Peptides actually sent to the predictors.
    cache_hits : int
        Peptides answered from the cache instead.
    seconds : float
        Wall-clock time for the whole run.
    """

    algorithm: str
    best_sequence: str
    best_fitness: float
    population: pd.DataFrame
    history: pd.DataFrame
    evaluations: int = 0
    cache_hits: int = 0
    seconds: float = 0.0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"<OptimizationResult {self.algorithm} "
            f"best={self.best_fitness:.4f} "
            f"seq={self.best_sequence} "
            f"evals={self.evaluations} (+{self.cache_hits} cached) "
            f"{self.seconds:.1f}s>"
        )

    def to_fasta(self, path: str | Path) -> Path:
        """Write the final population to a FASTA file."""
        from pega.population import to_fasta as _to_fasta

        return _to_fasta(self.population, path)


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


@dataclass
class Objective:
    """Scores batches of peptides, remembering what it has already scored.

    Call it with a list of peptides and it returns one fitness per
    peptide, in the same order. Peptides it has seen before cost nothing.

    Parameters
    ----------
    fitness : str or None
        Which score to maximise — a predictor name, its score column, or
        an ensemble column. ``None`` uses the geometric mean across every
        individual predictor, as the GA has always done. Liability
        columns are refused, since maximising one would evolve peptides
        *towards* haemolysis or toxicity.
    weights : dict[str, float] or None
        A weighted combination of columns instead of a single one, as
        :func:`pega.population.compute_fitness` defines it. Mutually
        exclusive with ``fitness``. A **negative** weight is how a
        liability belongs in a fitness function:
        ``{"ensemble_AMP_class_score": 0.6, "hemopi2_score": -0.4}``
        rewards activity and penalises haemolysis. Change it mid-run with
        :meth:`set_weights`, which costs no predictor calls.
    predictor_names, exclude_predictors : list[str] or None
        Passed through to the scoring pipeline.
    jobs : int
        Predictors to run concurrently per batch.
    score_fn : callable or None
        Replaces the predictor pipeline entirely: takes a list of
        peptides, returns one float per peptide. This is how a run is
        driven by a cheap surrogate, and how the test suite exercises the
        optimisers without a conda environment.
    """

    fitness: str | None = None
    weights: dict[str, float] | None = None
    predictor_names: list[str] | None = None
    exclude_predictors: list[str] | None = None
    jobs: int = 1
    score_fn: Callable[[list[str]], Sequence[float]] | None = None

    #: sequence -> fitness under the *current* fitness/weights, for every
    #: peptide scored so far.
    cache: dict[str, float] = field(default_factory=dict, repr=False)
    #: sequence -> every score column the predictors returned for it. Kept
    #: alongside the combined fitness so that changing the weights
    #: recombines what is already known instead of re-scoring it — which
    #: matters when one predictor pass costs minutes. Empty for a run
    #: driven by score_fn, which returns a scalar and nothing to recombine.
    raw: dict[str, dict[str, float]] = field(default_factory=dict, repr=False)
    evaluations: int = 0
    cache_hits: int = 0
    #: The most recent batch's full scored frame, kept so a run can return
    #: its final population with every predictor column, not just fitness.
    last_frame: pd.DataFrame | None = field(default=None, repr=False)

    def __call__(self, sequences: list[str], label: str = "G_0") -> np.ndarray:
        """Return fitness for each peptide in ``sequences``."""
        # dict.fromkeys keeps first-seen order while dropping repeats, so a
        # peptide appearing twice in one batch is scored once.
        unknown = [s for s in dict.fromkeys(sequences) if s not in self.cache]
        # Everything not sent to the predictors: cached from an earlier
        # iteration, or a duplicate of another peptide in this batch.
        self.cache_hits += len(sequences) - len(unknown)

        if unknown:
            scored = self._score(unknown, label)
            self.evaluations += len(unknown)
            for seq, value in scored.items():
                self.cache[seq] = value
            # Any peptide the pipeline dropped — a predictor failing on
            # that one row — would otherwise be re-sent on every later
            # iteration and never resolve. Record it as unfit instead.
            for seq in unknown:
                self.cache.setdefault(seq, 0.0)

        return np.array([self.cache[s] for s in sequences], dtype=float)

    def set_weights(self, weights: dict[str, float] | None) -> int:
        """Change the weighting and recombine what is already cached.

        Returns the number of peptides re-ranked without a predictor call.
        This is what makes a weight schedule affordable: the predictors
        are the expensive part and their output does not change when the
        weights do.

        Only peptides whose individual scores were kept can be
        recombined, so a run driven by ``score_fn`` — which returns one
        number and nothing to recombine — clears the cache instead and
        pays for the next batch again.
        """
        self.weights = weights
        self.fitness = None if weights else self.fitness
        if not self.raw:
            self.cache.clear()
            return 0
        self.cache = self._combine(self.raw)
        return len(self.cache)

    def _combine(self, raw: dict[str, dict[str, float]]) -> dict[str, float]:
        """Apply the current fitness/weights to per-column scores."""
        from pega.population import compute_fitness

        sequences = list(raw)
        frame = pd.DataFrame([raw[s] for s in sequences])
        frame["seq_aa"] = sequences
        combined = compute_fitness(
            frame, fitness=self.fitness, weights=self.weights
        )
        return {
            seq: float(value)
            for seq, value in zip(sequences, combined["mean_geometric"])
        }

    def _score(self, sequences: list[str], label: str) -> dict[str, float]:
        if self.score_fn is not None:
            values = list(self.score_fn(sequences))
            if len(values) != len(sequences):
                raise ValueError(
                    f"score_fn returned {len(values)} values for "
                    f"{len(sequences)} sequences."
                )
            # Non-finite values are dropped here and land on 0.0 below,
            # exactly as a peptide the predictor pipeline drops does. A NaN
            # left in place would survive into the optimisers, where every
            # comparison against it is False and argmax quietly picks index
            # 0 — a run that looks like it is working and is not.
            return {
                seq: float(v)
                for seq, v in zip(sequences, values)
                if np.isfinite(v)
            }

        from pega.population import score_sequences

        frame = score_sequences(
            sequences,
            generation_label=label,
            predictor_names=self.predictor_names,
            exclude_predictors=self.exclude_predictors,
            fitness=self.fitness,
            weights=self.weights,
            jobs=self.jobs,
        )
        self.last_frame = frame

        # Keep every score column, not just the combined fitness, so a
        # later set_weights() can recombine instead of re-scoring.
        score_cols = [c for c in frame.columns if c.endswith("_score")]
        for row in frame.itertuples():
            self.raw[str(row.seq_aa)] = {
                col: float(getattr(row, col))
                for col in score_cols
                if pd.notna(getattr(row, col, None))
            }

        return {
            str(row.seq_aa): float(row.mean_geometric)
            for row in frame.itertuples()
            if pd.notna(row.mean_geometric)
        }


# ---------------------------------------------------------------------------
# Loop scaffolding
# ---------------------------------------------------------------------------


def iteration_row(
    iteration: int,
    fitness: np.ndarray,
    sequences: list[str],
    seconds: float,
) -> dict[str, float]:
    """Build one row of an :class:`OptimizationResult` history table."""
    return {
        "iteration": iteration,
        "best": float(np.max(fitness)) if len(fitness) else float("nan"),
        "mean": float(np.mean(fitness)) if len(fitness) else float("nan"),
        "worst": float(np.min(fitness)) if len(fitness) else float("nan"),
        "std": float(np.std(fitness)) if len(fitness) else float("nan"),
        "unique": len(set(sequences)),
        "seconds": round(seconds, 3),
    }


def resolve_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Return a NumPy generator from a seed, a generator, or nothing."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


class Stopwatch:
    """Wall-clock timer for a run and its iterations."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self._mark = self.start

    def lap(self) -> float:
        """Seconds since the previous lap."""
        now = time.perf_counter()
        elapsed = now - self._mark
        self._mark = now
        return elapsed

    @property
    def total(self) -> float:
        """Seconds since the stopwatch was created."""
        return time.perf_counter() - self.start
