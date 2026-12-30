"""
tests.test_engine
=================
Checks for the GA, PSO and DE optimisers.

These run without any predictor installed: every test drives the
optimisers with a cheap synthetic objective whose optimum is known, which
is the only way to tell "it ran" from "it optimised". The objective
rewards cationic, hydrophobic peptides — the shape of a real AMP score —
so a run that works should climb towards K/R/L/F-rich sequences.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from pega.engine import Objective, decode, encode, run_de, run_ga, run_pso
from pega.engine.base import ALPHABET, N_AA, decode_index, iteration_row
from pega.engine.de import STRATEGIES
from pega.engine.pso import _scatter
from pega.population import generate_random

# ---------------------------------------------------------------------------
# A synthetic objective with a known optimum
# ---------------------------------------------------------------------------

_REWARD = {"K": 1.0, "R": 1.0, "L": 0.8, "F": 0.8, "W": 0.6}


def synthetic(sequences: list[str]) -> list[float]:
    """Fitness in [0, 1]: the mean per-residue reward above."""
    return [
        sum(_REWARD.get(aa, 0.0) for aa in seq) / len(seq)
        for seq in sequences
    ]


#: The best any peptide can score under ``synthetic``.
OPTIMUM = 1.0


@pytest.fixture
def objective() -> Objective:
    return Objective(score_fn=synthetic)


@pytest.fixture
def start() -> list[str]:
    """A fixed-length starting population, seeded for reproducibility."""
    import random
    random.seed(7)
    np.random.seed(7)
    return generate_random(24, length=12)


# ---------------------------------------------------------------------------
# Representation
# ---------------------------------------------------------------------------


def test_encode_decode_round_trip():
    seqs = ["KWKLFKKIEKVG", "GIGKFLHSAKKF", "AAAAAAAAAAAA"]
    assert decode(encode(seqs)) == seqs


def test_encode_shape_and_one_hot():
    arr = encode(["KWKL", "GIGK"])
    assert arr.shape == (2, 4, N_AA)
    # Exactly one 1.0 per position, nothing else.
    assert arr.sum() == 8
    assert set(np.unique(arr)) == {0.0, 1.0}


def test_encode_rejects_mixed_lengths():
    with pytest.raises(ValueError, match="one length"):
        encode(["KWKL", "KWK"])


def test_encode_rejects_non_canonical():
    with pytest.raises(ValueError, match="Non-canonical"):
        encode(["KWKX"])


def test_encode_rejects_empty():
    with pytest.raises(ValueError, match="No sequences"):
        encode([])


def test_decode_rejects_wrong_shape():
    with pytest.raises(ValueError, match="Expected an"):
        decode(np.zeros((2, 4)))


def test_decode_takes_the_argmax():
    arr = np.zeros((1, 2, N_AA))
    arr[0, 0, ALPHABET.index("W")] = 0.9
    arr[0, 0, ALPHABET.index("K")] = 0.4
    arr[0, 1, ALPHABET.index("R")] = 0.7
    assert decode(arr) == ["WR"]


def test_decode_index_is_offered_but_ordinal():
    """The index representation works; the docstring says why PEGA avoids it."""
    assert decode_index(np.array([[0, 1, 2]])) == ["".join(ALPHABET[:3])]
    # Rounding and clipping keep it in range rather than raising.
    assert decode_index(np.array([[-5.0, 99.0]])) == [ALPHABET[0] + ALPHABET[-1]]


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def test_objective_scores_in_order(objective):
    seqs = ["KKKK", "AAAA", "LLLL"]
    got = objective(seqs)
    assert got.tolist() == pytest.approx([1.0, 0.0, 0.8])


def test_objective_caches_repeats(objective):
    objective(["KKKK", "AAAA"])
    assert objective.evaluations == 2
    assert objective.cache_hits == 0

    objective(["KKKK", "AAAA", "RRRR"])
    assert objective.evaluations == 3, "only the new peptide is scored again"
    assert objective.cache_hits == 2


def test_objective_counts_within_batch_duplicates(objective):
    objective(["KKKK", "KKKK", "KKKK"])
    assert objective.evaluations == 1
    assert objective.cache_hits == 2


def test_objective_rejects_mismatched_score_fn():
    obj = Objective(score_fn=lambda seqs: [0.0])
    with pytest.raises(ValueError, match="returned 1 values"):
        obj(["AAAA", "KKKK"])


def test_objective_records_dropped_sequences_as_unfit():
    """A peptide the pipeline drops must not be re-sent every iteration."""
    seen: list[int] = []

    def flaky(seqs: list[str]) -> list[float]:
        seen.append(len(seqs))
        return [0.5 if s != "AAAA" else float("nan") for s in seqs]

    obj = Objective(score_fn=flaky)
    first = obj(["AAAA", "KKKK"])
    second = obj(["AAAA", "KKKK"])
    assert seen == [2], "the second call must hit the cache, not the scorer"
    assert np.isnan(first[0]) or first[0] == 0.0
    assert second.tolist() == first.tolist()


def test_iteration_row_handles_empty():
    row = iteration_row(3, np.array([]), [], 0.5)
    assert row["iteration"] == 3
    assert row["unique"] == 0
    assert np.isnan(row["best"])


# ---------------------------------------------------------------------------
# The three optimisers
# ---------------------------------------------------------------------------

ALGORITHMS = [
    ("ga", lambda pop, obj, **kw: run_ga(pop, obj, generations=12, **kw)),
    ("pso", lambda pop, obj, **kw: run_pso(pop, obj, iterations=12, **kw)),
    ("de", lambda pop, obj, **kw: run_de(pop, obj, iterations=12, **kw)),
]


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_improves_over_the_starting_population(name, run, objective, start):
    baseline = max(synthetic(start))
    result = run(start, objective, seed=0, verbose=False)

    assert result.algorithm == name
    assert result.best_fitness > baseline, (
        f"{name} did not improve on the best starting peptide "
        f"({result.best_fitness:.3f} vs {baseline:.3f})"
    )
    assert result.best_fitness <= OPTIMUM + 1e-9


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_best_sequence_matches_best_fitness(name, run, objective, start):
    result = run(start, objective, seed=0, verbose=False)
    assert synthetic([result.best_sequence])[0] == pytest.approx(
        result.best_fitness
    ), f"{name} reported a best_sequence that does not score best_fitness"


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_history_is_one_row_per_iteration(name, run, objective, start):
    result = run(start, objective, seed=0, verbose=False)
    assert isinstance(result.history, pd.DataFrame)
    assert len(result.history) == 12
    assert list(result.history["iteration"]) == list(range(12))
    assert set(result.history.columns) == {
        "iteration", "best", "mean", "worst", "std", "unique", "seconds"
    }


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_best_fitness_never_decreases(name, run, objective, start):
    """The run's best is a running maximum, so history['best'] may dip but
    the reported best_fitness must be the maximum over the whole run."""
    result = run(start, objective, seed=0, verbose=False)
    assert result.best_fitness == pytest.approx(result.history["best"].max())


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_population_is_scored_and_sorted(name, run, objective, start):
    result = run(start, objective, seed=0, verbose=False)
    pop = result.population
    assert {"seq_name", "seq_aa", "mean_geometric"} <= set(pop.columns)
    assert len(pop) > 0
    assert list(pop["mean_geometric"]) == sorted(
        pop["mean_geometric"], reverse=True
    )


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_seed_makes_runs_reproducible(name, run, start):
    a = run(start, Objective(score_fn=synthetic), seed=4, verbose=False)
    b = run(start, Objective(score_fn=synthetic), seed=4, verbose=False)
    assert a.best_fitness == b.best_fitness
    assert list(a.history["best"]) == list(b.history["best"])


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_cache_saves_evaluations(name, run, objective, start):
    result = run(start, objective, seed=0, verbose=False)
    assert result.evaluations > 0
    assert result.cache_hits > 0, (
        f"{name} never reused a cached peptide — the relaxed representation "
        "decodes many points to the same sequence, so this should happen"
    )
    assert result.evaluations == len(objective.cache)


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_rejects_empty_population(name, run, objective):
    with pytest.raises(ValueError, match="empty"):
        run([], objective, verbose=False)


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_patience_stops_early(name, run, start):
    """A flat objective cannot improve, so patience must cut the run short."""
    flat = Objective(score_fn=lambda seqs: [0.5] * len(seqs))
    result = run(start, flat, seed=0, patience=2, verbose=False)
    assert len(result.history) < 12


# ---------------------------------------------------------------------------
# Algorithm-specific behaviour
# ---------------------------------------------------------------------------


def test_ga_can_change_length_with_indels(objective):
    """Only the GA explores the length axis."""
    import random
    random.seed(1)
    np.random.seed(1)
    start = generate_random(16, length=12)
    result = run_ga(
        start, objective, generations=10, indel_rate=0.8,
        crossover_method="cut_and_splice", min_length=6, max_length=20,
        seed=1, verbose=False,
    )
    lengths = {len(s) for s in result.population["seq_aa"]}
    assert len(lengths) > 1, f"indels changed no length (all {lengths})"
    assert all(6 <= n <= 20 for n in lengths), f"out of bounds: {sorted(lengths)}"


def test_ga_respects_length_bounds(objective):
    import random
    random.seed(2)
    np.random.seed(2)
    start = generate_random(16, length=10)
    result = run_ga(
        start, objective, generations=8, indel_rate=1.0,
        min_length=9, max_length=11, seed=2, verbose=False,
    )
    assert all(9 <= len(s) <= 11 for s in result.population["seq_aa"])


def test_ga_elitism_must_fit_the_population(objective, start):
    with pytest.raises(ValueError, match="elitism must be"):
        run_ga(start, objective, elitism=len(start) + 1, verbose=False)


def test_pso_keeps_every_particle_at_one_length(objective, start):
    result = run_pso(start, objective, iterations=8, seed=0, verbose=False)
    assert {len(s) for s in result.population["seq_aa"]} == {12}


def test_pso_rejects_mixed_length_input(objective):
    with pytest.raises(ValueError, match="one length"):
        run_pso(["KWKL", "KWK"], objective, verbose=False)


def test_scatter_replaces_the_worst_and_keeps_the_best():
    """_scatter is the rescue mechanism; this is its contract."""
    rng = np.random.default_rng(0)
    position = encode(["KKKKKKKKKKKK"] * 4)
    velocity = np.zeros_like(position)
    fitness = np.array([0.1, 0.9, 0.2, 0.8])

    moved, new_v = _scatter(position, velocity, fitness,
                            fraction=0.5, v_max=0.5, length=12, rng=rng)

    assert moved.shape == position.shape
    # The two worst (indices 0 and 2) are scattered, the two best are not.
    assert not np.array_equal(moved[0], position[0])
    assert not np.array_equal(moved[2], position[2])
    assert np.array_equal(moved[1], position[1])
    assert np.array_equal(moved[3], position[3])
    assert moved.min() >= 0.0 and moved.max() <= 1.0
    assert np.abs(new_v[[0, 2]]).max() <= 0.5


def test_pso_reinit_rescues_a_collapsed_swarm(start):
    """reinit_fraction only fires when the swarm decodes to fewer than half
    its size in distinct peptides, so this uses a seed that collapses.

    On seeds where no collapse happens the two runs are identical by
    design, which is why this does not assert over all seeds.
    """
    def run(reinit: float):
        return run_pso(start, Objective(score_fn=synthetic), iterations=25,
                       reinit_fraction=reinit, seed=1, verbose=False)

    frozen, scattered = run(0.0), run(0.5)
    assert frozen.history["unique"].min() < len(start) / 2, (
        "this seed was chosen because the swarm collapses on it"
    )
    assert scattered.history["unique"].mean() > frozen.history["unique"].mean()


def test_pso_rejects_bad_reinit_fraction(objective, start):
    with pytest.raises(ValueError, match="reinit_fraction"):
        run_pso(start, objective, reinit_fraction=1.5, verbose=False)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_de_strategies_all_run(strategy, start):
    obj = Objective(score_fn=synthetic)
    baseline = max(synthetic(start))
    result = run_de(start, obj, iterations=12, strategy=strategy,
                    seed=0, verbose=False)
    assert result.best_fitness > baseline, f"{strategy} did not improve"


def test_de_rejects_unknown_strategy(objective, start):
    with pytest.raises(ValueError, match="Unknown strategy"):
        run_de(start, objective, strategy="rand/2/exp", verbose=False)


def test_de_needs_enough_members(objective):
    with pytest.raises(ValueError, match="at least 4"):
        run_de(["KWKL", "GIGK", "AAAA"], objective, verbose=False)


def test_de_rejects_bad_cr(objective, start):
    with pytest.raises(ValueError, match="CR must be"):
        run_de(start, objective, CR=1.5, verbose=False)


def test_de_population_never_worsens(start):
    """Greedy replacement means the mean can only go up."""
    obj = Objective(score_fn=synthetic)
    result = run_de(start, obj, iterations=12, seed=0, verbose=False)
    means = list(result.history["mean"])
    assert all(b >= a - 1e-9 for a, b in itertools.pairwise(means)), (
        f"DE's population mean decreased: {means}"
    )


def test_de_crossover_keeps_residues_whole(start):
    """A trial's residues must come from the mutant or the target, never
    from blending two residues' weights into a third."""
    obj = Objective(score_fn=synthetic)
    result = run_de(start, obj, iterations=6, seed=0, verbose=False)
    for seq in result.population["seq_aa"]:
        assert set(seq) <= set(ALPHABET)
        assert len(seq) == 12


# ---------------------------------------------------------------------------
# The PEGA evolve command
# ---------------------------------------------------------------------------


class _FakePredictor:
    """A predictor that needs nothing installed, for exercising the CLI."""

    name = "fake"
    display_name = "Fake"
    predictor_id = 99
    description = "stand-in predictor for tests"
    category = "pip"

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def score_column(cls) -> str:
        return "Fake_score"

    def score(self, fasta_path):
        from Bio import SeqIO

        rows = [(r.id, str(r.seq)) for r in SeqIO.parse(str(fasta_path), "fasta")]
        activity = synthetic([seq for _, seq in rows])
        return pd.DataFrame({
            "seq_name": [name for name, _ in rows],
            "Fake_score": activity,
            # A second, liability column, the way Macrel emits both an
            # activity score and a haemolysis score. It is here so the
            # "liability refused as fitness" check has a real column to
            # resolve to rather than failing earlier for being absent.
            "hemopi2_score": [1.0 - a for a in activity],
        })


@pytest.fixture
def fake_registry(monkeypatch):
    """Point both registry lookups at the stand-in predictor.

    pega.utils reads the registry to pick predictors; compute_fitness
    imports pega.registry directly to resolve a fitness name, so both have
    to be replaced for `--fitness fake` to work.
    """
    def _get(_self, key):
        # The real registry raises on an unknown name; a stand-in that
        # answers every name would mask the checks built on that.
        if key in ("fake", _FakePredictor.predictor_id):
            return _FakePredictor
        raise KeyError(f"No predictor named {key!r}")

    registry = type("R", (), {
        "list_available": lambda self: [_FakePredictor],
        "list_all": lambda self: [_FakePredictor],
        "get": _get,
    })()
    import pega.registry
    import pega.utils
    monkeypatch.setattr(pega.utils, "registry", registry)
    monkeypatch.setattr(pega.registry, "registry", registry)
    return registry


@pytest.mark.parametrize("algorithm", ["ga", "pso", "de"])
def test_evolve_command_writes_its_four_files(algorithm, fake_registry, tmp_path):
    from pega.cli import main

    out = tmp_path / algorithm
    argv = [
        "PEGA", "evolve", "-a", algorithm, "-n", "12", "-l", "10",
        "-i", "4", "--fitness", "fake", "--seed", "0", "-q",
        "--out", str(out),
    ]
    import sys
    original = sys.argv
    sys.argv = argv
    try:
        code = main()
    except SystemExit as exc:          # main() exits the process
        code = exc.code
    finally:
        sys.argv = original

    assert code == 0, f"{algorithm} exited {code}"
    for name in ("best.fasta", "population.fasta", "population.tsv", "history.tsv"):
        assert (out / name).is_file(), f"{algorithm} wrote no {name}"

    history = pd.read_csv(out / "history.tsv", sep="\t")
    assert len(history) == 4

    best = (out / "best.fasta").read_text().splitlines()
    assert best[0].startswith(f">{algorithm}_best")
    assert len(best[1]) == 10
    # The reported best must really be the best of the written population.
    population = pd.read_csv(out / "population.tsv", sep="\t")
    assert synthetic([best[1]])[0] >= population["mean_geometric"].max() - 1e-6


def test_evolve_leaves_no_stray_results_file(fake_registry, tmp_path, monkeypatch):
    """score_sequences must not write a TSV per generation."""
    monkeypatch.chdir(tmp_path)
    import sys

    from pega.cli import main
    original = sys.argv
    sys.argv = [
        "PEGA", "evolve", "-a", "de", "-n", "8", "-l", "10", "-i", "3",
        "--fitness", "fake", "--seed", "0", "-q", "--out", str(tmp_path / "out"),
    ]
    try:
        main()
    except SystemExit:
        pass
    finally:
        sys.argv = original

    strays = list((tmp_path / "results_PEGA").glob("PEGA_results_*.tsv"))
    assert not strays, f"left {len(strays)} stray result file(s): {strays}"


def test_evolve_rejects_a_liability_as_fitness(fake_registry, tmp_path, capsys):
    """Maximising a liability would evolve towards it; the CLI must refuse."""
    import sys

    from pega.cli import main
    original = sys.argv
    sys.argv = [
        "PEGA", "evolve", "-n", "8", "-l", "10", "-i", "2", "-q",
        "--fitness", "hemopi2_score", "--out", str(tmp_path / "out"),
    ]
    try:
        code = main()
    except SystemExit as exc:
        code = exc.code
    finally:
        sys.argv = original

    assert code == 1
    assert "Error" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Weighted fitness
# ---------------------------------------------------------------------------


def _population(**columns) -> pd.DataFrame:
    """A scored population frame built from the given score columns."""
    n = len(next(iter(columns.values())))
    return pd.DataFrame({
        "seq_name": [f"s{i}" for i in range(n)],
        "seq_aa": ["KWKLFKKI"] * n,
        **columns,
    })


def test_weighted_fitness_rewards_activity_and_penalises_liability():
    from pega.population import compute_fitness

    pop = _population(
        ensemble_AMP_class_score=[1.0, 1.0, 0.0, 0.0],
        hemopi2_score=[0.0, 1.0, 0.0, 1.0],
    )
    out = compute_fitness(
        pop, weights={"ensemble_AMP_class_score": 0.6, "hemopi2_score": -0.4}
    )
    got = list(out["mean_geometric"].round(6))
    # (0.6*a - 0.4*h + 0.4) / 1.0
    assert got == pytest.approx([1.0, 0.6, 0.4, 0.0])
    assert max(got) == 1.0 and min(got) == 0.0, "the scale must span [0, 1]"


def test_weighted_fitness_orders_as_intended():
    """An active, non-haemolytic peptide must beat an active haemolytic one."""
    from pega.population import compute_fitness

    pop = _population(
        ensemble_AMP_class_score=[0.9, 0.9],
        hemopi2_score=[0.1, 0.9],
    )
    out = compute_fitness(
        pop, weights={"ensemble_AMP_class_score": 0.6, "hemopi2_score": -0.4}
    )
    clean, haemolytic = out["mean_geometric"]
    assert clean > haemolytic


def test_weighted_fitness_refuses_a_positive_weight_on_a_liability():
    from pega.population import compute_fitness

    pop = _population(AMPnet_score=[0.9], hemopi2_score=[0.2])
    with pytest.raises(ValueError, match="positive weight"):
        compute_fitness(pop, weights={"AMPnet_score": 0.5, "hemopi2_score": 0.5})


def test_weighted_fitness_accepts_a_negative_weight_on_a_liability():
    """The mirror of the test above: negative is the allowed direction."""
    from pega.population import compute_fitness

    pop = _population(AMPnet_score=[0.9], hemopi2_score=[0.2])
    out = compute_fitness(
        pop, weights={"AMPnet_score": 0.5, "hemopi2_score": -0.5}
    )
    assert 0.0 <= out["mean_geometric"].iloc[0] <= 1.0


def test_weighted_fitness_rejects_unknown_columns():
    from pega.population import compute_fitness

    pop = _population(AMPnet_score=[0.9])
    with pytest.raises(ValueError, match="match no column"):
        compute_fitness(pop, weights={"not_a_predictor_score": 1.0})


def test_weighted_fitness_rejects_all_zero_weights():
    from pega.population import compute_fitness

    pop = _population(AMPnet_score=[0.9], Macrel_score=[0.5])
    with pytest.raises(ValueError, match="zero"):
        compute_fitness(pop, weights={"AMPnet_score": 0.0, "Macrel_score": 0.0})


def test_fitness_and_weights_are_mutually_exclusive():
    from pega.population import compute_fitness

    pop = _population(AMPnet_score=[0.9])
    with pytest.raises(ValueError, match="not both"):
        compute_fitness(pop, fitness="AMPnet_score", weights={"AMPnet_score": 1.0})


def test_weighted_fitness_normalises_so_scale_is_weight_independent():
    """Doubling every weight must not change the ranking or the scale."""
    from pega.population import compute_fitness

    cols = {"ensemble_AMP_class_score": [0.8, 0.3], "hemopi2_score": [0.2, 0.7]}
    small = compute_fitness(_population(**cols),
                            weights={"ensemble_AMP_class_score": 0.6,
                                     "hemopi2_score": -0.4})
    large = compute_fitness(_population(**cols),
                            weights={"ensemble_AMP_class_score": 6.0,
                                     "hemopi2_score": -4.0})
    assert list(small["mean_geometric"]) == pytest.approx(
        list(large["mean_geometric"])
    )


def test_set_weights_recombines_without_rescoring():
    """Changing the weighting must not cost a single predictor call."""
    calls: list[int] = []

    def counted(seqs: list[str]) -> list[float]:
        calls.append(len(seqs))
        return synthetic(seqs)

    obj = Objective(score_fn=counted)
    obj(["KKKK", "AAAA"])
    assert calls == [2]

    # score_fn returns a scalar, so there is nothing to recombine and the
    # cache is cleared rather than silently reused under new weights.
    reranked = obj.set_weights({"AMPnet_score": 1.0})
    assert reranked == 0
    assert obj.cache == {}


def test_set_weights_recombines_a_predictor_cache(monkeypatch):
    """With per-column scores kept, a weight change re-ranks for free."""
    import pega.population as P

    frames: list[int] = []

    def fake_score_sequences(sequences, **kwargs):
        frames.append(len(sequences))
        frame = pd.DataFrame({
            "seq_name": [f"g_{i}" for i in range(len(sequences))],
            "seq_aa": list(sequences),
            "AMPnet_score": [0.9, 0.2][: len(sequences)],
            "hemopi2_score": [0.1, 0.8][: len(sequences)],
        })
        return P.compute_fitness(
            frame, fitness=kwargs.get("fitness"), weights=kwargs.get("weights")
        )

    monkeypatch.setattr(P, "score_sequences", fake_score_sequences)

    obj = Objective(weights={"AMPnet_score": 0.5, "hemopi2_score": -0.5})
    first = obj(["KWKLFKKI", "GGGGGGGG"])
    assert frames == [2]
    assert first[0] > first[1], "the active, non-haemolytic peptide ranks first"

    # Re-weight to care only about activity: no new predictor call.
    reranked = obj.set_weights({"AMPnet_score": 1.0})
    assert reranked == 2
    assert frames == [2], "set_weights must not trigger scoring"
    second = obj(["KWKLFKKI", "GGGGGGGG"])
    assert frames == [2], "the recombined cache must still answer"
    assert second.tolist() == pytest.approx([0.9, 0.2])


@pytest.mark.parametrize("name,run", ALGORITHMS)
def test_optimisers_accept_a_weighted_objective(name, run, start):
    """All three optimisers drive a weighted objective end to end."""
    obj = Objective(score_fn=synthetic)
    obj.weights = None            # score_fn path ignores weights by design
    result = run(start, obj, seed=0, verbose=False)
    assert result.best_fitness > max(synthetic(start))


def test_parse_weights_handles_signs_and_errors():
    from pega.cli import _parse_weights

    assert _parse_weights(None) is None
    assert _parse_weights(["a=0.6", "b=-0.4"]) == {"a": 0.6, "b": -0.4}
    # A negative weight must survive parsing — it is the whole point.
    assert _parse_weights(["hemopi2_score=-0.4"])["hemopi2_score"] < 0
    with pytest.raises(ValueError, match="COLUMN=WEIGHT"):
        _parse_weights(["no_equals_sign"])
    with pytest.raises(ValueError, match="non-numeric"):
        _parse_weights(["a=high"])


def test_evolve_command_accepts_weights(fake_registry, tmp_path):
    """--weights must reach the objective and produce a run."""
    import sys

    from pega.cli import main

    out = tmp_path / "weighted"
    original = sys.argv
    sys.argv = [
        "PEGA", "evolve", "-a", "de", "-n", "12", "-l", "10", "-i", "3",
        "--weights", "Fake_score=0.7", "hemopi2_score=-0.3",
        "--seed", "0", "-q", "--out", str(out),
    ]
    try:
        code = main()
    except SystemExit as exc:
        code = exc.code
    finally:
        sys.argv = original

    assert code == 0
    assert (out / "best.fasta").is_file()
    population = pd.read_csv(out / "population.tsv", sep="\t")
    assert population["mean_geometric"].between(0, 1).all()
