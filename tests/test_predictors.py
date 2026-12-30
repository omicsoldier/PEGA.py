"""
tests.test_predictors
=====================
Checks for individual predictor modules that need no predictor installed.

The real tools live in conda environments CI does not build, so these
exercise the parts PEGA owns: registration, score-column naming, output
parsing, and the guards around a tool that returns something unexpected.
Whether the tool itself produces good numbers is not a question a test
can answer — that is verified by hand against the installed package and
recorded in each module's docstring.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from pega.cutoffs import LIABILITY_COLUMNS, activity_columns
from pega.predictors.ampidentifier import (
    MODELS,
    AMPidentifierPredictor,
    AMPidentifierSVMPredictor,
)
from pega.predictors.antibp3 import (
    AntiBP3GramNegativePredictor,
    AntiBP3GramPositivePredictor,
    AntiBP3GramVariablePredictor,
)
from pega.registry import registry

ANTIBP3 = [
    (AntiBP3GramPositivePredictor, "antibp3_gp", 17, "AntiBP3_GP_score", "1"),
    (AntiBP3GramNegativePredictor, "antibp3_gn", 18, "AntiBP3_GN_score", "2"),
    (AntiBP3GramVariablePredictor, "antibp3_gv", 19, "AntiBP3_GV_score", "3"),
]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,name,pid,column,source", ANTIBP3)
def test_antibp3_is_registered(cls, name, pid, column, source):
    assert cls.name == name
    assert cls.predictor_id == pid
    assert cls.score_column() == column
    assert cls._source == source
    assert registry.get(name) is cls
    assert registry.get(pid) is cls


def test_antibp3_classes_are_distinct():
    """Three Gram classes must not collapse onto one column or one -s value."""
    columns = {cls.score_column() for cls, *_ in ANTIBP3}
    sources = {cls._source for cls, *_ in ANTIBP3}
    assert len(columns) == 3, "each Gram class needs its own column"
    assert len(sources) == 3, "each Gram class needs its own -s value"


@pytest.mark.parametrize("cls,name,pid,column,source", ANTIBP3)
def test_antibp3_is_an_activity_score(cls, name, pid, column, source):
    """Antibacterial activity is not a liability — it must not be penalised."""
    assert column not in LIABILITY_COLUMNS
    frame = pd.DataFrame(columns=["seq_name", column])
    assert activity_columns(frame) == [column]


def test_antibp3_is_not_consumed_by_an_ensemble():
    """The validated ensembles were fitted without these columns."""
    from pega.ensemble import ENSEMBLES

    used = {c for cfg in ENSEMBLES.values() for c, _, _ in cfg["components"]}
    for cls, *_ in ANTIBP3:
        assert cls.score_column() not in used


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_antibp3(monkeypatch, tmp_path):
    """Stand in for the installed tool, writing the CSV it would write."""
    import pega.base

    rows = {
        "magainin2": 0.43,
        "cecropinB": 0.63,
        "polyG": 0.36,
    }

    def fake_run(cmd, desc, cwd=None, env=None):
        out = cmd[cmd.index("-o") + 1]
        pd.DataFrame({
            "Seq ID": list(rows),
            "Sequence": ["GIGK", "KWKL", "GGGG"],
            "ML Score": list(rows.values()),
            "Prediction": ["non-ABPs", "ABPs", "non-ABPs"],
        }).to_csv(out, index=False)

        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(fake_run),
    )
    return rows


@pytest.mark.parametrize("cls,name,pid,column,source", ANTIBP3)
def test_antibp3_parses_its_output(cls, name, pid, column, source,
                                   fake_antibp3, tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">magainin2\nGIGK\n>cecropinB\nKWKL\n>polyG\nGGGG\n")

    df = cls().score(fasta)

    assert list(df.columns) == ["seq_name", column]
    assert len(df) == 3
    assert dict(zip(df["seq_name"], df[column])) == pytest.approx(fake_antibp3)
    assert df[column].between(0, 1).all()
    # A string dtype, whichever pandas calls it — object in pandas 2,
    # StringDtype in pandas 3. What matters is that the merge on seq_name
    # in calculate_scores lines up with the other predictors' frames.
    assert pd.api.types.is_string_dtype(df["seq_name"])


def test_antibp3_passes_the_pure_ml_job(monkeypatch, tmp_path):
    """-j 1 selects pure ML; the BLAST and motif modes are deliberately unused."""
    import pega.base

    seen: dict[str, list[str]] = {}

    def capture(cmd, desc, cwd=None, env=None):
        seen["cmd"] = list(cmd)
        out = cmd[cmd.index("-o") + 1]
        pd.DataFrame({"Seq ID": ["a"], "Sequence": ["GIGK"],
                      "ML Score": [0.5], "Prediction": ["ABPs"]}).to_csv(
            out, index=False)

        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(capture),
    )
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    AntiBP3GramPositivePredictor().score(fasta)

    cmd = seen["cmd"]
    assert cmd[cmd.index("-j") + 1] == "1", "must use the pure-ML job"
    assert cmd[cmd.index("-d") + 1] == "2", "-d 2 keeps non-ABP rows"
    assert cmd[cmd.index("-s") + 1] == "1", "Gram-positive is -s 1"
    assert "-wd" in cmd, "a working directory must be given"


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def test_antibp3_reports_a_missing_output_file(monkeypatch, tmp_path):
    import pega.base

    def writes_nothing(cmd, desc, cwd=None, env=None):
        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(writes_nothing),
    )
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(FileNotFoundError, match="output not found"):
        AntiBP3GramPositivePredictor().score(fasta)


def test_antibp3_reports_a_nonzero_exit(monkeypatch, tmp_path):
    import pega.base

    def fails(cmd, desc, cwd=None, env=None):
        class Done:
            returncode = 2
            stderr = "boom"
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(fails),
    )
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(RuntimeError, match="tox_env"):
        AntiBP3GramPositivePredictor().score(fasta)


def test_antibp3_reports_an_unexpected_output_shape(monkeypatch, tmp_path):
    """A renamed column upstream must fail loudly, not silently drop scores."""
    import pega.base

    def wrong_columns(cmd, desc, cwd=None, env=None):
        out = cmd[cmd.index("-o") + 1]
        pd.DataFrame({"id": ["a"], "probability": [0.5]}).to_csv(out, index=False)

        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(wrong_columns),
    )
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(RuntimeError, match="missing"):
        AntiBP3GramPositivePredictor().score(fasta)


def test_antibp3_unavailable_without_conda(monkeypatch):
    """is_available() must not raise when conda is absent."""
    import pega.base

    AntiBP3GramPositivePredictor.is_available.cache_clear()
    monkeypatch.setattr(
        pega.base.BasePredictor, "_executable_on_path",
        staticmethod(lambda name: False),
    )
    try:
        assert AntiBP3GramPositivePredictor.is_available() is False
    finally:
        AntiBP3GramPositivePredictor.is_available.cache_clear()


# ---------------------------------------------------------------------------
# AMPidentifier
# ---------------------------------------------------------------------------

AMPIDENTIFIER = [
    (AMPidentifierPredictor, "ampidentifier", 20, "AMPidentifier_score", "voting"),
    (AMPidentifierSVMPredictor, "ampidentifier_svm", 21,
     "AMPidentifier_SVM_score", "svm"),
]


@pytest.mark.parametrize("cls,name,pid,column,model", AMPIDENTIFIER)
def test_ampidentifier_is_registered(cls, name, pid, column, model):
    assert cls.name == name
    assert cls.predictor_id == pid
    assert cls.score_column() == column
    assert cls._model == model
    assert registry.get(name) is cls
    assert registry.get(pid) is cls


@pytest.mark.parametrize("cls,name,pid,column,model", AMPIDENTIFIER)
def test_ampidentifier_model_is_one_the_tool_accepts(cls, name, pid, column, model):
    """A typo in _model would otherwise surface as a missing output file."""
    assert model in MODELS


@pytest.mark.parametrize("cls,name,pid,column,model", AMPIDENTIFIER)
def test_ampidentifier_is_an_activity_score(cls, name, pid, column, model):
    assert column not in LIABILITY_COLUMNS
    frame = pd.DataFrame(columns=["seq_name", column])
    assert activity_columns(frame) == [column]


def test_ampidentifier_models_table_is_complete():
    """All six -m values the CLI offers, each with its own cutoff."""
    assert set(MODELS) == {"rf", "svm", "gb", "xgb", "lgbm", "voting"}
    assert all(0.0 < t < 1.0 for t in MODELS.values())


@pytest.fixture
def fake_ampidentifier(monkeypatch):
    """Write the CSV AMPidentifier would write, named after the model."""
    import pega.base

    rows = {"magainin2": 0.9959, "insulinB": 0.0172, "polyG": 0.8728}

    def fake_run(cmd, desc, cwd=None, env=None):
        out_dir = cmd[cmd.index("-o") + 1]
        model = cmd[cmd.index("-m") + 1]
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame({
            "ID": list(rows),
            "sequence": ["GIGK", "FVNQ", "GGGG"],
            "probability_AMP": list(rows.values()),
            "prediction": [1, 0, 1],
            "label": ["AMP", "non-AMP", "AMP"],
        }).to_csv(os.path.join(out_dir, f"predictions_{model}.csv"), index=False)

        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(fake_run),
    )
    return rows


@pytest.mark.parametrize("cls,name,pid,column,model", AMPIDENTIFIER)
def test_ampidentifier_parses_its_output(cls, name, pid, column, model,
                                         fake_ampidentifier, tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">magainin2\nGIGK\n>insulinB\nFVNQ\n>polyG\nGGGG\n")

    df = cls().score(fasta)

    assert list(df.columns) == ["seq_name", column]
    assert dict(zip(df["seq_name"], df[column])) == pytest.approx(
        fake_ampidentifier
    )
    assert df[column].between(0, 1).all()
    assert pd.api.types.is_string_dtype(df["seq_name"])


def test_ampidentifier_reads_the_file_for_its_own_model(monkeypatch, tmp_path):
    """Each subclass must read predictions_<its model>.csv, not another's.

    The output filename carries the model name, so a subclass reading the
    wrong file would silently report another classifier's scores.
    """
    import pega.base

    def writes_only_voting(cmd, desc, cwd=None, env=None):
        out_dir = cmd[cmd.index("-o") + 1]
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame({"ID": ["a"], "probability_AMP": [0.5]}).to_csv(
            os.path.join(out_dir, "predictions_voting.csv"), index=False)

        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(writes_only_voting),
    )
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")

    # voting finds its file; svm must not fall back to voting's.
    assert len(AMPidentifierPredictor().score(fasta)) == 1
    with pytest.raises(FileNotFoundError, match="predictions_svm.csv"):
        AMPidentifierSVMPredictor().score(fasta)


def test_ampidentifier_reports_a_nonzero_exit(monkeypatch, tmp_path):
    import pega.base

    def fails(cmd, desc, cwd=None, env=None):
        class Done:
            returncode = 1
            stderr = "boom"
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(fails),
    )
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(RuntimeError, match="ampid_env"):
        AMPidentifierPredictor().score(fasta)
