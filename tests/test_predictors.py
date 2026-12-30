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

from pega.cutoffs import (
    LIABILITY_COLUMNS,
    activity_columns,
    compute_verdict,
    order_columns,
    potency_columns,
)
from pega.predictors.ampidentifier import (
    MODELS,
    AMPidentifierGBPredictor,
    AMPidentifierLGBMPredictor,
    AMPidentifierPredictor,
    AMPidentifierRFPredictor,
    AMPidentifierSVMPredictor,
    AMPidentifierXGBPredictor,
)
from pega.predictors.ania import DEFAULT_SPECIES, ANIAPredictor
from pega.predictors.antibp3 import (
    AntiBP3GramNegativePredictor,
    AntiBP3GramPositivePredictor,
    AntiBP3GramVariablePredictor,
)
from pega.predictors.iampcn import (
    DEFAULT_HEADS,
    HEAD_SET_VAR,
    LIABILITY_HEADS,
    IAMPCNPredictor,
    head_column,
    selected_heads,
)
from pega.registry import registry
from pega.runners.ania import RESOLUTION, SPECIES
from pega.runners.iampcn import HEADS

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
    (AMPidentifierRFPredictor, "ampidentifier_rf", 24,
     "AMPidentifier_RF_score", "rf"),
    (AMPidentifierGBPredictor, "ampidentifier_gb", 25,
     "AMPidentifier_GB_score", "gb"),
    (AMPidentifierXGBPredictor, "ampidentifier_xgb", 26,
     "AMPidentifier_XGB_score", "xgb"),
    (AMPidentifierLGBMPredictor, "ampidentifier_lgbm", 27,
     "AMPidentifier_LGBM_score", "lgbm"),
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


def test_ampidentifier_exposes_every_model_the_cli_offers():
    """All six are reachable; none is left behind an edit to _model.

    They are largely redundant, but the redundancy is diagnostic: on
    poly-Gly the RF says 0.678 and the SVM 0.696 while LightGBM says
    1.000, and that split is only visible if every column is there.
    """
    exposed = {cls._model for cls, *_ in AMPIDENTIFIER}
    assert exposed == set(MODELS)
    assert len({cls.predictor_id for cls, *_ in AMPIDENTIFIER}) == len(MODELS)
    assert len({cls.score_column() for cls, *_ in AMPIDENTIFIER}) == len(MODELS)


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


# ---------------------------------------------------------------------------
# iAMPCN
# ---------------------------------------------------------------------------


def test_iampcn_is_registered():
    assert IAMPCNPredictor.name == "iampcn"
    assert IAMPCNPredictor.predictor_id == 22
    assert registry.get("iampcn") is IAMPCNPredictor
    assert registry.get(22) is IAMPCNPredictor


def test_iampcn_exposes_all_22_heads():
    """The paper's 22 second-stage activities, none dropped in transcription."""
    assert len(HEADS) == 22
    for key, directory in HEADS.items():
        assert key.replace("-", "_") == key, f"{key} should use underscores"
        assert directory  # every key maps to a real directory name


def test_iampcn_runs_every_head_by_default():
    """All 22, none pruned on control peptides.

    Which heads earn their place is a question for a curated benchmark,
    so nothing here is dropped because of how it scored magainin 2 or
    poly-glycine. Pruning happens through PEGA_IAMPCN_HEADS once there
    are results to prune on.
    """
    assert set(DEFAULT_HEADS) == set(HEADS)
    assert len(DEFAULT_HEADS) == len(set(DEFAULT_HEADS)) == 22


def test_iampcn_column_case_follows_the_panel_convention():
    """Activity keeps the tool's case; a liability is lowercase.

    The panel splits on the column's role, not the tool — Macrel already
    spans both with Macrel_score beside hemolysis_macrel_score — so a
    liability head named iAMPCN_hemolytic_score would be the odd one out
    among hemopi2_score, toxinpred3_score and algpred2_score.
    """
    assert head_column("antifungal") == "iAMPCN_antifungal_score"
    assert head_column("hemolytic") == "iampcn_hemolytic_score"
    assert head_column("cytotoxic") == "iampcn_cytotoxic_score"
    assert head_column("anti_mammalian_cells") == (
        "iampcn_anti_mammalian_cells_score"
    )
    assert LIABILITY_HEADS <= set(HEADS)
    for head in HEADS:
        column = head_column(head)
        assert column.endswith("_score")
        assert (head in LIABILITY_HEADS) == column.startswith("iampcn_")


def test_iampcn_liability_heads_sit_with_the_other_liabilities():
    """They must be grouped with their endpoint, not appended at the end."""
    frame = pd.DataFrame(columns=[
        "seq_name", "iAMPCN_antifungal_score", "iampcn_hemolytic_score",
        "hemopi2_score", "iampcn_cytotoxic_score", "toxinpred3_score",
        "algpred2_score",
    ])
    order = order_columns(frame)
    # Haemolysis before toxicity before allergenicity, each new column
    # inside its own group rather than trailing after all of them.
    assert order.index("iampcn_hemolytic_score") > order.index("hemopi2_score")
    assert order.index("iampcn_hemolytic_score") < order.index("toxinpred3_score")
    assert order.index("iampcn_cytotoxic_score") > order.index("toxinpred3_score")
    assert order.index("iampcn_cytotoxic_score") < order.index("algpred2_score")


def test_iampcn_liability_heads_are_vetoes_not_activity():
    """If switched on, the liability-shaped heads must veto, not vouch.

    A column named "hemolytic" read as an activity score would invert its
    meaning: a high value would help a peptide pass.
    """
    for head in ("hemolytic", "cytotoxic", "anti_mammalian_cells"):
        column = head_column(head)
        assert column in LIABILITY_COLUMNS
        frame = pd.DataFrame(columns=["seq_name", column])
        assert activity_columns(frame) == []


def test_iampcn_default_heads_split_by_role():
    """Every default head is either an activity column or a veto.

    With all 22 running, three of them are liabilities. None may fall
    between the two: a head that is neither would be reported but never
    read.
    """
    for head in DEFAULT_HEADS:
        column = head_column(head)
        frame = pd.DataFrame(columns=["seq_name", column])
        if head in LIABILITY_HEADS:
            assert column in LIABILITY_COLUMNS
            assert activity_columns(frame) == []
        else:
            assert column not in LIABILITY_COLUMNS
            assert activity_columns(frame) == [column]


def test_iampcn_head_set_follows_the_environment(monkeypatch):
    monkeypatch.delenv(HEAD_SET_VAR, raising=False)
    assert selected_heads() == list(DEFAULT_HEADS)

    monkeypatch.setenv(HEAD_SET_VAR, "antifungal, antiviral")
    assert selected_heads() == ["antifungal", "antiviral"]
    assert IAMPCNPredictor.score_column() == "iAMPCN_antifungal_score"


@pytest.mark.parametrize("value,match", [
    ("antifungal,notahead", "notahead"),
    ("  ,  ", "names no heads"),
])
def test_iampcn_rejects_a_bad_head_set(monkeypatch, value, match):
    """A typo must raise, not silently drop the column that was asked for."""
    monkeypatch.setenv(HEAD_SET_VAR, value)
    with pytest.raises(ValueError, match=match):
        selected_heads()


def test_iampcn_reports_a_missing_checkout(monkeypatch, tmp_path):
    monkeypatch.setenv("PEGA_IAMPCN_DIR", str(tmp_path / "nowhere"))
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(RuntimeError, match="setup_environments.sh iampcn"):
        IAMPCNPredictor().score(fasta)


def test_iampcn_rejects_a_checkout_without_weights(monkeypatch, tmp_path):
    """Code but no checkpoints must not count as a usable clone.

    A shallow clone that ran out of disk leaves exactly this state, and it
    would otherwise only fail once a scoring run was already under way.
    """
    checkout = tmp_path / "iAMPCN"
    checkout.mkdir()
    (checkout / "model.py").write_text("# code but no weights\n")
    (checkout / "data_feature.py").write_text("\n")
    monkeypatch.setenv("PEGA_IAMPCN_DIR", str(checkout))

    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(RuntimeError, match="1.3 GB of weights"):
        IAMPCNPredictor().score(fasta)


@pytest.fixture
def fake_iampcn(monkeypatch, tmp_path):
    """A checkout that looks complete, and a runner that writes scores."""
    import pega.base

    checkout = tmp_path / "iAMPCN"
    (checkout / "models" / "AMP_1st").mkdir(parents=True)
    (checkout / "models" / "AMP_2nd").mkdir(parents=True)
    (checkout / "model.py").write_text("\n")
    (checkout / "data_feature.py").write_text("\n")
    (checkout / "models" / "AMP_1st" / "textcnn_cdhit_40_0.pth.tar").write_bytes(b"x")
    monkeypatch.setenv("PEGA_IAMPCN_DIR", str(checkout))

    rows = {"magainin2": 0.0835, "cecropinB": 0.1336, "polyG": 0.0329}

    def fake_run(cmd, desc, cwd=None, env=None):
        out_path = cmd[cmd.index("--out") + 1]
        heads = cmd[cmd.index("--heads") + 1].split(",")
        frame = pd.DataFrame({"seq_name": list(rows)})
        for i, head in enumerate(heads):
            # A different value per head, so a column mix-up is visible.
            frame[head] = [v + i for v in rows.values()]
        frame.to_csv(out_path, index=False)

        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(fake_run),
    )
    return rows


def test_iampcn_emits_one_column_per_head(monkeypatch, fake_iampcn, tmp_path):
    monkeypatch.setenv(HEAD_SET_VAR, "antifungal,antiviral,antibiofilm")
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">magainin2\nGIGK\n>cecropinB\nKWKL\n>polyG\nGGGG\n")

    df = IAMPCNPredictor().score(fasta)

    assert list(df.columns) == [
        "seq_name", "iAMPCN_antifungal_score",
        "iAMPCN_antiviral_score", "iAMPCN_antibiofilm_score",
    ]
    assert len(df) == 3
    assert pd.api.types.is_string_dtype(df["seq_name"])
    # Head 0 carries the base values; the fixture offsets each later head
    # by one, so this also proves the columns are not transposed.
    assert dict(zip(df["seq_name"], df["iAMPCN_antifungal_score"])) == (
        pytest.approx(fake_iampcn)
    )
    assert dict(zip(df["seq_name"], df["iAMPCN_antiviral_score"])) == (
        pytest.approx({k: v + 1 for k, v in fake_iampcn.items()})
    )


def test_iampcn_passes_only_the_selected_heads(monkeypatch, fake_iampcn,
                                               tmp_path):
    """Cost is linear in heads, so the command must not ask for extras."""
    import pega.base
    seen = {}

    original = pega.base.BasePredictor._run_subprocess_with_progress

    def capture(cmd, desc, cwd=None, env=None):
        seen["cmd"] = list(cmd)
        return original(cmd, desc, cwd=cwd, env=env)

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(capture),
    )
    monkeypatch.setenv(HEAD_SET_VAR, "antifungal,anticandida")
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">magainin2\nGIGK\n>cecropinB\nKWKL\n>polyG\nGGGG\n")

    IAMPCNPredictor().score(fasta)

    cmd = seen["cmd"]
    assert cmd[cmd.index("--heads") + 1] == "antifungal,anticandida"
    assert "iampcn_env" in cmd
    # The authors' driver is not what PEGA runs; it reports Yes/No only.
    assert not any("predict.py" in str(part) for part in cmd)


# ---------------------------------------------------------------------------
# ANIA
# ---------------------------------------------------------------------------


def test_ania_is_registered():
    assert ANIAPredictor.name == "ania"
    assert ANIAPredictor.predictor_id == 23
    assert registry.get("ania") is ANIAPredictor
    assert registry.get(23) is ANIAPredictor


def test_ania_has_one_column_per_species():
    assert DEFAULT_SPECIES == ("SA", "EC", "PA")
    assert ANIAPredictor.score_columns() == [
        "ANIA_SA_logMIC", "ANIA_EC_logMIC", "ANIA_PA_logMIC",
    ]
    assert ANIAPredictor.score_column() == "ANIA_SA_logMIC"
    assert set(SPECIES) == set(DEFAULT_SPECIES)


def test_ania_columns_are_not_scores():
    """The suffix is what keeps a log MIC out of the activity vote.

    Every *_score column in the panel is a probability in [0, 1] where
    higher is better. A log MIC is a concentration, unbounded, where
    lower is better — so it must not be named like one, and must not be
    picked up as activity or as a liability.
    """
    frame = pd.DataFrame(columns=["seq_name", *ANIAPredictor.score_columns()])
    assert activity_columns(frame) == []
    for column in ANIAPredictor.score_columns():
        assert not column.endswith("_score")
        assert column not in LIABILITY_COLUMNS
    assert potency_columns(frame) == ANIAPredictor.score_columns()


def test_ania_takes_no_part_in_the_verdict():
    """A µM value cannot join a vote taken on [0, 1] probabilities.

    poly-Gly at 548 µM is inactive by any reading, but the verdict must
    still be decided by the activity scores alone.
    """
    frame = pd.DataFrame({
        "seq_name": ["active", "inactive"],
        "Macrel_score": [0.9, 0.9],
        "ANIA_SA_logMIC": [0.2, 2.74],
        "ANIA_EC_logMIC": [0.3, 2.26],
        "ANIA_PA_logMIC": [-0.4, 2.23],
    })
    verdicts = compute_verdict(frame)
    # Identical activity, wildly different potency, same verdict.
    assert list(verdicts) == ["PASS", "PASS"]


def test_ania_columns_sit_between_ensembles_and_liabilities():
    frame = pd.DataFrame(columns=[
        "seq_name", "verdict", "Macrel_score", "ensemble_01",
        "ANIA_SA_logMIC", "ANIA_EC_logMIC", "ANIA_PA_logMIC",
        "hemopi2_score", "toxinpred3_score",
    ])
    order = order_columns(frame)
    assert order.index("ANIA_SA_logMIC") > order.index("ensemble_01")
    assert order.index("ANIA_PA_logMIC") < order.index("hemopi2_score")
    # The three stay contiguous rather than being interleaved.
    positions = [order.index(c) for c in ANIAPredictor.score_columns()]
    assert positions == list(range(positions[0], positions[0] + 3))


def test_ania_reports_a_missing_checkout(monkeypatch, tmp_path):
    monkeypatch.setenv("PEGA_ANIA_DIR", str(tmp_path / "nowhere"))
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(RuntimeError, match="recurse-submodules"):
        ANIAPredictor().score(fasta)


def test_ania_rejects_a_checkout_missing_a_checkpoint(monkeypatch, tmp_path):
    """All three weights must be there, not just the first."""
    checkout = tmp_path / "ANIA"
    (checkout / "src" / "inference").mkdir(parents=True)
    (checkout / "weights").mkdir()
    (checkout / "src" / "inference" / "fasta_encoder.py").write_text("\n")
    (checkout / "src" / "inference" / "ania_predictor.py").write_text("\n")
    # Two of three: PA is absent.
    (checkout / "weights" / "ANIA_SA.pt").write_bytes(b"x")
    (checkout / "weights" / "ANIA_EC.pt").write_bytes(b"x")
    monkeypatch.setenv("PEGA_ANIA_DIR", str(checkout))

    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nGIGK\n")
    with pytest.raises(RuntimeError, match="No usable ANIA checkout"):
        ANIAPredictor().score(fasta)


@pytest.fixture
def fake_ania(monkeypatch, tmp_path):
    import pega.base

    checkout = tmp_path / "ANIA"
    (checkout / "src" / "inference").mkdir(parents=True)
    (checkout / "weights").mkdir()
    (checkout / "src" / "inference" / "fasta_encoder.py").write_text("\n")
    (checkout / "src" / "inference" / "ania_predictor.py").write_text("\n")
    for code in DEFAULT_SPECIES:
        (checkout / "weights" / f"ANIA_{code}.pt").write_bytes(b"x")
    monkeypatch.setenv("PEGA_ANIA_DIR", str(checkout))

    # Real measured values, negatives included.
    rows = {
        "magainin2": {"SA": 0.5310, "EC": 0.3677, "PA": 0.0718},
        "melittin": {"SA": 0.2110, "EC": 0.5162, "PA": -0.4166},
        "polyG": {"SA": 2.7390, "EC": 2.2613, "PA": 2.2322},
    }

    def fake_run(cmd, desc, cwd=None, env=None):
        out_path = cmd[cmd.index("--out") + 1]
        codes = cmd[cmd.index("--species") + 1].split(",")
        frame = pd.DataFrame({"seq_name": list(rows)})
        for code in codes:
            frame[code] = [rows[name][code] for name in rows]
        frame.to_csv(out_path, index=False)

        class Done:
            returncode = 0
            stderr = ""
        return Done()

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(fake_run),
    )
    return rows


def test_ania_passes_its_values_through_untransformed(fake_ania, tmp_path):
    """No rescaling to [0, 1] and no sign flip — negatives must survive."""
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">magainin2\nGIGK\n>melittin\nGIGA\n>polyG\nGGGG\n")

    df = ANIAPredictor().score(fasta)

    assert list(df.columns) == ["seq_name", *ANIAPredictor.score_columns()]
    for name, expected in fake_ania.items():
        row = df[df["seq_name"] == name].iloc[0]
        for code, value in expected.items():
            assert row[f"ANIA_{code}_logMIC"] == pytest.approx(value)
    # The melittin P. aeruginosa value is negative; a [0, 1] rescale or an
    # abs() would destroy it.
    melittin = df[df["seq_name"] == "melittin"].iloc[0]
    assert melittin["ANIA_PA_logMIC"] < 0


def test_ania_asks_for_all_three_species(monkeypatch, fake_ania, tmp_path):
    import pega.base
    seen = {}
    original = pega.base.BasePredictor._run_subprocess_with_progress

    def capture(cmd, desc, cwd=None, env=None):
        seen["cmd"] = list(cmd)
        return original(cmd, desc, cwd=cwd, env=env)

    monkeypatch.setattr(
        pega.base.BasePredictor, "_run_subprocess_with_progress",
        staticmethod(capture),
    )
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">magainin2\nGIGK\n>melittin\nGIGA\n>polyG\nGGGG\n")

    ANIAPredictor().score(fasta)

    cmd = seen["cmd"]
    assert cmd[cmd.index("--species") + 1] == "SA,EC,PA"
    assert "ania_env" in cmd
    # ANIA's own shell scripts activate three different conda envs; PEGA
    # drives the two Python entry points directly instead.
    assert not any("run_ania_predictor.sh" in str(part) for part in cmd)


def test_ania_runner_resolution_matches_the_checkpoints():
    """16x16 is not a tunable: the models take (11, 16, 16)."""
    assert RESOLUTION == 16
