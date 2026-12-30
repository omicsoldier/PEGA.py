"""
pega.predictors.ampidentifier
=============================
AMPidentifier predictors — general antimicrobial activity (conda).

Classical machine learning over 22 physicochemical and compositional
descriptors: no transformer, no GPU, weights inside the wheel. Six
classifiers are available (``rf``, ``svm``, ``gb``, ``xgb``, ``lgbm``,
``voting``); PEGA exposes two of them, chosen on measurements rather than
on the tool's own ranking. See "Which two, and why" below — the choice is
the interesting part.

Status
------
**Not peer-reviewed.** The repository's README describes an application
note as *submitted* to *J. Chem. Inf. Model.*; the suggested citation
carries no DOI, and there is an INPI software registration
(BR 51 2025 005859-4) rather than a paper. Weight it accordingly.

Weight it by the **external** figure, too. The authors report
AUC-ROC 0.977 / MCC 0.859 for the voting ensemble on their internal test
set, but AUC-ROC 0.950 / MCC 0.742 on an external benchmark of 4,736
sequences. The second number is the one that describes new peptides.

All six, and which to trust
---------------------------
PEGA exposes all six classifiers, one predictor each. They are largely
redundant — over a 40-peptide panel their pairwise Spearman correlations
run 0.66 to 0.98, and only 2 of 40 sequences got different labels — but
redundancy is a reason to document a column, not to withhold it, and the
cost of having them all is negligible: measured over 200 sequences, the
six together take 9.5 s, about **48 ms per sequence for all of them**,
against 340 ms per sequence for a *single* iAMPCN head.

What separates them is how they behave on **low-complexity sequences**,
which matters here more than anywhere else because PEGA's own
optimisers generate those in quantity:

=============  =======  =======  =======  =======  =======  =======
sequence            rf      svm       gb      xgb     lgbm   voting
=============  =======  =======  =======  =======  =======  =======
poly-Gly         0.678    0.696    0.994    0.997    1.000    0.873
poly-Glu         0.528    0.552    0.997    0.994    0.999    0.814
=============  =======  =======  =======  =======  =======  =======

The boosted-tree models are the worst offenders — LightGBM, which has the
best internal metrics of the six, scores poly-glycine at **1.000** — and
``voting`` inherits the problem from them.

So the six are not interchangeable, and the output makes the
disagreement visible rather than hiding it behind one choice:

``ampidentifier`` (20)
    The ``voting`` ensemble, the authors' recommendation and their best
    model by internal metrics.
``ampidentifier_svm`` (21)
    The most *divergent* model (Spearman 0.66-0.76 against the tree
    models) and the least misled by low-complexity input. **Prefer this
    one inside a GA, PSO or DE run.**
``ampidentifier_rf`` (24)
    The other classifier that holds up on low-complexity input.
``ampidentifier_gb`` (25), ``ampidentifier_xgb`` (26), ``ampidentifier_lgbm`` (27)
    The boosted trees. Strongest internal metrics, and the ones to leave
    out of an optimisation run.

Drop any of them with ``--exclude``.

The low-complexity caveat in full
---------------------------------
AMPidentifier is not broken — it is out of distribution on repeats. On
real protein fragments it is right: insulin B chain 0.017, a ubiquitin
fragment 0.029, magainin 2 0.996, cecropin B 0.998, LL-37 0.995,
melittin 0.988. Its training negatives were presumably real proteins, so
homopolymers and collagen-like repeats (GPP…, scored 0.864 by
``voting``) fall outside what it ever saw.

The consequence for PEGA is specific: **do not drive a GA, PSO or DE run
on this score alone.** The optimisers would be rewarded for producing
low-complexity junk. It is a reasonable screening predictor on natural
sequences and a poor fitness function. This is the same failure mode
noted for HemoPI2's ESM2 model.

Output files
------------
``ampidentifier -i <fasta> -o <dir> -m <model>`` writes
``<dir>/predictions_<model>.csv`` with the columns ``ID``, ``sequence``,
``probability_AMP``, ``prediction``, ``label``, plus a
``physicochemical_features.csv`` beside it. PEGA reads
``probability_AMP``. Unlike the Raghava-group tools, it leaves nothing in
the process working directory.

Thresholds
----------
Each model carries its own MCC-optimised cutoff, applied to the
``label`` column that PEGA ignores: rf 0.56, svm 0.47, gb 0.55, xgb 0.48,
lgbm 0.71, voting 0.56.

Installation
------------
    conda env create -f envs/ampid_env.yml

Reference
---------
de Luna-Aragão M.A. et al. AMPidentifier 2.0. Software registration
INPI BR 51 2025 005859-4 (2025); application note submitted, no DOI.
https://github.com/madsondeluna/AMPidentifier
"""

from __future__ import annotations

import abc
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from pega.base import BasePredictor

_CONDA_ENV = "ampid_env"

_SEQ_COL = "ID"
_SCORE_COL = "probability_AMP"

#: The -m values AMPidentifier accepts, with their MCC-optimised cutoffs.
MODELS: dict[str, float] = {
    "rf": 0.56,
    "svm": 0.47,
    "gb": 0.55,
    "xgb": 0.48,
    "lgbm": 0.71,
    "voting": 0.56,
}


class _AMPidentifierBase(BasePredictor, abc.ABC):
    """Shared plumbing for AMPidentifier's classifiers."""

    category = "conda"

    #: One of :data:`MODELS`.
    _model: str

    @classmethod
    @functools.cache
    def is_available(cls) -> bool:
        # Cached for the same reason as Macrel's: this spawns a "conda run"
        # subprocess and availability cannot change mid-process.
        if not cls._executable_on_path("conda"):
            return False
        result = subprocess.run(
            ["conda", "run", "-n", _CONDA_ENV, "ampidentifier", "--help"],
            capture_output=True, check=False,
        )
        return result.returncode == 0

    def score(self, fasta_path: str | Path) -> pd.DataFrame:
        """Score sequences with ``ampidentifier -m <model>``.

        Returns
        -------
        pandas.DataFrame
            Columns: ``["seq_name", "<this model's score column>"]``.
        """
        fasta_path = self._validate_fasta(fasta_path)
        col = self.score_column()

        with tempfile.TemporaryDirectory(prefix="pega_ampid_") as work_dir:
            out_dir = os.path.join(work_dir, "out")
            cmd = [
                "conda", "run", "-n", _CONDA_ENV,
                "ampidentifier",
                "-i", str(fasta_path.resolve()),
                "-o", out_dir,
                "-m", self._model,
            ]

            run = self._run_subprocess_with_progress(
                cmd, desc=self.display_name, cwd=work_dir
            )
            if run.returncode != 0:
                raise RuntimeError(
                    f"{self.display_name} failed (exit {run.returncode}).\n"
                    f"{run.stderr}\n"
                    "Check: conda env create -f envs/ampid_env.yml"
                )

            # The filename carries the model name, so each subclass reads
            # its own file and they cannot be confused for one another.
            result_file = os.path.join(
                out_dir, f"predictions_{self._model}.csv"
            )
            if not os.path.exists(result_file):
                raise FileNotFoundError(
                    f"{self.display_name} output not found: {result_file}\n"
                    "Check your AMPidentifier installation."
                )

            raw = pd.read_csv(result_file)

        missing = {_SEQ_COL, _SCORE_COL} - set(raw.columns)
        if missing:
            raise RuntimeError(
                f"{self.display_name} output is missing {sorted(missing)} "
                f"(got {list(raw.columns)})."
            )

        scores = raw[[_SEQ_COL, _SCORE_COL]].rename(
            columns={_SEQ_COL: "seq_name", _SCORE_COL: col}
        )
        scores["seq_name"] = scores["seq_name"].astype(str)
        scores[col] = pd.to_numeric(scores[col], errors="coerce")

        return scores.dropna(subset=[col]).reset_index(drop=True)


class AMPidentifierPredictor(_AMPidentifierBase):
    """AMPidentifier soft-voting ensemble (conda).

    The authors' recommended model. Read the module docstring on
    low-complexity sequences before using it as a fitness function.
    """

    name = "ampidentifier"
    display_name = "AMPidentifier (voting)"
    predictor_id = 20
    description = "Soft-voting ensemble over physicochemical descriptors (AMPidentifier, conda)."
    _model = "voting"

    @classmethod
    def score_column(cls) -> str:
        return "AMPidentifier_score"


class AMPidentifierRFPredictor(_AMPidentifierBase):
    """AMPidentifier random forest (conda).

    With the SVM, one of the two classifiers least misled by
    low-complexity sequences — poly-Gly 0.678 and poly-Glu 0.528, against
    the boosted trees' 0.99+.
    """

    name = "ampidentifier_rf"
    display_name = "AMPidentifier (RF)"
    predictor_id = 24
    description = "Random forest over physicochemical descriptors (AMPidentifier, conda)."
    _model = "rf"

    @classmethod
    def score_column(cls) -> str:
        return "AMPidentifier_RF_score"


class AMPidentifierGBPredictor(_AMPidentifierBase):
    """AMPidentifier gradient boosting (conda).

    One of the three boosted-tree models. Read the module docstring on
    low-complexity sequences before using it as a fitness function: it
    scores poly-Gly 0.994 and poly-Glu 0.997.
    """

    name = "ampidentifier_gb"
    display_name = "AMPidentifier (GB)"
    predictor_id = 25
    description = "Gradient boosting over physicochemical descriptors (AMPidentifier, conda)."
    _model = "gb"

    @classmethod
    def score_column(cls) -> str:
        return "AMPidentifier_GB_score"


class AMPidentifierXGBPredictor(_AMPidentifierBase):
    """AMPidentifier XGBoost (conda).

    Scores poly-Gly 0.997 and poly-Glu 0.994 — see the module docstring.
    """

    name = "ampidentifier_xgb"
    display_name = "AMPidentifier (XGB)"
    predictor_id = 26
    description = "XGBoost over physicochemical descriptors (AMPidentifier, conda)."
    _model = "xgb"

    @classmethod
    def score_column(cls) -> str:
        return "AMPidentifier_XGB_score"


class AMPidentifierLGBMPredictor(_AMPidentifierBase):
    """AMPidentifier LightGBM (conda).

    The authors' best single model by internal metrics (accuracy 92.7%,
    MCC 0.855) and the **worst** of the six on low-complexity sequences:
    it scores poly-glycine at **1.000** and poly-glutamate at 0.999. Both
    facts are true at once; see the module docstring.
    """

    name = "ampidentifier_lgbm"
    display_name = "AMPidentifier (LGBM)"
    predictor_id = 27
    description = "LightGBM over physicochemical descriptors (AMPidentifier, conda)."
    _model = "lgbm"

    @classmethod
    def score_column(cls) -> str:
        return "AMPidentifier_LGBM_score"


class AMPidentifierSVMPredictor(_AMPidentifierBase):
    """AMPidentifier SVM (conda).

    Reported alongside the voting ensemble rather than instead of it: it
    is the most divergent of the six classifiers (Spearman 0.66-0.76
    against the tree models) and the least misled by low-complexity
    sequences, which a genetic algorithm produces in quantity. Prefer
    this one inside an optimisation run.
    """

    name = "ampidentifier_svm"
    display_name = "AMPidentifier (SVM)"
    predictor_id = 21
    description = "RBF-kernel SVM over physicochemical descriptors (AMPidentifier, conda)."
    _model = "svm"

    @classmethod
    def score_column(cls) -> str:
        return "AMPidentifier_SVM_score"
