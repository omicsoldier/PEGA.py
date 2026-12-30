"""
pega.predictors.antibp3
=======================
AntiBP3 predictors — antibacterial activity by Gram stain (conda).

Three activity scores, not one: the probability that a peptide is
antibacterial against **Gram-positive**, **Gram-negative** and
**Gram-variable** bacteria. Every other activity predictor in PEGA
answers "is this an AMP"; these say *against what*, which is the axis the
ensembles could not reach because they are built from general AMP
predictors.

Environment
-----------
Shares ``tox_env`` with ToxinPred3 and AlgPred2 and needs no environment
of its own. Its three pickles are stamped ``_sklearn_version = 1.0.2``,
which is exactly what that environment already pins. Verified end to end
under the environment's real pins — scikit-learn 1.0.2, numpy 1.22.4,
pandas 1.4.4 — with scores identical to a run under numpy 1.26.

scikit-learn is an *undeclared* dependency of the package: the wheel
names only numpy, pandas and argparse while unpickling scikit-learn
estimators. ``envs/tox_env.yml`` pins it explicitly.

Models
------
Gram-positive is a Random Forest, Gram-negative Extra Trees,
Gram-variable an SVC, each over amino-acid binary profiles of terminal
residues. Reported AUC on the authors' independent dataset: **0.93**
(GP), **0.98** (GN), **0.94** (GV).

``-j 1`` selects the pure machine-learning job. AntiBP3 also offers BLAST
and MERCI motif modes, and the authors' own conclusion is that
"combining ML-based models with blast and motif approaches does not
outperform individual ML-based models" — so PEGA skips them, as it skips
the equivalent hybrids in ToxinPred3 and AlgPred2. They would also cost a
BLAST run and a Perl process per sequence.

Caveats
-------
``-d 2`` is passed explicitly: under ``-d 1`` AntiBP3 reports only the
rows it calls antibacterial, which would silently drop sequences.

**The three scores are not interchangeable.** Cross-prediction degrades
(the Gram-negative model falls from 0.98 on its own class to 0.85 on
Gram-positive), so a peptide's Gram-positive score is not a stand-in for
its Gram-negative one.

**Read the Gram-positive score with the most caution.** On the three
peptides used to verify this integration, magainin 2 — a broad-spectrum
frog AMP — scored 0.43 for Gram-positive against the tool's own 0.5
cutoff, while cecropin B scored 0.63 and poly-Gly 0.36. That is a visible
miss on a known positive.

AntiBP3 writes several scratch files into the process working directory
and does not clean them up — three UUID-named files, ``sam_input.csv``
and ``tempfile_out`` — so PEGA runs it inside a temporary directory.

Installation
------------
    conda env create -f envs/tox_env.yml

Reference
---------
Bajiya N., Choudhury S., Dhall A., Raghava G.P.S. (2024). AntiBP3: A
method for predicting antibacterial peptides against Gram-positive/
negative/variable bacteria. *Antibiotics* 13(2):168.
doi:10.3390/antibiotics13020168
https://github.com/raghavagps/antibp3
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

_CONDA_ENV = "tox_env"

#: -j 1 is the pure machine-learning job; see the module docstring for why
#: the BLAST and motif modes are not used.
_JOB_ML = "1"

_SEQ_COL = "Seq ID"
_SCORE_COL = "ML Score"


class _AntiBP3Base(BasePredictor, abc.ABC):
    """Shared plumbing for AntiBP3's three per-Gram-class models."""

    category = "conda"

    #: AntiBP3 -s value selecting the Gram class.
    _source: str

    @classmethod
    @functools.cache
    def is_available(cls) -> bool:
        # Cached for the same reason as Macrel's: this spawns a "conda run"
        # subprocess and availability cannot change mid-process.
        if not cls._executable_on_path("conda"):
            return False
        result = subprocess.run(
            ["conda", "run", "-n", _CONDA_ENV, "antibp3", "-h"],
            capture_output=True, check=False,
        )
        return result.returncode == 0

    def score(self, fasta_path: str | Path) -> pd.DataFrame:
        """Score sequences with ``antibp3`` for this Gram class.

        Returns
        -------
        pandas.DataFrame
            Columns: ``["seq_name", "<this class's score column>"]``.
        """
        fasta_path = self._validate_fasta(fasta_path)
        col = self.score_column()

        with tempfile.TemporaryDirectory(prefix="pega_antibp3_") as work_dir:
            result_file = os.path.join(work_dir, f"{self.name}_out.csv")
            cmd = [
                "conda", "run", "-n", _CONDA_ENV,
                "antibp3",
                "-i", str(fasta_path.resolve()),
                "-o", result_file,
                "-s", self._source,
                "-j", _JOB_ML,
                "-d", "2",
                "-wd", work_dir,
            ]

            # cwd is the temp dir so the UUID-named scratch files,
            # sam_input.csv and tempfile_out land there and go away with it.
            run = self._run_subprocess_with_progress(
                cmd, desc=self.display_name, cwd=work_dir
            )
            if run.returncode != 0:
                raise RuntimeError(
                    f"{self.display_name} failed (exit {run.returncode}).\n"
                    f"{run.stderr}\n"
                    "Check: conda env create -f envs/tox_env.yml"
                )

            if not os.path.exists(result_file):
                raise FileNotFoundError(
                    f"{self.display_name} output not found: {result_file}\n"
                    "Check your AntiBP3 installation."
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


class AntiBP3GramPositivePredictor(_AntiBP3Base):
    """AntiBP3 Gram-positive model — Random Forest (conda).

    Read this one with the most caution of the three: magainin 2, a
    broad-spectrum peptide, scores 0.43 against AntiBP3's own 0.5 cutoff.
    """

    name = "antibp3_gp"
    display_name = "AntiBP3 (Gram+)"
    predictor_id = 17
    description = "Antibacterial activity against Gram-positive bacteria (AntiBP3, conda)."
    _source = "1"

    @classmethod
    def score_column(cls) -> str:
        return "AntiBP3_GP_score"


class AntiBP3GramNegativePredictor(_AntiBP3Base):
    """AntiBP3 Gram-negative model — Extra Trees (conda).

    The strongest of the three on the authors' independent dataset
    (AUC 0.98).
    """

    name = "antibp3_gn"
    display_name = "AntiBP3 (Gram-)"
    predictor_id = 18
    description = "Antibacterial activity against Gram-negative bacteria (AntiBP3, conda)."
    _source = "2"

    @classmethod
    def score_column(cls) -> str:
        return "AntiBP3_GN_score"


class AntiBP3GramVariablePredictor(_AntiBP3Base):
    """AntiBP3 Gram-variable model — SVC (conda)."""

    name = "antibp3_gv"
    display_name = "AntiBP3 (Gram-var)"
    predictor_id = 19
    description = "Antibacterial activity against Gram-variable bacteria (AntiBP3, conda)."
    _source = "3"

    @classmethod
    def score_column(cls) -> str:
        return "AntiBP3_GV_score"
