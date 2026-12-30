"""
pega.predictors.ania
====================
ANIA predictor — predicted MIC per bacterial species (conda).

Three columns, one per species: ``ANIA_SA_logMIC`` (*Staphylococcus
aureus*), ``ANIA_EC_logMIC`` (*Escherichia coli*) and ``ANIA_PA_logMIC``
(*Pseudomonas aeruginosa*).

This predictor stands apart from the rest of the panel, and the column
names say so. Everything else in PEGA reports a probability in [0, 1]
where **higher is better**. ANIA reports a **log MIC**: a physical
concentration, unbounded, where **lower is better**. A 0.5 from
AMPidentifier means "probably an AMP"; a 0.5 from ANIA means "about
3.2 µM". Mixing the two would be meaningless, so these columns:

* are **not** named ``*_score``, which is what keeps them out of the
  activity vote — :func:`pega.cutoffs.activity_columns` matches on that
  suffix, so the separation is enforced by the name rather than by a
  special case;
* are **not** liabilities either, so no ceiling vetoes on them;
* are reported in their own group, after the activity scores and
  ensembles and before the liabilities
  (:data:`pega.cutoffs.POTENCY_COLUMNS`);
* take **no part in the PASS/FAIL verdict**. They are informational.

What the numbers mean
---------------------
The authors' own column is ``Predicted Log MIC Value`` and neither the
code nor the README states the base or the concentration unit. Measured
here against known peptides, it is **log10 of MIC in µM**:

====================  ==========  ==========  ==============
peptide               *S. aureus* *E. coli*   *P. aeruginosa*
====================  ==========  ==========  ==============
melittin                   0.211      0.516          -0.417
LL-37                      0.196      0.292          -0.439
cecropin B                 0.572      0.084           0.535
magainin 2                 0.531      0.368           0.072
insulin B chain            1.596      1.789           0.549
poly-Gly                   2.739      2.261           2.232
====================  ==========  ==========  ==============

Read as 10^x µM that is melittin at 0.38 µM and LL-37 at 0.36 µM against
*P. aeruginosa* — both genuinely sub-micromolar — cecropin B at 1.2 µM,
magainin 2 at 3.4 µM, the insulin B chain at 61 µM and poly-glycine at
**548 µM**. The ordering is right from end to end, which is the evidence
for the base and the unit; it is an inference from these measurements,
not a statement from the paper.

**The values are passed through untransformed.** No rescaling to [0, 1],
no sign flip. Any monotone map onto [0, 1] needs two endpoint
concentrations that the paper does not supply, so it would be a
convention invented here and silently baked into the output. The raw
number is the one that can be checked against a published MIC.

Accuracy, from the paper
------------------------
PCC 0.75-0.79 and MSE 0.23-0.26 across the three species — on the log10
scale, so a typical error of about half a log unit, i.e. a factor of
roughly three in concentration. Benchmarked as better than ESKAPEE-Pred,
AMPActiPred and esAMPMIC, with the largest gain on *P. aeruginosa*.
Treat a single value as an order-of-magnitude estimate, and prefer the
ranking it induces over its absolute level.

Environment and weights
-----------------------
Needs ``ania_env``, and that environment is unusual: it carries **R**
alongside PyTorch, because the CGR encoding is ``kaos::cgr()`` reached
through ``rpy2``. PEGA uses one environment where the authors' pipeline
uses three, and ``r-kaos`` comes from conda-forge rather than the CRAN
install step their README prescribes.

The three checkpoints are committed in the git repository and are only
**1.1 MB each**, so the clone is small — unlike iAMPCN's 1.3 GB.

Caveats
-------
ANIA filters out sequences containing non-canonical residues (B, J, O,
U, X, Z). PEGA validates upstream, and the runner refuses to align
columns if a species returns a different row order.

Installation
------------
    bash setup_environments.sh ania

Reference
---------
Chiu Y.-P., Yao L., Tang Y., Chung C.-R., Pang Y., Chiang Y.-C.,
Lee T.-Y. (2026). ANIA: an inception-attention network for predicting
minimum inhibitory concentration of antimicrobial peptides. *Briefings
in Bioinformatics* 27(1):bbag023. doi:10.1093/bib/bbag023
PMID 41664908. https://github.com/SilverGojo4/ANIA
"""

from __future__ import annotations

import functools
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from pega.base import BasePredictor

_CONDA_ENV = "ania_env"
_DIR_VAR = "PEGA_ANIA_DIR"

#: Species codes PEGA reports, in output order.
DEFAULT_SPECIES: tuple[str, ...] = ("SA", "EC", "PA")

#: Where ``setup_environments.sh ania`` clones the repository.
_VENDOR_DIR = Path(__file__).resolve().parents[2] / "third_party" / "ANIA"

_RUNNER = Path(__file__).resolve().parents[1] / "runners" / "ania.py"


def species_column(code: str) -> str:
    """Return the output column for one species.

    Deliberately **not** ``*_score``: the suffix is what marks a [0, 1]
    probability in this panel, and these are log MIC values.
    """
    return f"ANIA_{code.upper()}_logMIC"


def _usable(path: Path) -> bool:
    """Whether ``path`` is a checkout with the code and the weights."""
    return (
        (path / "src" / "inference" / "fasta_encoder.py").is_file()
        and (path / "src" / "inference" / "ania_predictor.py").is_file()
        and all(
            (path / "weights" / f"ANIA_{code}.pt").is_file()
            for code in DEFAULT_SPECIES
        )
    )


def _ania_dir() -> Path | None:
    """Return a usable ANIA checkout, or None if there is none."""
    raw = os.environ.get(_DIR_VAR)
    if raw:
        path = Path(raw).expanduser()
        return path if _usable(path) else None
    if _usable(_VENDOR_DIR):
        return _VENDOR_DIR
    return None


class ANIAPredictor(BasePredictor):
    """ANIA per-species MIC regressor (conda + cloned checkout).

    Requires::

        bash setup_environments.sh ania
    """

    name = "ania"
    display_name = "ANIA"
    predictor_id = 23
    description = "Predicted log MIC against S. aureus, E. coli and P. aeruginosa (ANIA, conda)."
    category = "conda"

    @classmethod
    def score_column(cls) -> str:
        """The first of this predictor's columns.

        ``score_column`` is single-valued by contract. The frame
        :meth:`score` returns carries one column per species.
        """
        return species_column(DEFAULT_SPECIES[0])

    @classmethod
    def score_columns(cls) -> list[str]:
        """Every column this predictor emits, in output order."""
        return [species_column(code) for code in DEFAULT_SPECIES]

    @classmethod
    @functools.cache
    def _env_ready(cls) -> bool:
        """Whether ania_env exists with both halves: PyTorch and R."""
        if not cls._executable_on_path("conda"):
            return False
        # rpy2 alone is not enough — it imports without R present and only
        # fails at initr(), so this checks the pieces that actually run.
        probe = (
            "import os, sys, torch; os.environ.setdefault("
            "'R_HOME', os.path.join(sys.prefix, 'lib', 'R')); "
            "from rpy2.robjects.packages import importr; importr('kaos')"
        )
        result = subprocess.run(
            ["conda", "run", "-n", _CONDA_ENV, "python", "-c", probe],
            capture_output=True, check=False,
        )
        return result.returncode == 0

    @classmethod
    def is_available(cls) -> bool:
        # Uncached checkout lookup, as ToxiPep and iAMPCN do: the clone
        # can appear after this is first called.
        return _ania_dir() is not None and cls._env_ready()

    def score(self, fasta_path: str | Path) -> pd.DataFrame:
        """Score sequences with ANIA's three per-species checkpoints.

        Returns
        -------
        pandas.DataFrame
            ``seq_name`` plus ``ANIA_<code>_logMIC`` per species, with
            ANIA's own values passed through untransformed.
        """
        fasta_path = self._validate_fasta(fasta_path)

        checkout = _ania_dir()
        if checkout is None:
            raise RuntimeError(
                "No usable ANIA checkout found.\n"
                f"Expected it at {_VENDOR_DIR}, which "
                "'bash setup_environments.sh ania' creates, or set "
                f"{_DIR_VAR} to a clone elsewhere.\n"
                "The clone needs src/inference/ and weights/ — clone it "
                "with --recurse-submodules."
            )

        with tempfile.TemporaryDirectory(prefix="pega_ania_") as work_dir:
            result_file = os.path.join(work_dir, "ania_out.csv")
            cmd = [
                "conda", "run", "-n", _CONDA_ENV,
                "python", str(_RUNNER),
                "--repo", str(checkout),
                "--fasta", str(fasta_path.resolve()),
                "--out", result_file,
                "--species", ",".join(DEFAULT_SPECIES),
            ]

            run = self._run_subprocess_with_progress(
                cmd, desc=self.display_name, cwd=work_dir
            )
            if run.returncode != 0:
                raise RuntimeError(
                    f"ANIA failed (exit {run.returncode}).\n"
                    f"{run.stderr}\n"
                    "Check: bash setup_environments.sh ania"
                )

            if not os.path.exists(result_file):
                raise FileNotFoundError(
                    f"ANIA output not found: {result_file}\n"
                    "Check your ANIA installation."
                )

            raw = pd.read_csv(result_file)

        missing = {"seq_name", *DEFAULT_SPECIES} - set(raw.columns)
        if missing:
            raise RuntimeError(
                f"ANIA output is missing {sorted(missing)} "
                f"(got {list(raw.columns)})."
            )

        out = pd.DataFrame({"seq_name": raw["seq_name"].astype(str)})
        for code in DEFAULT_SPECIES:
            out[species_column(code)] = pd.to_numeric(
                raw[code], errors="coerce"
            )

        return out.dropna(subset=self.score_columns()).reset_index(drop=True)
