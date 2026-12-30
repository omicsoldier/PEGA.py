"""
pega.predictors.iampcn
======================
iAMPCN predictor — activity against specific target classes (conda).

One predictor, 22 columns, as Macrel emits two. **All of iAMPCN's
second-stage heads run**, because which of them are worth keeping is a
question for a curated benchmark rather than for a handful of control
peptides. Narrow the set with ``PEGA_IAMPCN_HEADS`` (see
:data:`HEAD_SET_VAR`) once you have results to prune on.

Why only the heads, and not the first stage
-------------------------------------------
iAMPCN is two stages: "is this an AMP", then "what kind". PEGA uses only
the second. The first stage is another general AMP classifier, of which
the panel already has twelve, and on a five-peptide control check it was
the worst behaved of them:

    magainin 2   0.989   correct
    cecropin B   0.972   correct
    insulin B    0.880   wrong — not an AMP
    poly-Gly     0.9998  wrong
    poly-Glu     0.9985  wrong

AMPidentifier scores that same insulin B chain at 0.017. The activity
heads do not share the problem — on the same peptides, poly-Gly scores
0.033 antifungal, 0.061 antiviral and 0.002 antibiofilm — which is
consistent with their design: they answer "what kind of AMP" for input
already believed to be one.

Cost, and what it means for how to use this
-------------------------------------------
Each head is ten checkpoints, averaged, so all 22 heads mean 220
checkpoints. The cost has two parts, and the fixed one is the surprise:

* **~53 s fixed per invocation**, loading those 220 checkpoints. This
  does not depend on how many sequences are scored.
* **~7.6 s per sequence**, measured on a 100-sequence batch (feature
  extraction 0.23 s for the whole batch, then 0.34 s per sequence per
  head).

So three peptides take about 67 s, of which the loading is 95%, while a
hundred take about 13 minutes. Either way this is by a wide margin the
most expensive thing PEGA runs — roughly 40x AlgPred3 per sequence, and
AlgPred3 was already the second slowest in the panel.

Two consequences. A screen should use ``--exclude iampcn`` and come back
to the survivors. And when it does run, give it the whole shortlist in
one call rather than peptide by peptide: the 53 s is paid once per
invocation, so 20 separate calls pay it 20 times.

The encoding is shared across heads, so the per-sequence part is linear
in the number of heads and nothing else: ``PEGA_IAMPCN_HEADS`` with six
heads costs about 2 s per sequence, on the same fixed overhead scaled to
60 checkpoints (~15 s).

**This is an elite re-scoring pass, not a screening or inner-loop
predictor.** On a million-sequence screen it is the only thing that would
be running. Use it on a shortlist: ``PEGA screen --exclude iampcn`` for
the sweep, then ``PEGA score`` on what survives.

Environment and weights
-----------------------
Needs ``iampcn_env`` — Python 3.11 with a CPU-only PyTorch. The weights
are **committed in the git repository** rather than attached to a
release, which is why this tool survives where AMPActiPred did not: there
is no download that can 404. They are 1.3 GB across 230 checkpoints, so
``bash setup_environments.sh iampcn`` clones with ``--depth 1``.

The authors' own ``predict.py`` is not used; see
:mod:`pega.runners.iampcn` for the three reasons, the shortest of which
is that every column of its output is ``Yes`` or ``No``.

Caveats
-------
iAMPCN rejects any sequence containing a non-canonical residue, and its
own driver aborts the whole file on one. PEGA validates upstream, and the
runner reports a row-count mismatch rather than misaligning columns.

Sequences are encoded at a fixed length of 200; the checkpoints were
trained there and the weights do not apply at another length.

Installation
------------
    bash setup_environments.sh iampcn

Reference
---------
Xu J., Li F., Li C., Guo X., Landersdorfer C., Shen H.-H., Peleg A.Y.,
Li J., Imoto S., Yao J., Akutsu T., Song J. (2023). iAMPCN: a
deep-learning approach for identifying antimicrobial peptides and their
functional activities. *Briefings in Bioinformatics* 24(4):bbad240.
doi:10.1093/bib/bbad240
https://github.com/joy50706/iAMPCN
"""

from __future__ import annotations

import functools
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from pega.base import BasePredictor

_CONDA_ENV = "iampcn_env"
_DIR_VAR = "PEGA_IAMPCN_DIR"

#: Environment variable naming which heads to run, comma-separated.
HEAD_SET_VAR = "PEGA_IAMPCN_HEADS"

#: Every head iAMPCN ships. All 22 run by default: which of them earn
#: their place is a question for a curated benchmark, not for a handful
#: of control peptides, so none is pruned here on the strength of how it
#: scored magainin 2 or poly-glycine. Narrow the set with
#: :data:`HEAD_SET_VAR` or drop the predictor with ``--exclude``.
#:
#: This is the single largest cost in the panel — see the module
#: docstring — so a screen will usually want ``--exclude iampcn`` with a
#: narrower set on the survivors.
DEFAULT_HEADS: tuple[str, ...] = (
    # General and bacterial.
    "antibacterial",
    "antigram_positive",
    "antigram_negative",
    "antimrsa",
    "antitb",
    # Fungal.
    "antifungal",
    "anticandida",
    # Viral.
    "antiviral",
    "antihiv",
    # Parasitic.
    "antiparasitic",
    "antimalarial",
    "antiplasmodial",
    "antiprotozoal",
    # Other activities.
    "antibiofilm",
    "anticancer",
    "chemotactic",
    "anurandefense",
    "insecticidal",
    "endotoxin",
    # Liabilities — reported as vetoes, not as activity. See
    # LIABILITY_HEADS.
    "hemolytic",
    "cytotoxic",
    "anti_mammalian_cells",
)

#: Where ``setup_environments.sh iampcn`` clones the repository. Kept
#: inside the project and gitignored rather than vendored: 1.3 GB of
#: weights do not belong in this repository's history.
_VENDOR_DIR = Path(__file__).resolve().parents[2] / "third_party" / "iAMPCN"

_RUNNER = Path(__file__).resolve().parents[1] / "runners" / "iampcn.py"


def _usable(path: Path) -> bool:
    """Whether ``path`` is a checkout with the code and the weights."""
    return (
        (path / "model.py").is_file()
        and (path / "data_feature.py").is_file()
        # One checkpoint from each stage: a clone that lost the large
        # files would otherwise only fail once a run was under way.
        and (path / "models" / "AMP_1st" / "textcnn_cdhit_40_0.pth.tar").is_file()
        and (path / "models" / "AMP_2nd").is_dir()
    )


def _iampcn_dir() -> Path | None:
    """Return a usable iAMPCN checkout, or None if there is none."""
    raw = os.environ.get(_DIR_VAR)
    if raw:
        path = Path(raw).expanduser()
        return path if _usable(path) else None
    if _usable(_VENDOR_DIR):
        return _VENDOR_DIR
    return None


def selected_heads() -> list[str]:
    """Return the heads to run, from ``PEGA_IAMPCN_HEADS`` or the default.

    Unknown names raise rather than being skipped: a typo would otherwise
    silently drop the column the caller asked for.
    """
    from pega.runners.iampcn import HEADS

    raw = os.environ.get(HEAD_SET_VAR)
    if not raw:
        return list(DEFAULT_HEADS)
    heads = [h.strip() for h in raw.split(",") if h.strip()]
    unknown = [h for h in heads if h not in HEADS]
    if unknown:
        raise ValueError(
            f"{HEAD_SET_VAR} names unknown iAMPCN head(s) {unknown}. "
            f"Available: {sorted(HEADS)}"
        )
    if not heads:
        raise ValueError(f"{HEAD_SET_VAR} is set but names no heads.")
    return heads


#: The heads that measure a liability rather than an activity. Their
#: columns are named and grouped with the panel's other liability
#: columns, and registered in :data:`pega.cutoffs.LIABILITY_GROUPS` as
#: vetoes. Off by default; see :data:`DEFAULT_HEADS`.
LIABILITY_HEADS: frozenset[str] = frozenset({
    "hemolytic",
    "cytotoxic",
    "anti_mammalian_cells",
})


def head_column(head: str) -> str:
    """Return the output column for one head.

    Case follows the panel's convention, which splits on the column's
    *role* rather than on the tool. Activity columns carry the tool's own
    capitalisation (``Macrel_score``, ``AntiBP3_GP_score``,
    ``AMPidentifier_score``); liability columns are lowercase
    (``hemopi2_score``, ``toxinpred3_score``, ``algpred2_score``). Macrel
    already spans both, as ``Macrel_score`` beside
    ``hemolysis_macrel_score``. iAMPCN spans both for the same reason, so
    it is named the same way.
    """
    if head in LIABILITY_HEADS:
        return f"iampcn_{head}_score"
    return f"iAMPCN_{head}_score"


class IAMPCNPredictor(BasePredictor):
    """iAMPCN activity heads (conda + cloned checkout).

    Requires::

        bash setup_environments.sh iampcn
    """

    name = "iampcn"
    display_name = "iAMPCN"
    predictor_id = 22
    description = "Per-activity-class predictor, six heads (iAMPCN, conda)."
    category = "conda"

    @classmethod
    def score_column(cls) -> str:
        """The first of this predictor's columns.

        ``score_column`` is single-valued by contract — it is what the
        registry and the liability check read — so it names the first
        head. The frame :meth:`score` returns carries all of them.
        """
        return head_column(selected_heads()[0])

    @classmethod
    @functools.cache
    def _env_ready(cls) -> bool:
        """Whether iampcn_env exists and imports torch. Cached: spawns conda."""
        if not cls._executable_on_path("conda"):
            return False
        result = subprocess.run(
            ["conda", "run", "-n", _CONDA_ENV, "python", "-c", "import torch"],
            capture_output=True, check=False,
        )
        return result.returncode == 0

    @classmethod
    def is_available(cls) -> bool:
        # The checkout lookup stays uncached, as ToxiPep's does: the clone
        # can appear after this is first called, and a cached False would
        # never recover.
        return _iampcn_dir() is not None and cls._env_ready()

    def score(self, fasta_path: str | Path) -> pd.DataFrame:
        """Score sequences with iAMPCN's selected activity heads.

        Returns
        -------
        pandas.DataFrame
            ``seq_name`` plus one ``iAMPCN_<head>_score`` column per
            selected head.
        """
        fasta_path = self._validate_fasta(fasta_path)
        heads = selected_heads()

        checkout = _iampcn_dir()
        if checkout is None:
            raise RuntimeError(
                "No usable iAMPCN checkout found.\n"
                f"Expected it at {_VENDOR_DIR}, which "
                "'bash setup_environments.sh iampcn' creates, or set "
                f"{_DIR_VAR} to a clone elsewhere.\n"
                "The clone must include models/ — 1.3 GB of weights that "
                "live in the git repository itself."
            )

        with tempfile.TemporaryDirectory(prefix="pega_iampcn_") as work_dir:
            result_file = os.path.join(work_dir, "iampcn_out.csv")
            cmd = [
                "conda", "run", "-n", _CONDA_ENV,
                "python", str(_RUNNER),
                "--repo", str(checkout),
                "--fasta", str(fasta_path.resolve()),
                "--out", result_file,
                "--heads", ",".join(heads),
            ]

            run = self._run_subprocess_with_progress(
                cmd, desc="iAMPCN", cwd=work_dir
            )
            if run.returncode != 0:
                raise RuntimeError(
                    f"iAMPCN failed (exit {run.returncode}).\n"
                    f"{run.stderr}\n"
                    "Check: bash setup_environments.sh iampcn"
                )

            if not os.path.exists(result_file):
                raise FileNotFoundError(
                    f"iAMPCN output not found: {result_file}\n"
                    "Check your iAMPCN installation."
                )

            raw = pd.read_csv(result_file)

        missing = {"seq_name", *heads} - set(raw.columns)
        if missing:
            raise RuntimeError(
                f"iAMPCN output is missing {sorted(missing)} "
                f"(got {list(raw.columns)})."
            )

        out = pd.DataFrame({"seq_name": raw["seq_name"].astype(str)})
        for head in heads:
            out[head_column(head)] = pd.to_numeric(raw[head], errors="coerce")

        return out.dropna(subset=[head_column(h) for h in heads]).reset_index(
            drop=True
        )
