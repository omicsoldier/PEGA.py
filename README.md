<div align="center">

```
 ██████╗ ███████╗ ██████╗  █████╗ 
 ██╔══██╗██╔════╝██╔════╝ ██╔══██╗
 ██████╔╝█████╗  ██║  ███╗███████║
 ██╔═══╝ ██╔══╝  ██║   ██║██╔══██║
 ██║     ███████╗╚██████╔╝██║  ██║   ██╗ █████╗ ██╗  ██╗
 ╚═╝     ╚══════╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝ ██╔══██╗╚██╗██╔╝
                                         █████╔╝  ╚███╔╝ 
                                         ██╔══╝   ██╔╝   
                                         ╚═╝      ╚═╝    
```

**Peptide Evolution via Genetic Algorithm**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](https://github.com/omicsoldier/PEGA.py)
[![Predictors](https://img.shields.io/badge/predictors-10-teal.svg)](https://github.com/omicsoldier/PEGA.py)

*Multi-predictor ensemble scoring for antimicrobial peptide research*

</div>

---

## Overview

PEGA.py integrates **10 published AMP predictors** into a single, parallelized scoring
pipeline. Given a FASTA file, it returns predictor scores and validated ensemble scores,
saved automatically as TSV files. It supports datasets from a few sequences up to
**1M+ sequences** via chunked screening mode.

---

## Predictors

| ID | Name | Method | Dependency |
|----|------|--------|------------|
| 1 | AMPnet | CNN (TensorFlow, batch) | `pega_env` |
| 2 | amPEPpy | Random Forest | `pega_env` |
| 3 | ampir (mature) | SVM | `pega_env` + R |
| 4 | ampir (precursor) | SVM | `pega_env` + R |
| 5 | AMP_CG | ESM-2 Transformer (PyTorch) | `pega_env` |
| 6 | Macrel | SVM + physico-chemical | `macrel_env` |
| 7 | AMPlify (balanced) | Attentive deep learning | `amplify_env` |
| 8 | AMPlify (imbalanced) | Attentive deep learning | `amplify_env` |
| 9 | modlAMP RF | Random Forest (PepCATS) | `pega_env` |
| 10 | modlAMP SVM | SVM (PepCATS) | `pega_env` |
| 11 | HemoPI2 (RF) | Random Forest — **haemolysis**, not activity | `hemo_env` |
| 12 | ToxinPred3 (ET) | Extra Trees — **toxicity**, not activity | `tox_env` |
| 13 | ToxiPep | BiGRU/Transformer + atomic graph — **toxicity** | `toxipep_env` + checkout |
| 14 | AlgPred2 | **Allergenicity**, not activity | `tox_env` |
| 15 | HemoPI2 (ESM2) | ESM2-t6 — **haemolysis**, not activity | `hemo_env` |
| 16 | AlgPred3 | Extra Trees on peptides — **allergenicity**, not activity | `pega_env` |
| 17 | AntiBP3 (Gram+) | Random Forest — antibacterial, **Gram-positive** | `tox_env` |
| 18 | AntiBP3 (Gram−) | Extra Trees — antibacterial, **Gram-negative** | `tox_env` |
| 19 | AntiBP3 (Gram-var) | SVC — antibacterial, **Gram-variable** | `tox_env` |
| 20 | AMPidentifier (voting) | Soft-voting ensemble over 22 descriptors | `ampid_env` |
| 21 | AMPidentifier (SVM) | RBF SVM over 22 descriptors | `ampid_env` |
| 22 | iAMPCN | CNN — activity **per target class**, six heads | `iampcn_env` |
| 23 | ANIA | Inception-attention — predicted **MIC per species**, three columns | `ania_env` |
| 24 | AMPidentifier (RF) | Random forest over 22 descriptors | `ampid_env` |
| 25 | AMPidentifier (GB) | Gradient boosting over 22 descriptors | `ampid_env` |
| 26 | AMPidentifier (XGB) | XGBoost over 22 descriptors | `ampid_env` |
| 27 | AMPidentifier (LGBM) | LightGBM over 22 descriptors | `ampid_env` |

Predictors 1–10, 20 and 21 score antimicrobial activity in general; 17–19 score it
**per Gram class**, which is the axis the ensembles cannot reach since
they are built from general AMP predictors. Predictors 11–16 score
different endpoints — liabilities rather than activity — and are
described under [Output](#liability-columns).

## Validated Ensembles

Every activity has two ensembles. Use `_class` to label peptides at a 0.5
threshold, and `_screen` to rank candidates for virtual screening — they
were optimised for different objectives (MCC vs. BEDROC) and generally
select different predictors and transformations.

**Classification (MCC-optimised).** MCC below is the nested-CV value, i.e.
out-of-fold, not the in-sample figure.

| Ensemble | Predictors | Task | Strategy | MCC | AUC |
|----------|-----------|------|----------|-----|-----|
| `ensemble_AMP_class_score` | AMPnet, Macrel, AMPlify | Antimicrobial | mean | 0.839 | 0.962 |
| `ensemble_AVP_class_score` | AMP_CG, AMPlify, modlAMP RF | Antiviral | weighted mean | 0.412 | 0.765 |
| `ensemble_AFP_class_score` | Macrel, AMP_CG, ampir, modlAMP RF | Antifungal | vote | 0.700 | 0.881 |
| `ensemble_APP_class_score` | Macrel, AMPnet | Antiparasitic | weighted mean | 0.623 | 0.867 |
| `ensemble_ABP_class_score` | ampir, AMP_CG, AMPnet, modlAMP RF | Antibacterial | weighted mean | 0.854 | 0.967 |

**Screening (BEDROC-optimised).**

| Ensemble | Predictors | Task | Strategy | BEDROC | AUPRC |
|----------|-----------|------|----------|--------|-------|
| `ensemble_AMP_screen_score` | AMPnet, Macrel, AMPlify ×2 | Antimicrobial | weighted mean | 0.891 | 0.844 |
| `ensemble_AVP_screen_score` | AMP_CG, ampir, modlAMP SVM | Antiviral | weighted mean | 0.412 | 0.271 |
| `ensemble_AFP_screen_score` | Macrel, AMP_CG, AMPnet, ampir | Antifungal | median | 0.809 | 0.751 |
| `ensemble_APP_screen_score` | Macrel, AMPnet, modlAMP SVM, ampir | Antiparasitic | median | 0.621 | 0.533 |
| `ensemble_ABP_screen_score` | AMP_CG, ampir, AMPlify, AMPnet, Macrel | Antibacterial | weighted mean | 0.890 | 0.836 |

> **Do not deploy the antiviral ensembles.** Neither beats the single
> `AMP_CG_score` predictor out of fold (classification delta MCC = −0.015;
> screening ties it at 0.412 vs 0.406). Use `AMP_CG_score` alone for AVP.
> `PEGA list --ensembles` prints this and the other caveats.
>
> `ensemble_AFP_class_score` uses a **vote**, so it only takes 5 distinct
> values (0, 0.25, 0.5, 0.75, 1). It labels well but cannot rank — use
> `ensemble_AFP_screen_score` for screening.

---

## Installation — Local

### Requirements

- Linux 64-bit
- Miniconda or Anaconda
- **mamba** — required, not optional: conda cannot resolve AMPlify's
  Python 3.6 dependency tree. `conda install -n base -c conda-forge mamba`
- **git-lfs**, installed *before* cloning — the model weights come through
  Git LFS
- R ≥ 4.5 — installed into `pega_env` by its yml, no system R needed

### What gets installed

PEGA runs 27 predictors across 9 conda environments. Each external tool
is pinned in its own environment because their dependencies genuinely
conflict — the notes under each step explain why.

| Environment | Predictors | Why separate |
|-------------|-----------|--------------|
| `pega_env` | 1–5, 9, 10, 16 (AMPnet, amPEPpy, ampir ×2, AMP_CG, modlAMP ×2, AlgPred3) | Main environment; also hosts the R/ampir install |
| `macrel_env` | 6 (Macrel + its haemolysis score) | bioconda package, pinned sklearn/numpy/scipy |
| `amplify_env` | 7, 8 (AMPlify balanced/imbalanced) | Needs Python 3.6 |
| `hemo_env` | 11, 15 (HemoPI2 RF and ESM2) | Pins `scikit-learn==1.3.1` |
| `tox_env` | 12, 14, 17–19 (ToxinPred3, AlgPred2, AntiBP3 ×3) | Pins `scikit-learn==1.0.2` + `numpy==1.22.4` |
| `toxipep_env` | 13 (ToxiPep) | Pins `numpy<2` for rdkit; the tool itself is cloned, not installed |
| `ampid_env` | 20, 21, 24–27 (AMPidentifier ×6) | Its pickles need `scikit-learn==1.8.0`, which requires Python ≥ 3.11 |
| `iampcn_env` | 22 (iAMPCN) | CPU-only PyTorch; the 1.3 GB of weights are cloned, not installed |
| `ania_env` | 23 (ANIA) | Carries **R** as well as PyTorch — the CGR encoding is an R package |

Predictors 1–10, 17–22 and 24–27 score antimicrobial **activity**.
Predictor 23 reports a predicted **potency** and stands apart from both — see below.
Predictors 11–16 score **liabilities** — haemolysis, toxicity, allergenicity — where a higher
score is worse. See [Liability columns](#liability-columns).

Everything runs on CPU. No root or sudo is needed at any point.

### Quick path

```bash
git clone https://github.com/omicsoldier/PEGA.py.git
cd PEGA.py
bash setup_environments.sh          # creates all six environments
conda activate pega_env
pip install -e .
PEGA list
```

`setup_environments.sh` takes `pega`, `macrel`, `amplify`, `hemo`, `tox`,
`toxipep` or `--status` to work on one environment at a time. The steps
below are the same thing done by hand, with the reasoning behind each
pin.

### Step 1 — Clone

```bash
git clone https://github.com/omicsoldier/PEGA.py.git
cd PEGA.py
```

> Model weights (~106 MB) are stored via Git LFS. **Install `git-lfs`
> before cloning** — without it you silently get small pointer files
> instead of the real weights, and the bundled predictors fail at load
> time. If you already cloned without it: `git lfs install && git lfs pull`.
>
> `PEGA download-models` exists as a fallback but does not currently
> work: it fetches from a GitHub release (`v0.1.0-models`) that has not
> been published. Git LFS is the supported path.

> **Remote machines / SSH nodes**: the installation procedure is identical —
> run all steps on the target node after connecting via SSH.
> No scheduler-specific configuration is needed.

### Step 2 — Main environment

```bash
conda env create -f envs/pega_env.yml
conda activate pega_env
pip install -e .
PEGA --version
PEGA list
```

> If `PEGA list` shows the bundled predictors (AMPnet, AMP_CG, amPEPpy,
> modlAMP) as unavailable, the Git LFS weights did not come down — see
> the note in Step 1.

> **AlgPred3** (predictor 16) is installed by the yml, but its 6 kB wheel
> carries no model: it downloads ~210 MB into its own site-packages the
> first time it runs. Get that out of the way now, rather than in the
> middle of a screening run:
>
> ```bash
> cd "$(mktemp -d)" && printf '>w\nGIGKFLHSAKKFGKAFVGEIMNS\n' > w.fasta
> algpred3 -i w.fasta -o w.csv -j pred
> ```
>
> `bash setup_environments.sh pega` does this for you. Run it from a
> scratch directory either way — AlgPred3 leaves working files behind.

> The yml pins **Python 3.10** — required for TensorFlow and modlAMP
> compatibility. Do not change this to 3.11/3.12.
>
> **No root/sudo required** anywhere in this installation — conda
> environments, pip packages, and R packages (via CRAN) all install into
> your own user-owned prefixes. This works the same way on a shared
> cluster node as on a personal machine.

### Step 3 — ampir (R package)

```bash
conda activate pega_env

# Update r-rlang first — ampir requires >=1.1.7, conda may install an older version
conda install -n pega_env -c conda-forge r-rlang -y

# Install R dependencies
conda install -n pega_env -c conda-forge \
    r-caret r-data.table r-recipes r-modelmetrics r-ipred -y

# Install ampir from CRAN
$CONDA_PREFIX/bin/Rscript -e \
    'install.packages("ampir", repos="https://cloud.r-project.org")'
```

> **If you see** `namespace 'rlang' X.X.X is already loaded, but >= 1.1.7 is required`:
> the `r-rlang` update above fixes this. If the error persists, restart the R session
> and try again.

### Step 4 — amPEPpy

amPEPpy is not published on PyPI, so it isn't in `pega_env.yml` — install
it from its git repository after the environment is created:

```bash
conda activate pega_env
pip install git+https://github.com/tlawrence3/amPEPpy.git
```

> If this fails on a cluster node with restricted outbound git access,
> download the repository as a tarball on a machine with normal GitHub
> access and `pip install` the local copy instead.

### Step 5 — External predictor environments

**Macrel** (predictor 6):
```bash
conda env create -f envs/macrel_env.yml
```

> Use the pinned `envs/macrel_env.yml`, not a bare `conda create -n
> macrel_env macrel`. Macrel bundles a pre-trained scikit-learn model, and
> loading it with a different scikit-learn/numpy/scipy version than the
> one it was validated against can silently change its predictions for
> the same input — no error, just wrong scores. This has been observed
> in practice between two machines both running `macrel=1.6.0`, purely
> from unpinned transitive dependencies resolving differently.
>
> **Always verify after installing** (or after recreating this
> environment on a new node) by scoring a known reference AMP and
> confirming the result looks sane, e.g.:
> ```bash
> echo -e ">magainin2\nGIGKFLHSAKKFGKAFVGEIMNS" > _ref_amp.fasta
> conda run -n macrel_env macrel peptides --fasta _ref_amp.fasta --output _ref_out --keep-negatives
> gzip -d _ref_out/macrel.out.prediction.gz && cat _ref_out/macrel.out.prediction
> rm -rf _ref_amp.fasta _ref_out
> ```
> `is_AMP` should be `True` with a clearly positive `AMP_probability`
> (well above 0). If you see `False` with a value near 0, your
> `macrel_env` dependencies have drifted — recreate it from the pinned
> yml above rather than trusting the scores.

**AMPlify** (predictors 7 & 8) — requires Python 3.6, use mamba:
```bash
conda create -n amplify_env python=3.6 -y
mamba install -n amplify_env bioconda::amplify
```

> mamba is required: conda cannot resolve AMPlify's Python 3.6
> dependency tree. Note `-n` rather than `conda activate` — activation
> is a shell function that does not exist inside a script.

**HemoPI2** (predictor 11, haemolysis):
```bash
conda env create -f envs/hemo_env.yml
```

> This needs its own environment and cannot go in `pega_env`. HemoPI2
> pins `scikit-learn==1.3.1`, which forces `numpy<2`; installing it
> alongside `pega_env`'s pinned `numpy=2.2` downgrades numpy and breaks
> the TensorFlow/PyTorch stack built on it.
>
> Verify with a known haemolytic peptide — melittin should score high
> and a polyanionic control low:
> ```bash
> printf '>melittin\nGIGAVLKVLTTGLPALISWIKRKRQQ\n>neg\nEEEEEEDDDDDDEEEEEEDDDDDD\n' > _hemo.fasta
> conda run -n hemo_env hemopi2_classification -i _hemo.fasta -m 1 -j 1 -wd . -o _hemo.csv
> cat _hemo.csv && rm -f _hemo.fasta _hemo.csv
> ```
> Expected: melittin ≈ 0.97 (`Hemolytic`), the negative ≈ 0.40
> (`Non-Hemolytic`). If melittin comes out low, the environment has
> drifted — recreate it from the pinned yml.

**ToxinPred3** (predictor 12, toxicity):
```bash
conda env create -f envs/tox_env.yml
```

> A third environment, for a hard reason rather than tidiness.
> ToxinPred3's models are pickles fitted under `scikit-learn 1.0.2`, and
> the tree node struct changed in 1.3, so loading them under anything
> newer fails with `node array from the pickle has an incompatible
> dtype`. That rules out `pega_env` (`>=1.3`) *and* `hemo_env`
> (`==1.3.1`).
>
> Verify:
> ```bash
> printf '>melittin\nGIGAVLKVLTTGLPALISWIKRKRQQ\n>polyG\nGGGGGGGGGGGGGGGGGGGG\n' > _tox.fasta
> conda run -n tox_env toxinpred3 -i _tox.fasta -m 1 -o _tox.csv
> cat _tox.csv && rm -f _tox.fasta _tox.csv Sequence_1
> ```
> Expected: melittin ≈ 0.82, polyG ≈ 0.17. Note `-m 1`: ToxinPred3
> defaults to `-m 2`, the MERCI hybrid, which scores melittin 0.32 and
> calls bee venom non-toxic.

**AntiBP3** (predictors 17–19, antibacterial activity by Gram stain):
```bash
conda env create -f envs/tox_env.yml   # already includes it
```

> Three activity scores rather than one — Gram-positive, Gram-negative
> and Gram-variable. Every other activity predictor here answers "is this
> an AMP"; these say *against what*, which the ensembles cannot, since
> they are built from general AMP predictors.
>
> It needs **no environment of its own**: its three pickles are stamped
> `_sklearn_version = 1.0.2`, exactly what `tox_env` already pins.
> Verified end to end under that environment's real pins —
> scikit-learn 1.0.2, numpy 1.22.4, pandas 1.4.4 — with scores identical
> to a run under numpy 1.26. Weights ship inside the 38.8 MB wheel, so
> there is nothing to download at run time.
>
> `scikit-learn` is an **undeclared dependency**: the wheel names only
> numpy, pandas and argparse while unpickling scikit-learn estimators.
> `envs/tox_env.yml` pins it explicitly.
>
> PEGA runs the **pure machine-learning job** (`-j 1`) and skips the
> BLAST and MERCI motif modes, on the authors' own finding that
> "combining ML-based models with blast and motif approaches does not
> outperform individual ML-based models" — the same reason the
> equivalent hybrids in ToxinPred3 and AlgPred2 are skipped. They would
> also cost a BLAST run and a Perl process per sequence.
>
> **Two caveats worth knowing before weighting these columns.** The three
> scores are **not interchangeable**: cross-prediction degrades, with the
> Gram-negative model falling from AUC 0.98 on its own class to 0.85 on
> Gram-positive. And the **Gram-positive score is the weakest** — on the
> three peptides used to verify this integration, magainin 2, a
> broad-spectrum frog AMP, scored 0.43 against AntiBP3's own 0.5 cutoff,
> while cecropin B scored 0.63 and poly-Gly 0.36.
>
> Reported AUC on the authors' independent dataset: 0.93 (Gram+), 0.98
> (Gram−), 0.94 (Gram-variable). Per-class cutoffs are 0.5, 0.45 and
> 0.51. Bajiya N. et al. (2024), *Antibiotics* 13(2):168,
> [doi:10.3390/antibiotics13020168](https://doi.org/10.3390/antibiotics13020168).

**AMPidentifier** (predictors 20–21, general antimicrobial activity):
```bash
conda env create -f envs/ampid_env.yml
```

> **Not peer-reviewed.** The repository describes an application note as
> *submitted* to J. Chem. Inf. Model.; the suggested citation carries no
> DOI, only an INPI software registration (BR 51 2025 005859-4). Weight
> it with the **external** benchmark figure — AUC-ROC 0.950 / MCC 0.742
> on 4,736 sequences — not the internal 0.977 / 0.859.
>
> It needs an environment of its own for an unusual reason: a version
> *floor*. Its pickles are stamped `_sklearn_version = 1.8.0`, and
> scikit-learn 1.8 requires Python ≥ 3.11, while `pega_env` is 3.10.
> Loading them there makes scikit-learn warn that it "might lead to
> breaking code or invalid results". Under Python 3.11 with
> scikit-learn 1.8.0 that warning disappears and the scores are
> unchanged — so the mismatch is avoidable, and this environment avoids
> it.
>
> **All six classifiers are exposed** (`voting` 20, `svm` 21, `rf` 24,
> `gb` 25, `xgb` 26, `lgbm` 27), one predictor each. They are largely
> redundant — over a 40-peptide panel they correlate at Spearman
> 0.66–0.98 and only 2 of 40 sequences get different labels — but
> redundancy is a reason to document a column, not to withhold it, and
> having them all is cheap: measured over 200 sequences the six together
> take 9.5 s, about **48 ms per sequence for all of them**, against
> 340 ms per sequence for a *single* iAMPCN head. What separates them is
> **low-complexity sequences**:
>
> | sequence | rf | svm | gb | xgb | lgbm | voting |
> |---|---|---|---|---|---|---|
> | poly-Gly | 0.678 | 0.696 | 0.994 | 0.997 | **1.000** | 0.873 |
> | poly-Glu | 0.528 | 0.552 | 0.997 | 0.994 | **0.999** | 0.814 |
>
> LightGBM has the best internal metrics of the six and scores
> poly-glycine at 1.000; `voting` inherits the problem from the boosted
> trees. The six are therefore **not interchangeable**, and having all of
> them puts that disagreement in the output instead of behind one
> choice — on poly-Gly the RF says 0.678 and the SVM 0.696 while
> LightGBM says 1.000.
>
> **Prefer `ampidentifier_svm` inside a GA, PSO or DE run**, with
> `ampidentifier_rf` as the other one that holds up; leave the three
> boosted trees out of an optimisation run with `--exclude`.
>
> **It is not broken — it is out of distribution on repeats.** On real
> protein fragments it is right: insulin B chain 0.017, a ubiquitin
> fragment 0.029, magainin 2 0.996, cecropin B 0.998, LL-37 0.995,
> melittin 0.988. Its training negatives were presumably real proteins.
>
> The consequence is specific to PEGA: **do not drive a GA, PSO or DE run
> on this score alone** — the optimisers generate low-complexity
> sequences in quantity and would be rewarded for it. Prefer
> `ampidentifier_svm` inside an optimisation run, and treat `voting` as
> a screening column for natural sequences. Same failure mode as
> HemoPI2's ESM2 model.

**ANIA** (predictor 23, predicted MIC per species):
```bash
bash setup_environments.sh ania
```

Three columns — `ANIA_SA_logMIC`, `ANIA_EC_logMIC`, `ANIA_PA_logMIC` —
for *Staphylococcus aureus*, *Escherichia coli* and *Pseudomonas
aeruginosa*.

> **This predictor is deliberately kept apart from the rest of the
> panel, and the column names say so.** Everything else in PEGA reports a
> probability in [0, 1] where *higher is better*. ANIA reports a **log
> MIC**: a physical concentration, unbounded, where *lower is better*. A
> 0.5 from AMPidentifier means "probably an AMP"; a 0.5 from ANIA means
> "about 3.2 µM". So these columns are **not** named `*_score` — that
> suffix is what `activity_columns()` matches on, so the separation is
> enforced by the name rather than by a special case — they are not
> liabilities either, they sit in their own group between the ensembles
> and the liabilities, and they take **no part in the PASS/FAIL
> verdict**. Verified: poly-glycine still passes on an activity score
> while ANIA puts it at 548 µM.
>
> **The values are passed through untransformed** — no rescaling to
> [0, 1], no sign flip. Any monotone map onto [0, 1] needs two endpoint
> concentrations the paper does not supply, so it would be a convention
> invented here and baked silently into the output. The raw number is the
> one you can check against a published MIC.
>
> **What the numbers mean.** The authors' column is `Predicted Log MIC
> Value` and neither the code nor the README states the base or the unit.
> Measured here against known peptides it is **log10 of MIC in µM**:
>
> | peptide | *S. aureus* | *E. coli* | *P. aeruginosa* |
> |---|---|---|---|
> | melittin | 0.211 | 0.516 | **−0.417** |
> | LL-37 | 0.196 | 0.292 | **−0.439** |
> | cecropin B | 0.572 | 0.084 | 0.535 |
> | magainin 2 | 0.531 | 0.368 | 0.072 |
> | insulin B chain | 1.596 | 1.789 | 0.549 |
> | poly-Gly | **2.739** | 2.261 | 2.232 |
>
> Read as 10^x µM: melittin 0.38 µM and LL-37 0.36 µM against *P.
> aeruginosa* (both genuinely sub-micromolar), cecropin B 1.2 µM,
> magainin 2 3.4 µM, insulin B chain 61 µM, poly-glycine 548 µM. The
> ordering is right end to end, which is the evidence for the base and
> the unit — an inference from these measurements, not a statement from
> the paper.
>
> **Accuracy.** PCC 0.75–0.79, MSE 0.23–0.26 on the log10 scale — a
> typical error of about half a log unit, i.e. a factor of ~3 in
> concentration. Treat one value as an order-of-magnitude estimate and
> prefer the ranking over the absolute level. Benchmarked better than
> ESKAPEE-Pred, AMPActiPred and esAMPMIC.
>
> **The environment carries R as well as PyTorch**, because the input is
> a Chaos Game Representation computed by the R package `kaos` through
> `rpy2`, with no Python implementation in the repository. Two notes:
> `rpy2` cannot find R inside a conda environment by itself (it raises
> `Unable to determine R_HOME`), which the runner handles; and `r-kaos`
> is on conda-forge, so the `install.packages("kaos")` step their README
> prescribes is not needed.
>
> PEGA uses **one** environment where ANIA ships three. Its
> `envs/ANIA_*.yml` files are `conda env export` dumps of 300+ pinned
> packages each, carrying `r-essentials`, the whole tidyverse and
> JupyterLab — none of which the encoding or the inference touches — and
> they draw on Anaconda's commercial `defaults` channel. Verified that
> torch, `rpy2` and `kaos` coexist in one environment with identical
> predictions.
>
> Its checkpoints were saved under torch 2.4, when `torch.load`
> defaulted to `weights_only=False`, and they store a `TorchVersion`
> object — so on torch ≥ 2.6 they fail to load. The runner allowlists
> that one class rather than pinning torch down or disabling the check.
>
> Clone with `--recurse-submodules`: ANIA vendors iFeature and its own
> logging toolkit as submodules. The three checkpoints are **1.1 MB
> each**, so this clone is small.

**iAMPCN** (predictor 22, activity per target class):
```bash
bash setup_environments.sh iampcn
```

This is the only predictor in the panel that answers *which* organisms a
peptide acts on. **All 22 of its heads run by default**, each becoming its own
`iAMPCN_<head>_score` column (19 activity, 3 liability). Narrow the set
with `PEGA_IAMPCN_HEADS` once a curated benchmark gives you grounds to
prune:

```bash
export PEGA_IAMPCN_HEADS="antifungal,antiviral,anticancer"
```

> **This is an elite re-scoring pass, not a screening predictor.** All 22
> heads run by default — which of them earn their place is a question for
> a curated benchmark, not for a handful of control peptides. The cost
> has two parts: **~53 s fixed per invocation** (loading 220 checkpoints,
> independent of batch size) plus **~7.6 s per sequence**. Three peptides
> take ~67 s, of which the loading is 95%; a hundred take ~13 minutes.
> Run the sweep with `PEGA screen --exclude iampcn`, then `PEGA score`
> the survivors — and give it the whole shortlist in one call, since the
> 53 s is paid once per invocation.
>
> **PEGA uses only the second stage, not iAMPCN's AMP/non-AMP call.** The
> first stage is another general AMP classifier, of which the panel
> already has twelve, and on a control check it was the worst behaved of
> them: magainin 2 0.989 and cecropin B 0.972 (both right), but insulin B
> chain **0.880**, poly-Gly **0.9998** and poly-Glu **0.9985** (all
> wrong — AMPidentifier scores that same insulin B at 0.017). The
> activity heads do not share the problem: on the same peptides poly-Gly
> scores 0.033 antifungal, 0.061 antiviral and 0.002 antibiofilm, which
> matches their design — they answer "what kind of AMP" for input already
> believed to be one.
>
> Three of the 22 heads are liabilities rather than activities
> (`hemolytic`, `cytotoxic`, `anti_mammalian_cells`). They are off by
> default, and registered as **vetoes** so that switching one on makes it
> count against a peptide rather than for it. Their columns are named and
> grouped with the panel's other liability columns —
> `iampcn_hemolytic_score` sits beside `hemopi2_score`,
> `iampcn_cytotoxic_score` beside `toxinpred3_score`. The lowercase is
> the convention, which splits on the column's *role* rather than on the
> tool: Macrel already spans both, as `Macrel_score` beside
> `hemolysis_macrel_score`.
>
> Verified end to end: melittin scores 0.588 and magainin 2 0.751 for
> haemolysis (both genuinely are haemolytic), against insulin B chain
> 0.011 and poly-Gly 0.010 — and the 0.5 ceiling duly fails the first
> two. Every head returns a **continuous score in [0, 1]**, averaged over
> its ten folds, exactly like every other column in the panel.
>
> The weights are **committed in the git repository** rather than
> attached to a release, which is why this tool survives where
> AMPActiPred did not — there is no download that can 404. They are
> 1.3 GB across 230 checkpoints, so the clone uses `--depth 1` and lands
> in gitignored `third_party/`.
>
> PEGA does not run the authors' `predict.py`: every column of its output
> is `Yes` or `No`, it calls `os.listdir('tmp_save')` on a directory it
> never creates, and it runs all 22 heads unconditionally. See
> `pega/runners/iampcn.py`.

**ToxiPep** (predictor 13, toxicity):
```bash
bash setup_environments.sh toxipep
```

> ToxiPep is **cloned, not bundled**. Its repository carries no licence
> file, so by default all rights are reserved and redistributing its code
> or weights inside this MIT project would be unlicensed. The command
> above clones it into `third_party/ToxiPep` (gitignored) and PEGA finds
> it there — nothing to export. Set `PEGA_TOXIPEP_DIR` only to point at a
> clone kept elsewhere. With neither present the predictor reports itself
> unavailable and the rest of PEGA runs normally.
>
> PEGA does not modify the checkout. Two upstream quirks are handled at
> call time: `predict.py` loads CUDA-saved weights with no
> `map_location`, so PEGA runs it through a wrapper that defaults to CPU;
> and its third output column is the model's confidence in whichever
> class it picked, not P(toxic), so PEGA inverts it using the label
> column. Read that file directly and non-toxic peptides look like the
> most toxic ones — LL-37 writes 0.990 for a *non-toxic* call.
>
> `envs/toxipep_env.yml` also departs from ToxiPep's `requirements.txt`,
> which pins `torch_geometric`, `torch_sparse`, `torch-scatter`,
> `selenium` and `shap`. None are imported by the prediction path.

---

## Quick Start

```bash
conda activate pega_env

# Check predictors
PEGA list

# Show the PASS/FAIL cutoffs
PEGA list --cutoffs

# Validate FASTA
PEGA validate --fasta sequences.fasta

# Score (all predictors + ensembles)
PEGA score --fasta sequences.fasta --jobs -1 --quiet

# Score, leaving predictors out (default: run every available one)
PEGA score --fasta sequences.fasta --exclude toxipep algpred2

# Score — ensemble columns only (faster)
PEGA score --fasta sequences.fasta \
    --ensembles AMP_class AFP_class APP_class ABP_class \
    --no-individual-scores \
    --jobs -1 --quiet

# Large dataset screening
PEGA screen --fasta large.fasta \
    --out cribado1/ \
    --chunk 50000 \
    --ensembles AMP_screen AFP_screen APP_screen ABP_screen \
    --no-individual-scores \
    --quiet
```

---

## Output

### `PEGA score` → single TSV

```
results_PEGA/PEGA_results_YYYYMMDD_HHMMSS.tsv
```

Columns: `seq_name` | `original_header` | [`verdict`](#verdict) | activity scores | ensemble scores | liability scores

Written to `results_PEGA/` unless `--out` names another path. Scores are
rounded to 5 decimals in the file; the DataFrame returned by the Python
API keeps full precision. An explicit
`--out` is used exactly as given, and its parent directories are created
if missing.

### `PEGA screen` → folder with 3 files

```
results_PEGA/PEGA_screen_YYYYMMDD_HHMMSS/
├── names.tsv       # pep_id | original_header | length
├── rejected.tsv    # original_header | length | reason
├── rejected.fasta  # FASTA of rejected sequences
└── scores.tsv      # pep_id | verdict | activity | ensembles | liabilities
```

`--out` works the same way here as in `PEGA score` (`--dir` is still
accepted as an alias): without it the folder goes under `results_PEGA/`
with a timestamped name, and an explicit path is used exactly as given,
creating any missing parent directories.

Join scores ↔ names on `pep_id`:

```python
import pandas as pd
names  = pd.read_csv("PEGA_screen_*/names.tsv", sep="\t")
scores = pd.read_csv("PEGA_screen_*/scores.tsv", sep="\t")
df     = scores.merge(names, on="pep_id")
```

Columns come out grouped, always in this order: identifiers, `verdict`,
activity scores, ensembles, then the liability groups — haemolysis,
toxicity, allergenicity. A column that did not run is simply absent; the
order of the rest does not change.

All scores are probabilities in `[0, 1]`. Higher = more likely antimicrobial
— except for the liability columns.

<a id="verdict"></a>
### The `verdict` column — PASS or FAIL

One column that answers "is this worth carrying forward?", so you do not
have to apply seven cutoffs by hand. `PASS` means the peptide looks
active **and** clears every liability it was measured on:

| Group | Column | Passes when |
|-------|--------|-------------|
| activity | any activity or ensemble score | `>= 0.5` |
| haemolysis | `hemolysis_macrel_score` | `< 0.5` |
| haemolysis | `hemopi2_score` | `< 0.45` |
| haemolysis | `hemopi2_esm_score` | `< 0.55` |
| toxicity | `toxinpred3_score` | `< 0.38` |
| toxicity | `toxipep_score` | `< 0.5` |
| allergenicity | `algpred2_score` | `< 0.3` |
| allergenicity | `algpred3_score` | `< 0.3` |

`PEGA list --cutoffs` prints the same table from the code, so it is never
out of date.

The two kinds of test behave differently on purpose. **Activity is a
vote**: one predictor or ensemble at `>= 0.5` is enough, because they
disagree constantly and requiring consensus would reject nearly
everything. **Liabilities are vetoes**: one high haemolysis score drops
the peptide however active it looks.

> **Adding activity predictors makes `PASS` easier, by design.** With
> seven predictors able to vouch, one noisy score carries a peptide
> through: on a four-peptide check, insulin B chain passed on
> `AntiBP3_GP_score` 0.55 and poly-glycine on `AMPidentifier_score` 0.87,
> with no liability predictor installed to veto them. That is the vote
> rule working as specified, not a bug — but it means the verdict is a
> triage filter, not a verdict, and it gets looser as activity columns
> are added. Use `--weights`, or exclude the predictors you do not trust,
> when you need something stricter.

See **[`docs/OUTPUT_COLUMNS.md`](docs/OUTPUT_COLUMNS.md)** for every column
PEGA can emit, what its numbers mean, and a worked example on real peptides.

**A column that is not there is a test that never ran** — the predictor
is not installed, or you left it out with `--exclude` — so it is skipped
rather than failed. Running without HemoPI2 does not fail every peptide
for haemolysis, and a run with only one of the two allergenicity columns
is judged on that one.

**A missing value in a column that *is* there is different**: the
predictor ran and returned nothing for that sequence, so there is no
evidence it clears the cutoff and the row gets `FAIL`. This is rare —
PEGA validates the FASTA before scoring — and when it happens it marks a
sequence something went wrong on.

The verdict is computed before `--no-individual-scores` drops anything,
so that flag still gives you a verdict that took the liabilities into
account. Leave the column out entirely with `--no-verdict`.

```bash
# keep only what passed
awk -F'\t' 'NR==1 || $3=="PASS"' results_PEGA/PEGA_results_*.tsv > passed.tsv
```

```python
passed = df[df["verdict"] == "PASS"]
```

The cutoffs live in `pega/cutoffs.py`, one table — change a number there
and the verdict, `PEGA list --cutoffs` and every output follow.

<a id="liability-columns"></a>
### Liability columns — higher is *worse*

Seven columns score a risk rather than antimicrobial activity. They are
triage flags, to help you drop promising-but-risky candidates.

| Column | Endpoint | Source |
|--------|----------|--------|
| `hemolysis_macrel_score` | Lyses red blood cells | Macrel's `Hemolytic_probability` — free, Macrel already runs |
| `hemopi2_score` | Lyses red blood cells | HemoPI2 Random Forest (`hemo_env`), AUC 0.888 |
| `hemopi2_esm_score` | Lyses red blood cells | HemoPI2 ESM2-t6 (`hemo_env`), AUC 0.919 |
| `toxinpred3_score` | Is a toxin | ToxinPred3 Extra Trees (`tox_env`) |
| `toxipep_score` | Is a toxin | ToxiPep (`toxipep_env` + your own checkout) |
| `algpred2_score` | Provokes an allergic response | AlgPred 2.0 (`tox_env`, shared with ToxinPred3) |
| `algpred3_score` | Provokes an allergic response | AlgPred 3.0 (`pega_env`), trained on peptides |

**None is consumed by any ensemble**, and all are dropped by
`--no-individual-scores`, which keeps only the identifiers, `verdict` and
`ensemble_*` columns. They sit at the end of the table, after the
ensembles, so the activity columns read as one block. Each has a cutoff
that feeds the [`verdict`](#verdict) column.

**Haemolysis and toxicity are not interchangeable**, which is why they
are separate columns. Haemolysis is one specific mechanism — erythrocyte
lysis. ToxinPred3 asks a broader and differently-framed question: does
this look like a *toxin*, as found in venoms and bacterial toxins? The
two disagree on real peptides. Magainin2, a benign frog AMP, scores 0.72
on HemoPI2 but 1.00 on ToxinPred3; melittin, actual bee venom, scores
0.97 and 0.82. A high `toxinpred3_score` on a designed AMP is common and
is not on its own a safety finding — many membrane-active AMPs sit in
ToxinPred's positive set. Read the columns together, not as substitutes.

**The two allergenicity columns are two training sets, not two versions.**
AlgPred 2.0 learned from allergenic *proteins*: on a 25-peptide panel its
scores spanned only 0.27–0.43, a narrow band around its own 0.3 cutoff,
so peptide-sized input leaves it with little to say. AlgPred 3.0 was
trained on curated allergenic and non-allergenic *peptides*, and spreads
accordingly — 0.15–0.77 over 1000 random 8–42-mers, against a 0.5 cutoff.
Prefer `algpred3_score` for ranking; keep both and read the disagreement,
as with HemoPI2's two models. Either way, treat allergenicity as a flag
to follow up, not a verdict.

`algpred3_score` costs about **0.19 s per sequence** — measured over 10,
200 and 1000 sequences — which makes AlgPred3 the second slowest
predictor after AMPlify. PEGA splits the input across concurrent
subprocesses to absorb that (a quarter of the cores by default, override
with `PEGA_ALGPRED3_SHARDS`), but on a multi-million-sequence screen it
still dominates the run: leave it out with `--exclude algpred3` and score
the shortlist afterwards. Its 6 kB wheel also downloads ~210 MB of model
and feature binary the first time it runs; `setup_environments.sh` warms
that up so a screen never stops to download.

Caveats on `hemopi2_score`: HemoPI2 truncates sequences longer than 40
residues to their first 40 before scoring, and its own cutoff is 0.46,
not 0.5. ToxinPred3's cutoff is 0.38. ToxiPep rejects sequences longer
than 50 residues outright rather than truncating.

On a 25-peptide control panel — six known toxins (melittin, mastoparan,
protegrin-1, polyphemusin-1, apamin, conotoxin GI) against realistic
inert peptides — ToxiPep separated the two groups completely (toxins all
above 0.75, inert all below 0.38). Both it and HemoPI2's ESM2 model do,
however, score low-complexity homopolymers as toxic/haemolytic, which is
worth knowing when evolving sequences with a GA.

Why these and not the others: most published haemolysis and toxicity
predictors are web servers with no installable code (HemoPred, HAPPENN,
HLPpred-Fuse), and several have code or services that no longer run —
the HemoPI2 authors report being unable to evaluate HLPpred-Fuse,
HemoNet, hemolytic-Pred or Capecchi's RNN for exactly that reason. A web
server is also unusable here: no batching, no offline reproducibility.

HemoPI2 is reported through **two** models, Random Forest and ESM2-t6,
rather than one. They agree only moderately (Spearman 0.66 over a
25-peptide panel), so the disagreement is informative. Where they differ
on low-complexity sequences, trust the RF: ESM2 scored poly-Gly, poly-Ser
and poly-Ala as haemolytic, and a genetic algorithm produces such
sequences in quantity.

All three tools ship a MERCI motif "hybrid" model that PEGA does not use. The
hybrid adds a motif term to the ML score, and a non-match subtracts
enough to floor the result: on HemoPI2 every test peptide collapsed to
exactly 0.0, melittin included, and on ToxinPred3 melittin drops from
0.82 to 0.32 and is relabelled non-toxic. That destroys the ranking a
screen depends on, so PEGA uses the plain ML models.

---

## Python API

```python
import pega

# Score with all predictors
df = pega.score("sequences.fasta")

# Score specific predictors
df = pega.score("sequences.fasta",
                predictors=["ampnet", "amp_cg", "modlamp_rf"])

# Or run everything except a few. Combines with `predictors`, and
# exclusion wins; an unknown name raises rather than being ignored.
df = pega.score("sequences.fasta", exclude=["toxipep", "algpred2"])

# Score and export
df = pega.score("sequences.fasta", export_tsv="results.tsv")

# Without export_tsv nothing is written — the API returns the frame.
# (The CLI is the opposite: it defaults to results_PEGA/.)

# What is installed and working right now
for p in pega.list_predictors(available_only=True):
    print(p["predictor_id"], p["name"], p["category"])
```

---

## Peptide design — GA, PSO and differential evolution

Three optimisers, one interface. All take a starting list of peptides and
an `Objective`, and return the same result object, so swapping one for
another is a one-word change.

```bash
# Genetic algorithm (default)
PEGA evolve --fitness ensemble_AMP_class_score -n 32 -l 20 -i 20

# Differential evolution, from mutants of a known peptide
PEGA evolve -a de --seed-peptide GIGKFLHSAKKFGKAFVGEIMNS -i 30 --seed 0

# Particle swarm, scattering the worst particles when it collapses
PEGA evolve -a pso --reinit 0.3 --patience 5

# Reward activity and penalise haemolysis in one fitness
PEGA evolve --weights ensemble_AMP_class_score=0.6 hemopi2_score=-0.4
```

Each run writes `best.fasta`, `population.fasta`, `population.tsv` and
`history.tsv` (one row per iteration) to `--out`.

```python
from pega.engine import Objective, run_de
from pega.population import generate_random

objective = Objective(fitness="ensemble_AMP_class_score")
result = run_de(generate_random(32, length=20), objective, iterations=15)
print(result.best_sequence, result.best_fitness)
```

### Which one to use

| | Strength | Cost | Length |
|---|---|---|---|
| **GA** | Only one that explores peptide **length** (`--indel-rate`, `cut_and_splice`) | Highest evaluation count | Variable |
| **DE** | Step size scales with the population's own spread, so nothing to tune; greedy replacement means the population never worsens | Similar to GA | Fixed |
| **PSO** | Carries velocity, so improvement has direction; cheapest in predictor calls | ~half the GA's evaluations | Fixed |

Measured on a synthetic objective with a known optimum of 1.0 — 24
individuals, 25 iterations, 8 seeds, starting from a mean best of 0.465:

| | mean best | worst seed | best seed | predictor calls |
|---|---|---|---|---|
| GA | 0.815 | 0.683 | 0.933 | 549 |
| DE | 0.810 | 0.767 | 0.867 | 571 |
| PSO | 0.763 | 0.667 | 0.933 | 305 |

GA and DE land in the same place; DE is the most consistent (narrowest
spread across seeds), PSO the cheapest. Of a 600-call budget PSO spends
305, because argmax decoding is many-to-one and the cache answers the
rest — see below.

### How PSO and DE represent a peptide

The GA works on strings, because crossover, substitution and indels are
defined on sequences. PSO and DE are not: both move a candidate by
*arithmetic*, so they need numbers. PEGA relaxes each peptide to an
`L × 20` matrix of weights — one row per position, one column per amino
acid — and reads a row back by its argmax.

The cheaper alternative, one integer per position, is **wrong here**: it
makes the amino acids ordinal, so moving a position from index 8 to 14
walks K → L → M → N → P → Q → R as though those residues lay on a line.
On the relaxed matrix every residue is its own axis, which is what
"categorical" means. `pega.engine.base.decode_index` implements the
integer form for comparison; nothing in PEGA uses it.

Two consequences:

- **Fixed length.** A relaxed population is a rectangular array, so PSO
  and DE search at one length. Run them once per length, or use the GA.
- **Caching pays for itself.** Decoding by argmax is many-to-one, so a
  swarm drifting through a region keeps decoding to peptides already
  scored. `Objective` caches by sequence; `result.cache_hits` counts what
  that saved.

### Fitness

`pega.population.compute_fitness` sets the value the selection operators
maximise. It always writes `mean_geometric`, whatever the source, since
that is the column `pega.operators.selection` reads.

```python
from pega.population import score_sequences, compute_fitness
from pega.operators.selection import elitism

pop = score_sequences(["GIGKFLHSAKKFGKAFVGEIMNS", "FLPLIGRVLSGIL"])

# Default: geometric mean across every individual predictor column
pop = compute_fitness(pop)

# Drive selection with one predictor — by name or by column
pop = compute_fitness(pop, fitness="ampnet")
pop = compute_fitness(pop, fitness="AMPnet_score")

# Or with an ensemble
pop = compute_fitness(pop, fitness="ensemble_AMP_class_score")

parents = elitism(pop, n=10)
```

`score_sequences(..., fitness=...)` and `Objective(fitness=...)` take the
same argument, so a run does not have to call `compute_fitness` itself.

#### Weighted fitness — how a liability belongs in one

Selection maximises, so a haemolysis score as `fitness` would evolve
peptides *towards* haemolysis, and `compute_fitness` refuses it. A
**negative weight** expresses the same concern correctly:

```bash
PEGA evolve --weights ensemble_AMP_class_score=0.6 hemopi2_score=-0.4
```

```python
pop = compute_fitness(pop, weights={
    "ensemble_AMP_class_score": 0.6,   # reward activity
    "hemopi2_score": -0.4,             # penalise haemolysis
})
```

So the rule is not "no liability columns" but "a liability column only
with a negative weight"; a positive one still raises, naming the fix.

The scale is `(Σ wᵢ·sᵢ + Σ|wᵢ| over negative wᵢ) / Σ|wᵢ|`. Weights are
normalised, so doubling them all changes nothing, and the shift puts the
worst possible peptide at 0.0 rather than below it — without it, the
selection operators' `clip(lower=0)` would flatten every
liability-dominated peptide onto the same value and destroy the gradient
among them.

`Objective` keeps each peptide's **per-predictor scores** alongside the
combined fitness, so `set_weights()` re-ranks what is already known and
returns how many peptides it re-ranked without a predictor call. That is
what makes a weight schedule affordable: the predictors are the expensive
part and their output does not change when the weights do.

> **Read this before tuning weights.** A weighted sum reaches only the
> *convex* parts of a Pareto front — solutions in a non-convex region are
> unreachable by any weight vector (Das & Dennis 1997,
> [doi:10.1007/BF01197559](https://doi.org/10.1007/BF01197559)), and the
> Pareto set "contains the solution to every scalarization problem with
> any choice of weighting factors" (Fromer & Coley 2023,
> [doi:10.1016/j.patter.2023.100678](https://doi.org/10.1016/j.patter.2023.100678)).
> Porto et al. (2018,
> [doi:10.1038/s41467-018-03746-3](https://doi.org/10.1038/s41467-018-03746-3))
> also report that measured MICs did not correlate with their fitness
> values at all. Treat hand-tuned weights as a convenience, not as a
> calibrated trade-off; a multi-objective run would subsume the whole
> family of weightings at once.

**Liability columns are refused as fitness.** Selection maximises, so
using `hemopi2_score` or `toxinpred3_score` would evolve the population
*towards* haemolysis or toxicity. `compute_fitness` raises a `ValueError`
naming the problem rather than letting that run.

---

## Project structure

```
PEGA/
├── envs/
│   ├── pega_env.yml          # main environment (incl. AlgPred3)
│   ├── macrel_env.yml        # Macrel predictor
│   ├── amplify_env.yml       # AMPlify (Python 3.6 base only)
│   ├── hemo_env.yml          # HemoPI2 (RF + ESM2)
│   ├── tox_env.yml           # ToxinPred3 + AlgPred2
│   ├── toxipep_env.yml       # ToxiPep
│   ├── ampid_env.yml         # AMPidentifier (Python 3.11 + sklearn 1.8)
│   ├── iampcn_env.yml        # iAMPCN (Python 3.11 + CPU PyTorch)
│   └── ania_env.yml          # ANIA (CPU PyTorch + R/kaos)
├── pega/
│   ├── predictors/           # one module per predictor
│   ├── operators/            # GA crossover, mutation, selection
│   ├── population/           # GA population management
│   ├── preprocess/           # FASTA validation
│   ├── engine/               # GA, PSO and DE over one representation
│   ├── ensemble.py           # validated ensemble scores
│   ├── cutoffs.py            # PASS/FAIL cutoffs + column grouping
│   ├── utils.py              # scoring + screen orchestration
│   └── cli.py                # PEGA CLI
├── reports/                  # research reports with verified citations
├── tests/
│   └── data/test.fasta
└── pyproject.toml
```

---

## Citation

```bibtex
@software{pega2025,
  author = {omicsoldier},
  title  = {PEGA.py: Peptide Evolution via Genetic Algorithm},
  year   = {2025},
  url    = {https://github.com/omicsoldier/PEGA.py}
}
```

Please also cite the original publication for each predictor used.

---

## License

MIT — see [LICENSE](LICENSE).
