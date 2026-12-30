# PEGA — output column reference

Every column PEGA can emit, what its numbers mean, and a worked example.

Generated from the code, with the example run on real peptides.


## 1. The worked example

Seven installable predictors over four peptides, with iAMPCN's haemolysis
and cytotoxicity heads switched on (`PEGA_IAMPCN_HEADS`). These are real
measured values, not illustrations.

```
seq_name  original_header  verdict   AntiBP3_GP  AntiBP3_GN  AntiBP3_GV
pep_1     magainin2        FAIL           0.43        0.28        0.92
pep_2     melittin         FAIL           0.77        0.77        0.91
pep_3     insulinB         PASS           0.55        0.27        0.09
pep_4     polyG            PASS           0.36        0.34        0.36

          AMPidentifier  AMPid_SVM   iAMPCN_antifungal  _antiviral  _antibiofilm
pep_1            0.9959     1.0000             0.08350     0.10100       0.84990
pep_2            0.9883     0.9710             0.11473     0.04832       0.26372
pep_3            0.0172     0.0132             0.08460     0.39730       0.00001
pep_4            0.8728     0.6956             0.03293     0.06070       0.00226

          ANIA_SA_logMIC  ANIA_EC_logMIC  ANIA_PA_logMIC | iampcn_hemolytic  _cytotoxic
pep_1             0.5310          0.3677          0.0718 |          0.75099     0.00640
pep_2             0.2110          0.5162         -0.4166 |          0.58803     0.00245
pep_3             1.5964          1.7887          0.5491 |          0.01127     0.00781
pep_4             2.7390          2.2613          2.2322 |          0.00965     0.02638
```

Note what the verdict did: magainin 2 and melittin **FAIL** because the
haemolysis head vetoes them (0.751 and 0.588, over the 0.5 ceiling) — both
are genuinely haemolytic. Insulin B chain and poly-glycine **PASS**,
carried by one noisy activity score each with low haemolysis. That is the
vote rule working as specified, and it is also its weakness.


## 2. Column groups, in output order

`order_columns()` always emits them in this order, skipping absent ones:

| # | group | naming | range | direction | in the verdict? |
|---|---|---|---|---|---|
| 1 | identifiers | `seq_name`, `original_header`, `pep_id`, `seq_aa` | text | — | no |
| 2 | verdict | `verdict` | `PASS` / `FAIL` | — | it *is* the verdict |
| 3 | activity | `<Tool>_score` | 0–1 | higher is better | yes — **any one** ≥ 0.5 suffices |
| 4 | ensembles | `ensemble_<task>_score` | 0–1 | higher is better | yes, same vote |
| 5 | potency | `ANIA_<species>_logMIC` | ≈ −0.5 to 3 | **lower is better** | **no** — informational |
| 6 | haemolysis | lowercase `_score` | 0–1 | lower is better | yes — **veto**, each has a ceiling |
| 7 | toxicity | lowercase `_score` | 0–1 | lower is better | yes — veto |
| 8 | allergenicity | lowercase `_score` | 0–1 | lower is better | yes — veto |

The case split is by **role**, not by tool: activity keeps the tool's own
capitalisation, liabilities are lowercase. Macrel spans both, as
`Macrel_score` beside `hemolysis_macrel_score`.

Values are rounded to **5 decimals** on write.


## 3. Activity columns — one per predictor

All are probabilities in [0, 1]; `>= 0.5` counts as active.

| id | predictor | column |
|---|---|---|
| 1 | ampnet | `AMPnet_score` |
| 5 | amp_cg | `AMP_CG_score` |
| 6 | macrel | `Macrel_score` |
| 7 | amplify_balanced | `AMPlify_balanced_score` |
| 8 | amplify_imbalanced | `AMPlify_imbalanced_score` |
| 17 | antibp3_gp | `AntiBP3_GP_score` |
| 18 | antibp3_gn | `AntiBP3_GN_score` |
| 19 | antibp3_gv | `AntiBP3_GV_score` |
| 20 | ampidentifier | `AMPidentifier_score` |
| 21 | ampidentifier_svm | `AMPidentifier_SVM_score` |

Macrel also emits `hemolysis_macrel_score`, which is a liability (group 6).

iAMPCN emits **one column per head**. Six run by default:

- `iAMPCN_antifungal_score`
- `iAMPCN_antiviral_score`
- `iAMPCN_antibiofilm_score`
- `iAMPCN_anticandida_score`
- `iAMPCN_antimrsa_score`
- `iAMPCN_antiparasitic_score`

The other 16 are available through `PEGA_IAMPCN_HEADS`. Three of those are
liabilities rather than activities, and are named and grouped as such:

- `iampcn_hemolytic_score`
- `iampcn_cytotoxic_score`
- `iampcn_anti_mammalian_cells_score`

Note the lowercase: they are registered as **vetoes**, so switching one on
makes it count against a peptide rather than for it. A column named
"hemolytic" read as an activity score would invert its meaning.


## 4. Ensemble columns — 10 of them

| column | method | members | MCC (nested CV) |
|---|---|---|---|
| `ensemble_AMP_class_score` | mean | 3 | 0.839 |
| `ensemble_AVP_class_score` | weighted_mean | 3 | 0.412 |
| `ensemble_AFP_class_score` | vote | 4 | 0.7 |
| `ensemble_APP_class_score` | weighted_mean | 2 | 0.623 |
| `ensemble_ABP_class_score` | weighted_mean | 4 | 0.854 |
| `ensemble_AMP_screen_score` | weighted_mean | 4 | — |
| `ensemble_AVP_screen_score` | weighted_mean | 3 | — |
| `ensemble_AFP_screen_score` | median | 4 | — |
| `ensemble_APP_screen_score` | median | 4 | — |
| `ensemble_ABP_screen_score` | weighted_mean | 5 | — |

`AMP` general, `AVP` antiviral, `AFP` antifungal, `APP` antiparasitic,
`ABP` antibacterial; `_class_` optimises MCC, `_screen_` optimises BEDROC.
Each component carries a transform (`raw`, `gamma0.25`–`gamma3`,
`logistic5`, `logistic10`) applied before combining, so an ensemble is not
a plain average of the columns beside it.


## 5. Potency columns — ANIA, 3 of them

| column | species |
|---|---|
| `ANIA_SA_logMIC` | *Staphylococcus aureus* |
| `ANIA_EC_logMIC` | *Escherichia coli* |
| `ANIA_PA_logMIC` | *Pseudomonas aeruginosa* |

**log10 of MIC in µM, passed through untransformed.** Lower is better, the
scale is unbounded, and negatives occur (melittin −0.417 against
*P. aeruginosa* = 0.38 µM). Read as `10^x µM`:

| value | MIC | reading |
|---|---|---|
| −0.4 | 0.4 µM | very potent |
| 0.0 | 1 µM | potent |
| 1.0 | 10 µM | moderate |
| 2.0 | 100 µM | weak |
| 2.7 | 500 µM | inactive |

The base and unit are an inference from measured controls, not a statement
from the paper, which only calls the column `Predicted Log MIC Value`.
Typical error is ~0.5 log units (MSE 0.23–0.26), i.e. a factor of ~3, so
prefer the ranking over the absolute value.


## 6. Liability columns — the vetoes

Each must be **strictly below** its ceiling. A peptide failing any one
gets `FAIL` however active it looks.

| group | column | ceiling |
|---|---|---|
| hemolysis | `hemolysis_macrel_score` | 0.5 |
| hemolysis | `hemopi2_score` | 0.45 |
| hemolysis | `hemopi2_esm_score` | 0.55 |
| hemolysis | `iampcn_hemolytic_score` | 0.5 |
| toxicity | `toxinpred3_score` | 0.38 |
| toxicity | `toxipep_score` | 0.5 |
| toxicity | `iampcn_cytotoxic_score` | 0.5 |
| toxicity | `iampcn_anti_mammalian_cells_score` | 0.5 |
| allergenicity | `algpred2_score` | 0.3 |
| allergenicity | `algpred3_score` | 0.3 |

The ceilings are each tool's own published cutoff where it has one
(ToxinPred3 0.38, AlgPred2/3 0.3, HemoPI2-RF 0.45, HemoPI2-ESM 0.55) and
0.5 otherwise. They live in one place, `pega/cutoffs.py`.


## 7. Absent columns vs absent values

- A **column that is not in the table** — predictor not installed, or
  excluded with `--exclude` — is a test that never ran, so it is skipped.
  A run without HemoPI2 does not fail every peptide for haemolysis.
- A **missing value in a column that is present** means that predictor ran
  and returned nothing for that sequence. There is no evidence it clears
  the cutoff, so it does not: that row gets `FAIL`.


## 8. How many columns in total

With everything installed and the defaults: **2 identifiers + 1 verdict +
31 predictor columns + 10 ensembles = 44**.

The 31 break down as 20 one-column predictors, Macrel's 2 (activity +
haemolysis), iAMPCN's 6 default heads, and ANIA's 3 species.

